"""Frame → independent BIO datasets, compatibility view and review report."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from framework_domain.bio_conversion import reviewed_entity_bio, token_offsets
from infrastructure.bio_provenance import ANNOTATION_METHOD, morphology_versions, pipeline_fingerprint
from infrastructure.name_normalization import get_morph
from infrastructure.schema_source import extra_model_sources, model_source_hash, read_model_sources, read_schema_details
from infrastructure.spacy_bio import frame_nlp
from tools.data_generation.domain.frame_bio import (
    ACCEPTED, ABSENT, AMBIGUOUS, MATCHED, UNKNOWN, FrameBioAnnotator, bio_row, type_conflicts,
)


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_references(content):
    if content is None:
        return {}
    references = {}
    for row in json.loads(content.decode("utf-8-sig")):
        key = row["category"], row["text"]
        if key in references:
            raise ValueError(f"Контрольная фраза повторяется: {key}")
        references[key] = row
    return references


def _compare_reference(text, offsets, results, reference):
    if reference is None:
        return 0
    expected = reference.get("entities", {})
    complete = set(reference.get("annotated_entities", expected))
    starts, ends = {a for a, _ in offsets}, {b for _, b in offsets}
    checks = 0
    for name in sorted(complete | expected.keys()):
        if name not in results:
            raise ValueError(f"Контрольная сущность {name} отсутствует в слоте фрейма: {text}")
        checks += 1
        row = results[name]
        spans = set()
        mismatches = row["reference_mismatches"]
        for value in expected.get(name, []):
            if isinstance(value, dict):
                raw = [(value["start"], value["end"])]
                fragment = value.get("text")
            else:
                raw = [match.span() for match in re.finditer(re.escape(value), text, re.IGNORECASE)]
                fragment = None
            aligned = {(a, b) for a, b in raw if a in starts and b in ends and a < b
                       and (fragment is None or fragment == text[a:b])}
            if aligned:
                spans.update(aligned)
            else:
                mismatches.append({"entity": name, "text": value if isinstance(value, str) else fragment,
                                   "reason": "reference_value_not_on_token_boundaries"})
        predicted = {(match["start"], match["end"]) for match in row["matches"]}
        for reason, differences in (("missing_span", spans - predicted),
                                    ("extra_span", predicted - spans if name in complete else set())):
            mismatches.extend({"entity": name, "start": a, "end": b, "text": text[a:b], "reason": reason}
                              for a, b in sorted(differences))
        if mismatches and row["source"] != "reviewed":
            row["status"] = AMBIGUOUS
            row["reasons"].append("reference_mismatch")
    return checks


def _apply_reviewed(text, tokens, results, reviewed, allowed_entities):
    """Reviewed scope in the existing model supplies both positives and negatives."""
    accepted = {}
    for phrase in reviewed:
        for name in phrase.annotated_entities:
            if name not in allowed_entities:
                continue
            # Check the original sequence and its boundaries without flattening
            # across types. Recheck against the generator's shared tokenization below.
            reviewed_entity_bio(phrase, name, use_codes=False)
            spans = sorted((mention.start, mention.end, mention.entity_code.code)
                           for mention in phrase.mentions if mention.entity.name == name)
            if name in accepted and spans != accepted[name]:
                raise ValueError(f"Противоречивая ручная разметка {name}: {text!r}")
            accepted[name] = spans
    offsets = token_offsets(text, tokens)
    starts, ends = {a for a, _ in offsets}, {b for _, b in offsets}
    for name, spans in accepted.items():
        if any(a not in starts or b not in ends for a, b, _ in spans):
            raise ValueError(f"Ручная разметка {name} не совпадает с границами токенов: {text!r}")
        result = results.setdefault(name, {"matches": [], "type_conflicts": [], "reference_mismatches": []})
        prior = {(row["start"], row["end"]): row for row in result["matches"]}
        matches = []
        for a, b, code in spans:
            known = prior.get((a, b), {})
            candidates = known.get("candidates", [])
            normalized = sorted({item["canonical_value"] for item in candidates
                                 if item["canonical_value"] is not None and (not code or item["entity_code"] == code)})
            matches.append({"entity": name, "start": a, "end": b, "text": text[a:b],
                            "method": "reviewed", "values": normalized, "codes": [code] if code else [],
                            "candidates": [{"canonical_value": normalized[0] if len(normalized) == 1 else None,
                                            "entity_code": code, "match_method": "reviewed", "priority": None}]})
        for key in ("boundary_conflicts", "normalization_ambiguities", "outside_frame_rules",
                    "context_conflicts", "invalid_boundaries"):
            result[key] = []
        result.update(status=MATCHED if matches else ABSENT, source="reviewed", matches=matches, reasons=[])
    return offsets


def _flat_conflicts(matches):
    ordered = sorted(matches, key=lambda row: (row["start"], row["end"], row["entity"]))
    return [{"entities": sorted({a["entity"], b["entity"]}), "text": f"{a['text']} / {b['text']}",
             "start": min(a["start"], b["start"]), "end": max(a["end"], b["end"])}
            for i, a in enumerate(ordered) for b in ordered[i + 1:]
            if b["start"] < a["end"] and a["entity"] != b["entity"]]


def _candidate_row(text, category, tokens, entities, results):
    matches = [match for row in results.values() for match in row["matches"]]
    collisions = _flat_conflicts(matches)
    visible = {}
    for name, result in results.items():
        visible[name] = {"matches": [match for match in result["matches"] if not any(
            name in conflict["entities"] and match["start"] < conflict["end"] and conflict["start"] < match["end"]
            for conflict in collisions)]}
    return bio_row(text, category, tokens, entities, visible, visible)


def _entity_stats(rows, annotated):
    states = Counter(row["status"] for row in rows)
    return {"processed": len(rows), "positive": states[MATCHED], "negative": states[ABSENT],
            "ambiguous": states[AMBIGUOUS], "unknown": states[UNKNOWN], "trainable": annotated,
            "match_methods": dict(Counter(item["method"] for row in rows for item in row["matches"])),
            "review_reasons": dict(Counter(reason for row in rows for reason in row["reasons"])),
            "reference_mismatches": sum(len(row["reference_mismatches"]) for row in rows)}


def generate(output_dir, reference_path=None, schema_path=None):
    from infrastructure.domain_profiles import DomainRegistry
    schema_path = Path(schema_path) if schema_path is not None else DomainRegistry(ROOT).get().schema
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    sources = read_model_sources(schema_path)
    dictionary_bytes = sources.get("entities.py")
    frames, _, settings = read_schema_details(schema_path, sources=sources)
    reference_bytes = Path(reference_path).read_bytes() if reference_path is not None else None
    references = _read_references(reference_bytes)
    nlp, context = frame_nlp()
    annotator = FrameBioAnnotator(get_morph(), context, nlp["semantic_diagnostics"])
    annotator.validate(frames)

    categories_by_text = defaultdict(set)
    texts_by_frame = {}
    for frame in frames:
        texts = dict.fromkeys([*frame.category.phrases, *(phrase.text for phrase in frame.training_phrases)])
        texts_by_frame[frame.category.name] = texts
        for text in texts:
            categories_by_text[text].add(frame.category.name)
    ner_entities = settings["ner_entities"]
    schema_entities = {slot.entity.name: slot.entity for frame in frames for slot in frame.slots}
    ner_names = set(ner_entities)
    per_entity = {name: [] for name in ner_entities}
    entity_reports = defaultdict(list)
    combined, candidates, audit = [], [], []
    reference_checks = 0
    for frame in frames:
        category = frame.category.name
        frame_entities = {slot.entity.name for slot in frame.slots}
        frame_targets = [name for name in ner_entities if name in frame_entities]
        reviewed = defaultdict(list)
        for phrase in frame.training_phrases:
            reviewed[phrase.text].append(phrase)
        for text in texts_by_frame[category]:
            tokens, results, suggestions = annotator.annotate(text, frame)
            offsets = _apply_reviewed(text, tokens, results, reviewed.get(text, ()), frame_entities | ner_names)
            reference_checks += _compare_reference(text, offsets, results, references.get((category, text)))
            type_conflicts(frame, results)
            targets = [name for name in ner_entities if name in results]
            saved_names = [name for name in targets if results[name]["status"] in ACCEPTED]
            for name, result in results.items():
                result["included"] = name in saved_names
                entity_reports[name].append(result)
            for name in saved_names:
                per_entity[name].append(bio_row(text, category, tokens, schema_entities, results, [name]))

            flat_matches = [match for name in frame_targets if name in saved_names
                            for match in results[name]["matches"]]
            overlaps = _flat_conflicts(flat_matches)
            if not frame_targets:
                combined_status = "not_applicable"
            elif any(name not in saved_names for name in frame_targets):
                combined_status = "incomplete"
            elif overlaps:
                combined_status = "unrepresentable"
            else:
                combined_status = "complete"
                combined.append(bio_row(text, category, tokens, schema_entities, results, frame_targets))
            candidates.append(_candidate_row(text, category, tokens, schema_entities, results))

            non_accepted = [name for name in targets if name not in saved_names]
            needs_review = combined_status != "complete"  # v1 field: omitted from the flat dataset
            audit.append({
                "category": category, "text": text, "tokens": tokens, "token_offsets": offsets,
                "status": "needs_review" if needs_review else "dictionary_checked",
                "needs_review": needs_review, "combined_status": combined_status,
                "included_entities": saved_names, "review_entities": non_accepted, "entity_results": results,
                "matches": [match for row in results.values() for match in row["matches"]],
                "combined_overlaps": overlaps, "overlaps": [],
                "ambiguities": [{"entities": [name], "text": item["text"]}
                                for name, row in results.items() for item in row["boundary_conflicts"]],
                "outside_frame_rules": [item for row in results.values() for item in row["outside_frame_rules"]],
                "context_conflicts": [item for row in results.values() for item in row["context_conflicts"]],
                "reference_mismatches": [item for row in results.values() for item in row["reference_mismatches"]],
                "conflicting_categories": sorted(categories_by_text[text]) if len(categories_by_text[text]) > 1 else [],
                "semantic_suggestions": suggestions, "unmatched_words": [], "inferred_object_types": [],
            })

    if not audit:
        raise ValueError("Во фреймах нет фраз")
    per_entity_summary = {name: _entity_stats(rows, name in per_entity)
                          for name, rows in sorted(entity_reports.items())}
    report = {
        "report_version": 2, "method": ANNOTATION_METHOD, "automatic_annotation": True,
        "morphology": "spacy+pymorphy3" if context else "pymorphy3",
        "nlp": nlp, "original_tokens_preserved": True, "semantic_suggestions_are_labels": False,
        "reference_checks": reference_checks,
        "reference_mismatches": sum(len(row["reference_mismatches"]) for row in audit),
        "per_entity": per_entity_summary, "records": audit,
    }
    if read_model_sources(schema_path) != sources:
        raise ValueError("Схема или словарь изменились во время разметки. Повторите запуск.")
    source_hash = model_source_hash(sources)
    resolved = schema_path.resolve()
    summary = {
        "kind": "ner", "report_version": 2, "ner_entities": ner_entities, "frames": len(frames),
        "phrases": len(audit), "records": len(audit), "dictionary_checked": len(combined),
        "needs_review": len(audit) - len(combined), "entity_examples": sum(map(len, per_entity.values())),
        "ready_entity_phrases": sum(bool(row["included_entities"]) for row in audit),
        "entity_review_phrases": sum(bool(row["review_entities"]) for row in audit),
        "combined_scope": "configured_ner_slots",
        "combined_statuses": dict(Counter(row["combined_status"] for row in audit)),
        "per_entity": per_entity_summary,
        "categories": dict(Counter(row["category"] for row in audit)),
        "entity_spans": dict(Counter(item["entity"] for row in audit for item in row["matches"])),
        "match_methods": dict(Counter(item["method"] for row in audit for item in row["matches"])),
        "semantic_suggestions": sum(len(row["semantic_suggestions"]) for row in audit),
        "nlp": nlp, "annotation_method": ANNOTATION_METHOD, "pipeline_sha256": pipeline_fingerprint(),
        "morphology_versions": morphology_versions(nlp), "source_kind": "python_schema",
        "source": resolved.relative_to(ROOT).as_posix() if resolved.is_relative_to(ROOT) else resolved.name,
        "input_sha256": source_hash, "schema_sha256": source_hash,
        "dictionary_sha256": hashlib.sha256(dictionary_bytes).hexdigest() if dictionary_bytes is not None else None,
        "reference_sha256": hashlib.sha256(reference_bytes).hexdigest() if reference_bytes is not None else None,
        "bio_labels": "entity_names_without_value_codes", "train_test_split": False, "training_started": False,
    }
    if extra := extra_model_sources(sources):
        summary["model_source_files"] = extra
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output_dir / "dataset.json", combined)
    write_json(output_dir / "dataset_universal.json", [])
    for name, entries in per_entity.items():
        write_json(output_dir / f"dataset_{name}.json", entries)
    write_json(output_dir / "candidate_dataset.json", candidates)
    write_json(output_dir / "annotation_report.json", report)
    write_json(output_dir / "manifest.json", summary)
    for name, content in sources.items():
        (output_dir / name).write_bytes(content)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schema", type=Path,
                        help="Python-файл с определениями Frame; по умолчанию схема основного профиля")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs" / "schema_bio" / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-utc"))
    parser.add_argument("--reference", type=Path, help="Необязательная контрольная разметка")
    args = parser.parse_args()
    try:
        summary = generate(args.output, args.reference, schema_path=args.schema)
    except (ValueError, OSError, KeyError, TypeError, SyntaxError, NameError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"BIO и отчёт: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
