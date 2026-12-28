"""Воспроизводимое сравнение BIO до/после spaCy, без изменения схем и обучения."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


class ExtendedDictionaryContext:
    """Контроль: новые словарные разборы глаголов без нейросети и векторов."""
    def analyze(self, text, matches, morphology):
        return None, [morphology.keys(match.group(), include_predicates=True) for match in matches]

    def suggest(self, *args):
        return []


def score(rows):
    tp = sum(len(set(map(tuple, row["expected"])) & set(map(tuple, row["predicted"]))) for row in rows)
    fp = sum(len(set(map(tuple, row["predicted"])) - set(map(tuple, row["expected"]))) for row in rows)
    fn = sum(len(set(map(tuple, row["expected"])) - set(map(tuple, row["predicted"]))) for row in rows)
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    return {"phrases": len(rows), "fully_correct": sum(row["expected"] == row["predicted"] for row in rows),
            "true_positive": tp, "false_positive": fp, "false_negative": fn,
            "precision": round(precision, 6), "recall": round(recall, 6),
            "f1": round(2 * precision * recall / (precision + recall), 6) if precision + recall else 0.0,
            "review_phrases": sum(row["needs_review"] for row in rows),
            "suggestion_phrases": sum(bool(row["suggestions"]) for row in rows)}


def gold_cases():
    from framework_domain.entity_types import Category, Entity, EntityValue, Frame, SlotDescription
    from infrastructure.schema_source import read_schema_details
    # Существующий ручной контроль, ожидания не получены от проверяемых моделей.
    import importlib.util
    spec = importlib.util.spec_from_file_location("bio_gold_control", ROOT / "tests/test_bio_gold_examples.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    frames = {frame.category.name: frame for frame in read_schema_details(ROOT / "domains/ecoassistant/schema.py")[0]}
    cases = []
    for index, (category, text, expected) in enumerate(module.GOLD):
        spans = sorted((entity, text.index(fragment), text.index(fragment) + len(fragment)) for entity, fragment in expected)
        cases.append({"id": f"existing-{index + 1}", "suite": "existing_gold_25", "group": "existing",
                      "text": text, "frame": frames[category], "expected": spans})
    fixture = json.loads((ROOT / "tests/fixtures/nlp_comparison.json").read_text(encoding="utf-8"))
    diagnostic_frames = {}
    for key, definition in fixture["frames"].items():
        entity = Entity(definition["entity"], values=[EntityValue(definition["value"], synonyms=definition.get("synonyms", []))])
        diagnostic_frames[key] = Frame(slots=[SlotDescription(entity)], category=Category(key))
    for index, row in enumerate(fixture["cases"]):
        frame = diagnostic_frames[row["frame"]]
        entity = frame.slots[0].entity.name
        spans = sorted((entity, row["text"].index(fragment), row["text"].index(fragment) + len(fragment)) for fragment in row["expected"])
        cases.append({"id": f"diagnostic-{index + 1}", "suite": "diagnostic_30", "group": row["group"],
                      "text": row["text"], "frame": frame, "expected": spans})
    return cases


def compare_gold(output):
    from infrastructure.name_normalization import get_morph
    from infrastructure.spacy_bio import SpacyBioContext, load_spacy, DEFAULT_MODEL
    from tools.data_generation.domain.bio_tagger import BioTagger
    cases = gold_cases()
    details, summaries = {}, {}
    for backend in ["pymorphy3", "extended_dictionary_control", "spacy"]:
        context = None if backend == "pymorphy3" else ExtendedDictionaryContext() if backend == "extended_dictionary_control" else SpacyBioContext(load_spacy(DEFAULT_MODEL))
        tagger = BioTagger(use_codes=False, morph_analyzer=get_morph(), context_tagger=context)
        rows = []
        for case in cases:
            annotation, audit = tagger.tag_frame(case["text"], case["frame"])
            rows.append({key: case[key] for key in ["id", "suite", "group", "text", "expected"]} | {
                "predicted": sorted((m["entity"], m["start"], m["end"]) for m in audit["matches"]),
                "tokens": annotation.tokens, "labels": annotation.labels, "needs_review": audit["needs_review"],
                "suggestions": audit["semantic_suggestions"], "context_conflicts": audit["context_conflicts"]})
        details[backend] = rows
        summaries[backend] = {suite: score([row for row in rows if row["suite"] == suite]) for suite in ["existing_gold_25", "diagnostic_30"]}
        summaries[backend]["diagnostic_groups"] = {group: score([row for row in rows if row["group"] == group]) for group in sorted({row["group"] for row in rows if row["suite"] == "diagnostic_30"})}
        print(backend, json.dumps(summaries[backend], ensure_ascii=False), flush=True)
    dump(output / "gold_details.json", details)
    dump(output / "gold_metrics.json", summaries)
    return summaries


def compare_independent_gold(output):
    from infrastructure.name_normalization import get_morph
    from infrastructure.spacy_bio import DEFAULT_MODEL, SpacyBioContext, load_spacy
    from tools.data_generation.domain.frame_bio import ACCEPTED, FrameBioAnnotator, type_conflicts
    cases = gold_cases()
    details, summaries = {}, {}
    for backend in ("pymorphy3", "spacy"):
        context = SpacyBioContext(load_spacy(DEFAULT_MODEL)) if backend == "spacy" else None
        annotator = FrameBioAnnotator(get_morph(), context)
        rows = []
        for case in cases:
            tokens, results, _ = annotator.annotate(case["text"], case["frame"])
            type_conflicts(case["frame"], results)
            rows.append({key: case[key] for key in ("id", "suite", "group", "text", "expected")} | {
                "predicted": sorted((m["entity"], m["start"], m["end"])
                                    for result in results.values() for m in result["matches"]),
                "tokens": tokens,
                "entity_statuses": {name: result["status"] for name, result in results.items()},
                "needs_review": any(result["status"] not in ACCEPTED for result in results.values()),
                "suggestions": [],
            })
        details[backend] = rows
        summaries[backend] = {suite: score([row for row in rows if row["suite"] == suite])
                              for suite in ("existing_gold_25", "diagnostic_30")}
    dump(output / "independent_gold_details.json", details)
    dump(output / "independent_gold_metrics.json", summaries)
    return summaries


def compare_corpora(output, schemas):
    from scripts.generate_frame_bio import generate
    from infrastructure.bio_review_export import excluded_records, export_excluded
    rows = []
    for schema in schemas:
        name = "project" if schema.parent.name == "domain" else schema.parent.name
        input_hashes = None
        for backend in ["pymorphy3", "spacy"]:
            os.environ["BIO_NLP_BACKEND"] = backend
            directory = output / f"{name}_{backend}"
            started = time.perf_counter()
            summary = generate(directory, schema_path=schema)
            current_hashes = summary["schema_sha256"], summary["dictionary_sha256"]
            if input_hashes is not None and current_hashes != input_hashes:
                raise ValueError(f"Схема или словарь {name} изменились между прогонами; сравнение недействительно")
            input_hashes = current_hashes
            report = json.loads((directory / "annotation_report.json").read_text(encoding="utf-8"))
            rejected = excluded_records(report)
            for format in ["csv", "txt"]:
                (directory / f"excluded_phrases.{format}").write_bytes(export_excluded(report, format))
            rows.append({"domain": name, "backend": backend, "seconds_including_load": round(time.perf_counter() - started, 3),
                         **{key: summary[key] for key in ["phrases", "dictionary_checked", "needs_review", "semantic_suggestions", "match_methods", "schema_sha256", "dictionary_sha256", "pipeline_sha256", "morphology_versions"]},
                         **{key: summary[key] for key in ("entity_examples", "ready_entity_phrases",
                                                         "entity_review_phrases", "combined_statuses", "per_entity")},
                         "reasons": dict(Counter(code for row in rejected for code in row["reason_codes"]))})
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    dump(output / "corpus_metrics.json", rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--schema", action="append", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    previous = os.environ.get("BIO_NLP_BACKEND")
    try:
        gold = compare_gold(args.output)
        independent = compare_independent_gold(args.output)
        corpus = compare_corpora(args.output, args.schema or [ROOT / "domains/ecoassistant/schema.py", ROOT / "domains/med/schema.py"])
        dump(args.output / "summary.json", {"gold": gold, "independent_gold": independent, "corpora": corpus,
             "limitations": ["Диагностические примеры созданы после внедрения, это не независимый случайный тест.",
                             "На полных схемах нет сплошной ручной разметки: готовность фразы не является метрикой точности.",
                             "extended_dictionary_control отделяет поддержку глагольных словоформ от пользы нейросетевого контекста.",
                             "Время включает разную стоимость первого запуска, не является чистым сравнением скорости."]})
    finally:
        if previous is None:
            os.environ.pop("BIO_NLP_BACKEND", None)
        else:
            os.environ["BIO_NLP_BACKEND"] = previous


if __name__ == "__main__":
    main()
