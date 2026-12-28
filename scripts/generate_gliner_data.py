"""Prepare offline span and intent data for GLiNER and the original v0.5 checkpoint."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import sleep

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from infrastructure.data.information_model_repository import get_model_repository
from infrastructure.bio_provenance import morphology_versions
from infrastructure.name_normalization import get_morph
from infrastructure.schema_source import model_source_hash, read_model_sources, read_schema_details
from infrastructure.spacy_bio import frame_nlp
from scripts.generate_frame_bio import _apply_reviewed, write_json
from tools.data_generation.domain.frame_bio import MATCHED, FrameBioAnnotator, type_conflicts
from tools.data_generation.domain.gliner_data import accepted_phrase, intent_examples, intent_labels, phrase_key, span_example


MODEL_ID = "knowledgator/gliner-multitask-large-v0.5"
MODEL_REVISION = "7a95e168036db9ec6f914c0cc6b218edbd87f310"
CONFIG_SHA256 = "f7ffe0e786d3df82a08aa62b5d0fa1649a787f2b33f8173d41a3627fe6bd6b7f"
GLINER_VERSION = "0.2.15"
# В 0.2.15 изменились зависимости ONNX, формат модели и разметки сохранён.
GLINER_ARTIFACT_VERSIONS = {"0.2.14", GLINER_VERSION}


def _checkpoint_splitter(snapshot):
    if version("gliner") != GLINER_VERSION:
        raise ValueError(f"This exporter requires gliner=={GLINER_VERSION}")
    from gliner.data_processing.tokenizer import WordsSplitter

    content = (snapshot / "gliner_config.json").read_bytes()
    if sha256(content).hexdigest() != CONFIG_SHA256:
        raise ValueError(f"Expected the config of {MODEL_ID} at revision {MODEL_REVISION}")
    config = json.loads(content)
    return WordsSplitter(config["words_splitter_type"]), {
        "max_len": config["max_len"], "max_types": config["max_types"],
    }


def _holdouts(paths):
    keys, inputs = set(), []
    for path in paths:
        data = path.read_bytes()
        text = data.decode("utf-8-sig")
        if path.suffix.lower() == ".jsonl":
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            rows = json.loads(text)
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Expected a nonempty independent text dataset: {path}")
        keys.update(phrase_key(row if isinstance(row, str) else row["text"]) for row in rows)
        inputs.append({"path": str(path), "sha256": sha256(data).hexdigest(), "rows": len(rows)})
    return keys, inputs


def _reviews(frames, path):
    phrases = {}
    reviews = defaultdict(list)
    for frame in frames:
        category = frame.category.name
        texts = dict.fromkeys(frame.category.phrases)
        for phrase in frame.training_phrases:
            texts[phrase.text] = None
            reviews[category, phrase.text].append(phrase)
        phrases[category] = texts
    if path is not None:
        archive = get_model_repository(path).load()
        for frame in archive.frames:
            category = frame.category.name
            for phrase in frame.training_phrases:
                if phrase.text not in phrases.get(category, ()):
                    raise ValueError(f"Reviewed phrase is not present in the schema: {category}, {phrase.text!r}")
                reviews[category, phrase.text].append(phrase)
    return phrases, reviews


def _append_span(dataset, audit, category, text, tokens, results, targets, splitter, limits):
    phrase = accepted_phrase(text, tokens, targets, results)
    row, excluded, problem = span_example(phrase, splitter, **limits)
    layers = {}
    for name in targets:
        result = results.get(name)
        if result is None:
            continue
        active = row is not None and name in phrase.annotated_entities and name not in excluded
        layers[name] = {
            "status": result["status"], "source": result["source"], "active": active,
            "spans": [[match["start"], match["end"]] for match in result["matches"]],
        }
        if name in excluded:
            layers[name]["excluded"] = excluded[name]
    record = {"category": category, "text": text, "layers": layers}
    if problem is None:
        record["dataset_index"] = len(dataset)
        dataset.append(row)
    else:
        record["excluded"] = problem
    audit.append(record)


def _span_summary(dataset, audit, targets):
    per_entity = {name: Counter() for name in targets}
    for record in audit:
        if record.get("excluded") == "independent_test":
            continue
        for name, counts in per_entity.items():
            layer = record["layers"].get(name)
            if layer is None:
                counts["not_annotated"] += 1
                continue
            counts[layer["status"]] += 1
            if layer["active"]:
                counts[f"active_{layer['status']}"] += 1
                if layer["source"] != "reviewed":
                    risk = ("automatic_positive_completeness_unverified" if layer["status"] == MATCHED
                            else "automatic_absence_closed_dictionary")
                    counts[risk] += 1
            elif "excluded" in layer:
                counts[layer["excluded"]] += 1
    return {
        "rows": len(dataset), "positive_rows": sum(bool(row["ner"]) for row in dataset),
        "negative_only_rows": sum(not row["ner"] for row in dataset),
        "spans": sum(len(row["ner"]) for row in dataset),
        "negative_labels": sum(len(row["negatives"]) for row in dataset),
        "excluded_rows": dict(Counter(record["excluded"] for record in audit if "excluded" in record)),
        "per_entity": {name: dict(counts) for name, counts in per_entity.items()},
    }


def span_examples(frames, targets, reviewed, holdout_keys, splitter, limits, strict_nlp):
    if not targets:
        raise ValueError("В схеме не выбраны NER-сущности")
    phrases, reviews = _reviews(frames, reviewed)
    nlp, context = frame_nlp()
    if strict_nlp and nlp.get("fallback_reason"):
        raise ValueError(nlp["fallback_reason"])
    annotator = FrameBioAnnotator(get_morph(), context, nlp["semantic_diagnostics"])
    annotator.validate(frames)
    modes = ["automatic", "reviewed"] if reviews else ["automatic"]
    datasets = {mode: [] for mode in modes}
    audits = {mode: [] for mode in modes}
    for frame in frames:
        category = frame.category.name
        allowed_review = {slot.entity.name for slot in frame.slots} | targets.keys()
        for text in phrases[category]:
            if phrase_key(text) in holdout_keys:
                for audit in audits.values():
                    audit.append({"category": category, "text": text, "excluded": "independent_test"})
                continue
            tokens, results, _ = annotator.annotate(text, frame)
            annotations = reviews.get((category, text))
            reviewed_results = deepcopy(results) if annotations else results
            if annotations:
                # Use the same verified-layer precedence as the BIO preparation.
                _apply_reviewed(text, tokens, reviewed_results, annotations, allowed_review)
                type_conflicts(frame, reviewed_results)
            type_conflicts(frame, results)
            for mode in modes:
                selected = reviewed_results if mode == "reviewed" else results
                _append_span(datasets[mode], audits[mode], category, text, tokens, selected,
                             targets, splitter, limits)
    return datasets, audits, nlp


def generate(*, schema, snapshot, output, reviewed=None, holdouts=(), tasks=("intents", "slots"),
             intent_label_mode="description", strict_nlp=False, examples_path=None, examples_mode=None):
    if output.exists():
        raise FileExistsError(output)
    if not tasks or set(tasks) - {"intents", "slots"}:
        raise ValueError("Выберите допустимые задачи GLiNER")
    splitter, limits = _checkpoint_splitter(snapshot)
    holdout_keys, holdout_inputs = _holdouts(holdouts)
    sources = read_model_sources(schema)
    frames, _, settings = read_schema_details(schema, sources=sources)
    all_entities = {slot.entity.name: slot.entity for frame in frames for slot in frame.slots}
    targets = {name: all_entities[name] for name in settings["ner_entities"]}
    reviewed = reviewed if "slots" in tasks else None
    reviewed_hash, nlp, intents, intent_summary = None, None, None, None
    datasets, audits, errors = {}, {}, {}
    additional_audit = None
    if "intents" in tasks:
        try:
            intent_frames = frames
            if examples_path is not None:
                from application.additional_examples import load_examples, prepare_examples
                examples, digest = load_examples(examples_path)
                intent_frames, additional_audit = prepare_examples(frames, examples, examples_mode, holdout_keys)
                additional_audit.update(input_sha256=digest, holdouts=holdout_inputs)
            intents, audit = intent_examples(intent_frames, splitter, holdout_keys, label_mode=intent_label_mode, **limits)
            intent_summary = {
                "rows": len(intents), "excluded_rows": dict(Counter(r["excluded"] for r in audit if "excluded" in r)),
                "records": audit, "label_mode": intent_label_mode, "labels": intent_labels(frames, intent_label_mode),
            }
        except Exception as exc:
            errors["intents"] = str(exc) or type(exc).__name__
    if "slots" in tasks:
        try:
            reviewed_hash = sha256(reviewed.read_bytes()).hexdigest() if reviewed is not None else None
            datasets, audits, nlp = span_examples(frames, targets, reviewed, holdout_keys, splitter, limits, strict_nlp)
        except Exception as exc:
            errors["slots"] = str(exc) or type(exc).__name__
    if read_model_sources(schema) != sources or (
        reviewed_hash is not None and sha256(reviewed.read_bytes()).hexdigest() != reviewed_hash
    ):
        raise ValueError("The schema or reviewed annotations changed during preparation")
    report = {
        "model_id": MODEL_ID, "revision": MODEL_REVISION, "config_sha256": CONFIG_SHA256,
        "gliner_version": GLINER_VERSION, "schema": str(schema), "schema_sha256": model_source_hash(sources),
        "nlp": nlp, "reviewed_archive": str(reviewed) if reviewed else None, "reviewed_sha256": reviewed_hash,
        "morphology": morphology_versions(nlp) if nlp is not None else None,
        "independent_tests": holdout_inputs, "independent_test_unique_texts": len(holdout_keys),
        "target_entities": list(targets), "slot_label_mode": "entity_name", "errors": errors,
        "risk": ("Automatic positives may omit other mentions of the same active type. "
                 "Unmarked positions of an active type contribute negative targets. "
                 "Automatic ABSENT is conditional on the frame's closed dictionary."),
        "intents": intent_summary,
        "spans": {mode: {**_span_summary(datasets[mode], audits[mode], targets), "records": audits[mode]}
                  for mode in datasets},
    }
    if additional_audit is not None:
        report["additional_examples"] = {"mode": additional_audit["mode"],
                                         "input_sha256": additional_audit["input_sha256"],
                                         "accepted": len(additional_audit["accepted"]),
                                         "rejected": len(additional_audit["rejected"])}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "dataset"
        staged.mkdir()
        if intents is not None:
            write_json(staged / "intents.json", intents)
        for mode, dataset in datasets.items():
            write_json(staged / f"span_{mode}.json", dataset)
        if additional_audit is not None:
            from application.additional_examples import save_audit
            save_audit(staged, additional_audit)
        write_json(staged / "report.json", report)
        # Windows can temporarily lock a new artifact while indexing it.
        for attempt in range(5):
            try:
                staged.rename(output)
                break
            except PermissionError:
                if attempt == 4 or sys.platform != "win32" or output.exists():
                    raise
                sleep(0.1 * (attempt + 1))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schema", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, default=ROOT / "models/base" / MODEL_ID, help="Local directory with the original GLiNER config")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the datasets and report")
    parser.add_argument("--reviewed", type=Path, help="Optional verified annotations in the information model format")
    parser.add_argument("--holdout", type=Path, action="append", default=[],
                        help="Independent JSON or JSONL text dataset; repeat for multiple sources")
    parser.add_argument("--task", choices=("intents", "slots"), action="append")
    parser.add_argument("--intent-label-mode", choices=("description", "name"), default="description")
    parser.add_argument("--strict-nlp", action="store_true")
    parser.add_argument("--additional-examples", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--examples-mode", choices=("additional_only", "combined"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    report = generate(schema=args.schema, snapshot=args.snapshot, output=args.output,
                      reviewed=args.reviewed, holdouts=args.holdout, tasks=args.task or ("intents", "slots"),
                      intent_label_mode=args.intent_label_mode, strict_nlp=args.strict_nlp,
                      examples_path=args.additional_examples, examples_mode=args.examples_mode)
    print(f"{args.output}: {(report['intents'] or {}).get('rows', 0)} intent rows; "
          + ", ".join(f"{mode}: {summary['rows']} span rows" for mode, summary in report["spans"].items()))
    for task, error in report["errors"].items():
        print(f"{task}: {error}")


if __name__ == "__main__":
    main()
