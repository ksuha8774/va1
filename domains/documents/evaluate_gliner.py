"""Evaluate one shared or two fine-tuned GLiNER checkpoints on the frozen Documents test."""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
from statistics import mean
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

# Also applies to encoder and tokenizer loading inside the legacy package.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import psutil
import torch
from gliner import GLiNER
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from infrastructure.ml.transformers_adapters import GLiNERClassifier, GLiNERSlotExtractor
from .evaluate import evaluate_intents, extraction_metrics, ratio, span_record, type_errors
from .research_data import GOLD, SUITES, load_gold, schema_frames, slot_names
from .research_data import NER_ENTITIES


MODEL_ID = "knowledgator/gliner-multitask-large-v0.5"
DOCUMENT_TYPE = "DOCUMENT_TYPE"
ABSTAIN = "Не определено"


def memory():
    info = psutil.Process().memory_info()
    return {"rss_bytes": info.rss, "peak_working_set_bytes": getattr(info, "peak_wset", None)}


def load_adapters(snapshot, labels, *, slot_snapshot=None, device="cpu"):
    start = perf_counter()
    slot_snapshot = slot_snapshot or snapshot
    slots = GLiNERSlotExtractor(model_name=str(slot_snapshot))
    if slot_snapshot == snapshot:
        with patch.object(GLiNER, "from_pretrained", return_value=slots.model):
            classifier = GLiNERClassifier(model_name=str(snapshot), class_names=list(labels))
    else:
        classifier = GLiNERClassifier(model_name=str(snapshot), class_names=list(labels))
        classifier.model.to(device).eval()
    slots.model.to(device).eval()
    return classifier, slots, perf_counter() - start


def observe(model, run):
    """Keep the original return value and the response seen by the adapter."""
    raw, errors = [], []
    predict = model.predict_entities

    def record(*args, **kwargs):
        try:
            response = predict(*args, **kwargs)
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
            raise
        raw.extend(row | {"score": float(row["score"])} for row in response)
        return response

    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)
    start = perf_counter()
    with patch.object(model, "predict_entities", side_effect=record):
        result = run()
    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)
    return result, raw, errors, perf_counter() - start


def classification_scores(rows, labels, field):
    gold = [row["frame"] for row in rows]
    predicted = [row["intent"][field] for row in rows]
    p, r, f, support = precision_recall_fscore_support(gold, predicted, labels=labels, zero_division=0)
    matrix = confusion_matrix(gold, predicted, labels=[*labels, ABSTAIN])[:len(labels)]
    return {
        "accuracy": accuracy_score(gold, predicted),
        "macro_precision": float(mean(p)), "macro_recall": float(mean(r)), "macro_f1": float(mean(f)),
        "by_frame": {label: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                              "support": int(support[i])} for i, label in enumerate(labels)},
        "confusion_rows": labels, "confusion_columns": [*labels, ABSTAIN], "confusion_matrix": matrix.tolist(),
        "without_model_answer": sum(not row["intent"]["raw"] for row in rows),
        "exceptions": sum(bool(row["intent"]["errors"]) for row in rows),
    }


def spans(items):
    return Counter((row["entity"], row["start"], row["end"]) for row in items)


def micros(examples, names):
    tp = fp = fn = exact = boundary = 0
    for row in examples:
        expected = [s for s in row["expected"] if s["entity"] in names]
        predicted = [s for s in row["predicted"] if s["entity"] in names]
        gold, guesses = spans(expected), spans(predicted)
        hit = (gold & guesses).total()
        tp += hit
        fn += gold.total() - hit
        fp += guesses.total() - hit
        exact += gold == guesses
        boundary += sum(count for (name, start, end), count in (guesses - gold).items()
                        if any(s["entity"] == name and start < s["end"] and s["start"] < end for s in expected))
    return {"precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn),
            "exact_match_queries": ratio(exact, len(examples)), "exact_match_count": exact,
            "exact_coordinates": ratio(tp, tp + fn), "true_positive": tp, "false_positive": fp,
            "false_negative": fn, "boundary_overlap_false_positives": boundary}


def diagnostics(examples):
    leading_zeros, extra_prepositions = [], []
    prefix = re.compile(r"^(?:в|во|к|ко|на|от|до|за|по|с|со|из|около|после|перед)(?:\s|$)", re.I)
    for row in examples:
        for gold in row["expected"]:
            overlapping = [p for p in row["predicted"] if p["entity"] == gold["entity"]
                           and p["start"] < gold["end"] and gold["start"] < p["end"]]
            if gold["entity"] == "DOCUMENT_NUMBER" and re.match(r"^0\d", gold["raw_text"]):
                leading_zeros.append({"id": row["id"], "gold": gold["raw_text"],
                                      "exact": any(p["value"] == gold["value"]
                                                   and spans([p]) == spans([gold]) for p in overlapping),
                                      "predicted": [p["value"] for p in overlapping]})
            for prediction in overlapping:
                extra = row["text"][prediction["start"]:gold["start"]]
                if prefix.match(extra.strip()):
                    extra_prepositions.append({"id": row["id"], "entity": gold["entity"], "extra_prefix": extra,
                                               "gold": gold["raw_text"], "predicted": prediction["raw_text"]})
    return {"leading_zeros": leading_zeros, "extra_prepositions": extra_prepositions}


def extraction_scores(rows, mode, names):
    names = set(names)
    examples = []
    for row in rows:
        selected = row["modes"][mode]
        expected = [s for s in row["spans"] if s["entity"] in names]
        predicted = [s for name in selected for s in row["slots"][name]["adapted"]]
        # Gold-frame targets for the pipeline include both missed and extra slot types.
        targets = names if mode in {"all_five", "document_type"} else names & (set(selected) | set(row["gold_targets"]))
        examples.append({"id": row["id"], "text": row["text"], "suite": row["suite"],
                         "expected": expected, "predicted": predicted, "probe": predicted,
                         "targets": sorted(targets)})

    def summarize(items, types):
        return {"all_spans": micros(items, types),
                "prior_evaluator": extraction_metrics(items, types, coordinates=True)}

    number_10 = [row for row in examples if any(re.search(r"(?<!\d)10(?!\d)", span["value"])
                                               for span in row["expected"])]
    return {
        "overall": summarize(examples, names),
        "by_entity": {name: summarize([row for row in examples if name in row["targets"]], {name})
                      for name in sorted(names)},
        "by_suite": {suite: summarize([row for row in examples if row["suite"] == suite], names)
                     for suite in SUITES},
        "number_10": {"queries": len(number_10), "overall": summarize(number_10, names),
                      "by_gold_role": {name: summarize(
                          [row for row in number_10 if any(s["entity"] == name
                            and re.search(r"(?<!\d)10(?!\d)", s["value"]) for s in row["expected"])], {name})
                          for name in sorted(names)}},
        "wrong_type_overlaps": type_errors(examples, coordinates=True),
        "diagnostics": diagnostics(examples),
    }


def joint_exact_match(rows, names):
    correct = 0
    for row in rows:
        expected = [span for span in row["spans"] if span["entity"] in names]
        predicted = [span for name in row["modes"]["predicted_frame"]
                     for span in row["slots"][name]["adapted"]]
        correct += row["intent"]["adapter_frame"] == row["frame"] and spans(expected) == spans(predicted)
    return {"correct_intent_and_exact_spans": correct, "queries": len(rows),
            "rate": ratio(correct, len(rows))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, help="Shared checkpoint, as in the zero-shot run")
    parser.add_argument("--intent-snapshot", type=Path, help="Checkpoint trained for classification")
    parser.add_argument("--slot-snapshot", type=Path, help="Checkpoint trained for slot extraction")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.snapshot and (args.intent_snapshot or args.slot_snapshot):
        parser.error("Use --snapshot alone or use --intent-snapshot and --slot-snapshot together")
    if not args.snapshot and not (args.intent_snapshot and args.slot_snapshot):
        parser.error("Supply --snapshot or both task checkpoints")
    paths = [path.resolve() for path in (args.snapshot or args.intent_snapshot, args.snapshot or args.slot_snapshot)]
    snapshots = []
    for path in paths:
        weights = next((name for name in ("model.safetensors", "pytorch_model.bin") if (path / name).is_file()), None)
        if weights is None or not (path / "gliner_config.json").is_file():
            parser.error(f"Нужен локальный снимок GLiNER: {path}")
        snapshots.append({"path": str(path), "revision": path.name, "weights_file": weights})
    if args.output.exists():
        parser.error("Нужен локальный снимок GLiNER и новый выходной JSON")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA недоступна в используемой сборке PyTorch")
    torch.set_num_threads(args.threads)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    frames = schema_frames()
    labels = {frame.category.description: name for name, frame in frames.items()}
    slots = {slot.entity.name: slot for frame in frames.values() for slot in frame.slots}
    classifier, extractor, loading = load_adapters(paths[0], labels, slot_snapshot=paths[1], device=args.device)
    print(f"Loaded in {loading:.2f} s on {extractor.model.device}", flush=True)
    after_loading = memory()

    def intent(text):
        (description, score), raw, errors, seconds = observe(
            classifier.model, lambda: classifier.classify(text))
        category = labels.get(description, ABSTAIN)
        return {"label": description, "adapter_frame": category, "evidence_frame": category if raw else ABSTAIN,
                "score": score, "raw": raw, "errors": errors, "seconds": seconds}

    def extract(text, name):
        result, raw, _, seconds = observe(extractor.model, lambda: extractor.extract(text, slots[name]))
        adapted = [span_record(slot) | {"score": slot.score} for slot in result]
        return {"raw": raw, "adapted": adapted, "seconds": seconds,
                "value_changes": [row for row in adapted if row["value"] != row["raw_text"]]}

    smoke_text = "Найди договор № 0017"
    smoke = {"text": smoke_text, "intent": intent(smoke_text),
             "number": extract(smoke_text, "DOCUMENT_NUMBER")}
    print(f"Smoke: {smoke['intent']['adapter_frame']}; {smoke['number']['adapted']}", flush=True)

    gold = load_gold()
    records, start = [], perf_counter()
    cache = {}
    primary = tuple(NER_ENTITIES)
    for row in gold:
        text = row["text"]
        decision = cache[text] = intent(text)
        results = {name: extract(text, name) for name in (*primary, DOCUMENT_TYPE)}
        targets = [name for name in primary if name in slot_names(frames[row["frame"]])]
        selected = frames.get(decision["adapter_frame"])
        predicted = [name for name in primary if selected is not None and name in slot_names(selected)]
        records.append(row | {"intent": decision, "slots": results, "gold_targets": targets,
                              "modes": {"all_five": primary, "gold_frame": targets,
                                        "predicted_frame": predicted, "document_type": [DOCUMENT_TYPE]}})
        if len(records) % 10 == 0:
            print(f"{len(records)}/{len(gold)} queries, {perf_counter() - start:.1f} s", flush=True)
    test_seconds = perf_counter() - start

    # Reuse the prior evaluator's same-shape numeric substitutions as a separate test.
    def cached_classify(text):
        if text not in cache:
            cache[text] = intent(text)
        row = cache[text]
        return row["adapter_frame"], row["score"]

    start = perf_counter()
    invariance = evaluate_intents(gold, frames, {"gliner": SimpleNamespace(classify=cached_classify)})["gliner"]
    invariance_seconds = perf_counter() - start
    for row, variant in zip(records, invariance["examples"]):
        text = variant["replacement"]
        row["replacement"] = {"text": text, "intent": cache[text]} if text else None
    kinds = ("all_five", "gold_frame", "predicted_frame", "document_type")
    report = {
        "model": {"id": MODEL_ID, "revision": snapshots[1]["revision"], "weights_file": snapshots[1]["weights_file"],
                  "intent_snapshot": snapshots[0], "slot_snapshot": snapshots[1],
                  "device": str(extractor.model.device), "dtype": str(next(extractor.model.parameters()).dtype),
                  "torch_cuda_available": torch.cuda.is_available(), "torch_cuda_build": torch.version.cuda,
                  "libraries": {name: version(name) for name in ("gliner", "torch", "transformers",
                                                                 "sentencepiece", "onnxruntime-gpu")},
                  "threads": args.threads, "offline": True},
        "protocol": {"gold_sha256": sha256(GOLD.read_bytes()).hexdigest(), "queries": len(gold),
                     "intent_labels": labels, "intent_threshold": classifier.threshold,
                     "slot_label_mode": extractor.slot_label_mode,
                     "slot_labels": {name: extractor.labels_for(slot) for name, slot in slots.items()},
                     "slot_threshold": extractor.threshold, "slot_inference": "one predict_entities call per slot",
                     "scope_evaluation": "reuse independent slot responses by allowed slot names only"},
        "smoke": smoke,
        "classification": {field: {"overall": classification_scores(records, list(frames), field),
                                   "by_suite": {suite: classification_scores(
                                       [row for row in records if row["suite"] == suite], list(frames), field)
                                       for suite in SUITES}}
                           for field in ("adapter_frame", "evidence_frame")},
        "end_to_end_exact_match": {"overall": joint_exact_match(records, primary),
                                  "by_suite": {suite: joint_exact_match(
                                      [row for row in records if row["suite"] == suite], primary) for suite in SUITES}},
        "numeric_replacement": invariance,
        "extraction": {mode: extraction_scores(records, mode, [DOCUMENT_TYPE] if mode == "document_type" else primary)
                       for mode in kinds},
        "performance": {"loading_seconds": loading, "test_wall_seconds": test_seconds,
                        "extra_replacements_seconds": invariance_seconds,
                        "mean_intent_seconds": mean(row["intent"]["seconds"] for row in records),
                        "mean_slotting_seconds": {mode: mean(sum(row["slots"][name]["seconds"]
                                                                 for name in row["modes"][mode]) for row in records)
                                                  for mode in kinds},
                        "memory_after_loading": after_loading, "memory_at_end": memory(),
                        "vram_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
                        "vram_peak_reserved_bytes": torch.cuda.max_memory_reserved() if args.device == "cuda" else None},
        "queries": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
    print(args.output.resolve(), flush=True)


if __name__ == "__main__":
    main()
