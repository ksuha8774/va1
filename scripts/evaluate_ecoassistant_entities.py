"""Compare OBJECT_NAME, LOCATION and PROPERTY extraction with fixed local weights."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from application.training_data import training_phrase_key
from application.use_cases import AnalyzeTicketSchemaDrivenUseCase
from framework_domain.bio_conversion import from_bio
from infrastructure.active_domain import active_profile
from infrastructure.extractors import SmartEntityExtractor
from infrastructure.schema_analysis import SchemaAnalysis


class EmptyNer:
    def extract(self, text, slot):
        return []


class FixedFrame:
    def __init__(self):
        self.name = None

    def classify(self, text):
        return self.name, 1.0


def metrics(records, method, *, compare_values=False):
    tp = fp = fn = exact = negative_count = false_extractions = 0
    normalization_total = normalized = 0
    for row in records:
        gold, predicted = row["gold"], row["methods"][method]
        keys = ("start", "end", "value") if compare_values else ("start", "end")
        known = Counter(tuple(slot[key] for key in keys) for slot in gold)
        detected = Counter(tuple(slot[key] for key in keys) for slot in predicted)
        tp += (known & detected).total()
        fp += (detected - known).total()
        fn += (known - detected).total()
        exact += known == detected
        negative_count += not gold
        false_extractions += not gold and bool(predicted)
        if compare_values:
            by_span = {(slot["start"], slot["end"]): slot["value"] for slot in gold}
            for slot in predicted:
                coordinates = slot["start"], slot["end"]
                if coordinates in by_span:
                    normalization_total += 1
                    normalized += slot["value"] == by_span[coordinates]
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "exact_queries": exact, "total_queries": len(records),
        "negative_queries": negative_count, "false_extraction_on_negative": false_extractions,
        "false_extraction_rate": false_extractions / negative_count if negative_count else None,
        "normalization_at_gold_boundaries": normalized / normalization_total if normalization_total else None,
        "normalization_total": normalization_total,
    }


def pack(values, task):
    return [{"start": slot.start, "end": slot.end, "surface": slot.raw_text, "value": slot.text_value}
            for slot in values if slot.description.entity.name == task]


def evaluate(root, task, dataset, *, legacy_frame=None):
    profile = active_profile(root)
    engine = SchemaAnalysis(profile)
    status = engine.status()
    frames = engine.schema.get_schema()
    description = next(slot for frame in frames.values() for slot in frame.slots if slot.entity.name == task)
    bert_case = engine.case("2")
    backend = bert_case.extractor.slot_extractor
    model = backend._load(task)
    if model is None:
        raise ValueError(f"Нет локальной NER-модели для {task}")
    fixed = FixedFrame()
    processor = engine.settings.SLOT_POSTPROCESSOR
    dictionary = AnalyzeTicketSchemaDrivenUseCase(
        fixed, SmartEntityExtractor(EmptyNer(), engine.settings.EXTRACTION_POLICIES),
        engine.schema, processor,
    )
    candidates = []

    def trace_combined(text, frame):
        tagged = bert_case.extractor.extract_with_sources(text, frame)
        if frame.entity.name == task:
            candidates.extend({"source": source, **pack([slot], task)[0]} for slot, source in tagged)
        return [slot for slot, _ in tagged]

    combined = AnalyzeTicketSchemaDrivenUseCase(fixed, trace_combined, engine.schema, processor)
    content = dataset.read_bytes()
    inputs = json.loads(content)
    texts = [row["text"] for row in inputs]
    training = Path(root) / status["model_paths"][task]
    rows_path = training.parent / "dataset.json"
    trained = ({training_phrase_key(row["text"]) for row in json.loads(rows_path.read_bytes())}
               if rows_path.is_file() else set())
    overlap = sum(training_phrase_key(text) in trained for text in texts)
    if overlap and not legacy_frame:
        raise ValueError(f"Контрольный набор пересекается с обучающим снимком: {overlap}")
    known_values = all("canonical_values" in row for row in inputs)
    records = []
    for row, raw in zip(inputs, model.pipe(texts, batch_size=16), strict=True):
        text = row["text"]
        expected = row.get("class") or legacy_frame
        if expected not in frames:
            raise ValueError(f"Нет эталонного фрейма: {text!r}")
        annotated = row.get("annotated_entities")
        layer = from_bio(row, {task: description.entity}, annotated)
        values = row.get("canonical_values", [None] * len(layer.mentions))
        gold = [{"start": mention.start, "end": mention.end, "value": value,
                 "surface": text[mention.start:mention.end]}
                for mention, value in zip(layer.mentions, values, strict=True)]
        if not legacy_frame and gold and not any(s.entity.name == task for s in frames[expected].slots):
            raise ValueError(f"Эталонный фрейм {expected} не имеет слота {task}")
        allowed = frames[expected].slot_rules.get(task, {}).get("allowed_values")
        if known_values and allowed is not None and any(item["value"] not in allowed for item in gold):
            raise ValueError(f"Значение вне правил фрейма {expected}: {text!r}")
        outputs = {
            "ner": [{"start": item["start"], "end": item["end"], "surface": text[item["start"]:item["end"]],
                     "score": float(item["score"])} for item in raw
                    if item["entity_group"] == task or item["entity_group"].startswith(task + "_")],
        }
        fixed.name = expected
        candidates.clear()
        for key, scenario in (("dictionary", dictionary), ("combined", combined)):
            result = scenario.execute(text)
            outputs[key] = pack(result.specific_slots, task)
        routes = {}
        if not legacy_frame:
            for mode in ("2", "ce"):
                result = engine.analyze(text, mode)
                routes[mode] = result["category"]
                outputs[mode] = [{"start": slot["start"], "end": slot["end"], "value": slot["value"],
                                  "surface": slot["raw_text"]}
                                 for slot in result["slots"] if slot["entity"] == task]
        records.append({"text": text, "expected_frame": expected, "routes": routes,
                        "gold": gold, "methods": outputs, "oracle_before_slot_rules": list(candidates)})
    summary = {}
    for method in records[0]["methods"]:
        summary[method] = {"span": metrics(records, method)}
        if method != "ner" and known_values:
            summary[method]["span_and_value"] = metrics(records, method, compare_values=True)
        if method in {"2", "ce"}:
            summary[method]["routing"] = {
                "wrong_frame": sum(r["routes"][method] != r["expected_frame"] for r in records),
                "positive_wrong_frame": sum(bool(r["gold"]) and r["routes"][method] != r["expected_frame"] for r in records),
                "positive_missing_slot": sum(bool(r["gold"]) and not any(
                    s.entity.name == task for s in frames[r["routes"][method]].slots) for r in records),
            }
    return {"entity": task, "dataset": str(dataset), "sha256": hashlib.sha256(content).hexdigest(),
            "source_sha256": profile.source_hash(), "model_paths": status["model_paths"],
            "training_overlap": overlap, "simulated_legacy_frame": legacy_frame,
            "summary": summary, "records": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entity", required=True, choices=("OBJECT_NAME", "LOCATION", "PROPERTY"))
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--legacy-frame", help="Симуляция фрейма для старого BIO без эталонных категорий")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    result = evaluate(ROOT, args.entity, args.dataset, legacy_frame=args.legacy_frame)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
