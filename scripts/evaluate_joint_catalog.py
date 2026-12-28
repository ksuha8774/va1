"""Проверяет единый Cross-Encoder без подстановки правильного фрейма и кандидатов."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from infrastructure.schema_source import read_schema_details
from scripts.evaluate_joint_cross_encoder import load_pair_scorer, read_json
from scripts.prepare_joint_cross_encoder import frame_candidate, slot_candidate


def predict(text, frames, score):
    def rank(candidates):
        rows = [{"query": text, "candidate": description} for description in candidates]
        scores = score(rows)
        return max(range(len(scores)), key=scores.__getitem__)

    frame = frames[rank([frame_candidate(frame) for frame in frames])]
    candidates = []
    for slot in frame.slots:
        entity = slot.entity
        if not frame.slot_rules.get(entity.name, {}).get("single"):
            raise ValueError(f"Проверка каталога поддерживает только одиночные слоты: {entity.name}")
        values = [None, *sorted({value.value for value in entity.values})]
        candidates.append((entity.name, values))

    rows = [{"query": text, "candidate": slot_candidate(slot, value)}
            for slot, values in candidates for value in values]
    scores = score(rows) if rows else []
    slots, counts = {}, {}
    start = 0
    for slot, values in candidates:
        end = start + len(values)
        index = max(range(start, end), key=scores.__getitem__) - start
        slots[slot] = values[index]
        counts[slot] = len(values)
        start = end
    return frame.category.name, slots, counts


def evaluate(checks, frames, score):
    totals, correct = Counter(), Counter()
    examples = []
    for check in checks:
        start = perf_counter()
        expected_slots = {slot: values[0] if values else None for slot, values in check["slots"].items()}
        frame, slots, counts = predict(check["text"], frames, score)
        totals.update(["frame", "joint"])
        correct["frame"] += frame == check["frame"]
        correct["joint"] += frame == check["frame"] and slots == expected_slots
        for slot, expected in expected_slots.items():
            for metric in ["slots", slot] + (["absent_slots"] if expected is None else []):
                totals[metric] += 1
                correct[metric] += slot in slots and slots[slot] == expected
        row = {"text": check["text"], "expected_frame": check["frame"], "predicted_frame": frame,
               "expected_slots": expected_slots, "predicted_slots": slots,
               "candidates_by_slot": counts, "seconds": round(perf_counter() - start, 2)}
        print(json.dumps(row, ensure_ascii=False), flush=True)
        examples.append(row)
    metrics = {metric: {"correct": correct[metric], "total": total} for metric, total in totals.items()}
    return {"metrics": metrics, "examples": examples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--checks", type=Path, required=True)
    parser.add_argument("--case", type=int, action="append", help="Номер фразы в файле, начиная с 1")
    parser.add_argument("--threads", type=int, choices=range(1, 17), default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Выберите новый файл отчёта")
    checks = read_json(args.checks)
    if args.case:
        if any(not 1 <= number <= len(checks) for number in args.case):
            parser.error("Номер фразы отсутствует в файле")
        checks = [checks[number - 1] for number in args.case]

    import torch
    torch.set_num_threads(args.threads)
    frames, _, _ = read_schema_details(ROOT / "domains/ecoassistant/schema.py")
    result = evaluate(checks, frames, load_pair_scorer(args.model, batch_size=32))
    with args.output.open("x", encoding="utf-8") as file:
        json.dump({"model": str(args.model), "ranking_scope": "full_catalog_at_predicted_frame", **result},
                  file, ensure_ascii=False, indent=2)
    print(result["metrics"], flush=True)


if __name__ == "__main__":
    main()
