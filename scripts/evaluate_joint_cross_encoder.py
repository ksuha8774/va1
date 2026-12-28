"""Проверяет фрейм и значения одиночных слотов на группах из split.json.

Для оценки слотов используется правильный фрейм и кандидаты из пар. Полное
совпадение требует правильного фрейма и всех слотов. Это тест ранжирования,
в котором правильные кандидаты присутствуют в наборе для каждой фразы.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from application.prepare_classification import PrepareFrameClassificationUseCase
from infrastructure.schema_source import read_schema_details
from scripts.prepare_joint_cross_encoder import prepare_pairs


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_pair_scorer(model_path, batch_size=16):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True).to(device).eval()
    if model.config.num_labels != 1:
        raise ValueError("У модели должен быть один выход для оценки пары")
    @torch.inference_mode()
    def score(rows):
        scores = []
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            inputs = tokenizer([row["query"] for row in batch], [row["candidate"] for row in batch],
                               padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            scores.extend(model(**inputs).logits[:, 0].float().cpu().tolist())
        return scores

    return score


def summarize(rows, scores):
    by_query = defaultdict(lambda: defaultdict(list))
    for row, score in zip(rows, scores, strict=True):
        key = (row["candidate_type"], row.get("entity_name"))
        by_query[row["query"]][key].append((row, score))

    totals, correct = Counter(), Counter()
    examples = []
    for query, candidates in by_query.items():
        frame_rows = candidates["frame", None]
        expected_frame = next(row["candidate_category"] for row, _ in frame_rows if row["label"] == 1)
        predicted_frame = max(frame_rows, key=lambda pair: pair[1])[0]["candidate_category"]
        totals["frame"] += 1
        correct["frame"] += expected_frame == predicted_frame
        expected_slots, predicted_slots = {}, {}
        for (kind, slot), options in candidates.items():
            if kind != "slot":
                continue
            positive = [row["candidate_value"] for row, _ in options if row["label"] == 1]
            if len(positive) != 1:
                raise ValueError(f"Для {slot} должно быть одно ожидаемое значение или его отсутствие")
            expected, = positive
            predicted = max(options, key=lambda pair: pair[1])[0]["candidate_value"]
            expected_slots[slot] = expected
            predicted_slots[slot] = predicted
            for metric in ["slots", slot] + (["absent_slots"] if expected is None else []):
                totals[metric] += 1
                correct[metric] += expected == predicted
        totals["joint"] += 1
        correct["joint"] += expected_frame == predicted_frame and expected_slots == predicted_slots
        examples.append({"text": query, "group_id": frame_rows[0][0]["group_id"],
                         "expected_frame": expected_frame, "predicted_frame": predicted_frame,
                         "expected_slots": expected_slots, "predicted_slots": predicted_slots})
    return {"metrics": {metric: {"correct": correct[metric], "total": total} for metric, total in totals.items()},
            "examples": examples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--checks", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--comparison-dataset", type=Path,
                        help="Прежние пары для сопоставимого теста на тех же кандидатах")
    args = parser.parse_args()

    import torch
    torch.set_num_threads(2)
    pairs = read_json(args.dataset)
    comparison = read_json(args.comparison_dataset) if args.comparison_dataset else pairs
    groups = set(read_json(args.model / "split.json")["validation_queries"])
    validation = [row for row in comparison if row["group_id"] in groups]
    if not validation or {row["group_id"] for row in validation} != groups:
        raise ValueError("Датасет не совпадает с проверочными группами из split.json")
    suites = {"validation": validation}
    if args.checks:
        annotations = read_json(args.checks)
        frames, _, _ = read_schema_details(ROOT / "domains/ecoassistant/schema.py")
        checks = prepare_pairs(annotations, frames)
        phrase_key = PrepareFrameClassificationUseCase.phrase_key
        if {phrase_key(row["query"]) for row in checks} & {phrase_key(row["query"]) for row in pairs}:
            raise ValueError("Дополнительные проверки пересекаются с датасетом")
        suites["extra_checks"] = checks

    models = {"joint": args.model}
    if args.baseline:
        models["starting_weights"] = args.baseline
    rows = [row for suite in suites.values() for row in suite]
    result = {"ranking_scope": "sampled_candidates_given_gold_frame_for_slots", "model_paths": {
        name: str(path) for name, path in models.items()}, "models": {}}
    for name, path in models.items():
        all_scores = load_pair_scorer(path)(rows)
        start = 0
        result["models"][name] = {}
        for suite, examples in suites.items():
            end = start + len(examples)
            summary = summarize(examples, all_scores[start:end])
            result["models"][name][suite] = summary
            print(f"{name} / {suite}: {summary['metrics']}", flush=True)
            start = end
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
