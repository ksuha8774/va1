"""Оценка NER активной области на отдельном размеченном BIO-наборе."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from framework_domain.bio_conversion import from_bio
from scripts.ner_evaluation_inputs import NerEvaluationInputs


def evaluate(rows, slot, extractor):
    task = slot.entity.name
    predictions = extractor.pipe([row["text"] for row in rows], batch_size=16)
    tp = fp = fn = exact = 0
    for row, predicted in zip(rows, predictions, strict=True):
        known = from_bio(row, {task: slot.entity})
        gold = Counter((item.start, item.end) for item in known.mentions)
        found = Counter((item["start"], item["end"]) for item in predicted
                        if item["entity_group"] == task or item["entity_group"].startswith(task + "_"))
        tp += (gold & found).total()
        fp += (found - gold).total()
        fn += (gold - found).total()
        exact += gold == found
    return {"precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn), "tp": tp, "fp": fp, "fn": fn,
            "exact": exact, "test_size": len(rows)}


def normalization_errors(extractor, entity):
    errors = []
    for value in entity.values:
        for candidate in [value.value, *value.synonyms[:10]]:
            normalized = extractor._normalize(candidate, entity)
            if normalized != value.value:
                errors.append({"text": candidate, "expected": value.value, "actual": normalized})
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entity", help="Оценить одну NER-сущность активной области")
    parser.add_argument("--dataset", type=Path, help="Отдельный BIO JSON, требуется --entity")
    parser.add_argument("--output", type=Path, help="Новый JSON-файл отчёта")
    parser.add_argument("--min-f1", type=float, help="Показывать метрики только ниже порога")
    parser.add_argument("--norm-errors", action="store_true", help="Дополнительно проверить словарную нормализацию")
    args = parser.parse_args()
    if args.dataset and not args.entity:
        parser.error("--dataset необходимо использовать вместе с --entity")
    if args.output and args.output.exists():
        parser.error("Файл отчёта уже существует, выберите новый путь")

    from infrastructure.ml.transformers_adapters import BertNerSlotExtractor

    try:
        inputs = NerEvaluationInputs(ROOT)
        tasks = [args.entity.upper()] if args.entity else sorted(inputs.entities)
        if not tasks:
            raise ValueError(f"В активной области {inputs.profile.id} не объявлены NER-сущности")
        results = {}
        for task in tasks:
            result = {}
            try:
                model, slot, provenance = inputs.model(task)
                result["model"] = provenance
                rows, source = inputs.holdout(task, slot, model, args.dataset)
                result["dataset"] = source
                print(f"{task} · модель {provenance['run_id'] or 'CURRENT_MODELS'} · {model}", flush=True)
                if provenance["warning"]:
                    print(provenance["warning"], flush=True)
                overlap = source["training_overlap"]
                print(f"Набор {source['path']} · {source['records']} записей · SHA-256 {source['sha256']}")
                print(f"Точные совпадения с обучением: {overlap if overlap is not None else 'нет снимка для сверки'}")
                extractor = BertNerSlotExtractor(str(model))
                metrics = evaluate(rows, slot, extractor)
                result["metrics"] = metrics
                if args.min_f1 is None or metrics["f1"] < args.min_f1:
                    print(f"Точные интервалы: {metrics['exact']}/{len(rows)}, "
                          f"P={metrics['precision']:.4f}, R={metrics['recall']:.4f}, F1={metrics['f1']:.4f}")
                if args.norm_errors:
                    result["normalization_errors"] = normalization_errors(extractor, slot.entity)
                    for row in result["normalization_errors"]:
                        print(f"{row['text']!r} → {row['actual']!r}, ожидали {row['expected']!r}")
            except (OSError, RuntimeError, ValueError) as exc:
                result["error"] = str(exc)
                print(f"{task}: {exc}", file=sys.stderr)
            results[task] = result
        if args.output:
            with args.output.open("x", encoding="utf-8") as file:
                json.dump({"domain": inputs.profile.id, "results": results}, file, ensure_ascii=False, indent=2)
        return 0 if all("metrics" in result for result in results.values()) else 2
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Ошибка оценки NER: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
