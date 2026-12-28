"""Evaluate a local trained Small Talk model and tune its rejection rule."""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from infrastructure.ml.cross_encoder_classifier import CrossEncoderClassifier
from small_talk.handler import SmallTalkHandler
from small_talk import LABELS

OTHER = "DOMAIN"


class CachedScorer:
    def __init__(self, model):
        self.score_all = lru_cache(maxsize=None)(model.score_all)


def evaluate(rows, predict):
    codes = (*LABELS, OTHER)
    matrix = {expected: dict.fromkeys(codes, 0) for expected in codes}
    by_kind = {}
    for row in rows:
        expected = row["category"] or OTHER
        predicted = predict(row["query"]) or OTHER
        matrix[expected][predicted] += 1
        bucket = by_kind.setdefault(row["kind"], Counter())
        bucket.update(total=1, intercepted=int(expected == OTHER and predicted != OTHER),
                      correct=int(expected == predicted))
    tp = sum(matrix[name][name2] for name in LABELS for name2 in LABELS)
    fn = sum(matrix[name][OTHER] for name in LABELS)
    fp = sum(matrix[OTHER][name] for name in LABELS)
    tn = matrix[OTHER][OTHER]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    category_metrics = {}
    for name in LABELS:
        correct = matrix[name][name]
        support = sum(matrix[name].values())
        predicted = sum(matrix[expected][name] for expected in LABELS)
        category_metrics[name] = {
            "support": support, "correct": correct, "routed_to_domain": matrix[name][OTHER],
            "f1": 2 * correct / (support + predicted) if support + predicted else 0.0,
        }
    return {
        "phrases": len(rows), "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "false_intercept_rate": fp / (fp + tn) if fp + tn else 0.0,
        "small_talk_rejection_rate": fn / (tp + fn) if tp + fn else 0.0,
        "category_accuracy_on_small_talk": sum(matrix[name][name] for name in LABELS) / max(1, tp + fn),
        "category_macro_f1_on_small_talk": sum(row["f1"] for row in category_metrics.values()) / len(LABELS),
        "category_metrics": category_metrics,
        "counts": {"true_positive": tp, "false_positive": fp, "true_negative": tn, "false_negative": fn},
        "routing_matrix": {"small_talk": {"small_talk": tp, "domain": fn},
                           "domain": {"small_talk": fp, "domain": tn}},
        "matrix": matrix,
        "by_kind": {kind: dict(counter) for kind, counter in sorted(by_kind.items())},
    }


def predictions(scorer, threshold, margin):
    handler = SmallTalkHandler(scorer, threshold, margin)

    def check(text):
        result = handler.analyze(text)
        if result["decision"] in {"model_missing", "model_unavailable"}:
            raise ValueError(result["message"])
        return result["category"]

    def route(text):
        result = handler.route(text)
        if result["reason"] in {"model_missing", "model_unavailable"}:
            raise ValueError(result["small_talk"]["message"])
        return result["small_talk"]["category"] if result["route"] == "small_talk" else None

    return check, route


def assess_domain(rows, route, mode):
    from infrastructure.active_domain import active_profile
    from infrastructure.schema_analysis import SchemaAnalysis

    analysis = SchemaAnalysis(active_profile(ROOT))
    cases = []
    for row in rows:
        if "domain_intent" not in row:
            continue
        query = row["query"]
        predicted = None
        if route(query) is None:
            predicted = analysis.analyze(query, mode)["category"]
        cases.append({"query": query, "kind": row["kind"], "expected": row["domain_intent"],
                      "predicted": predicted, "correct": predicted == row["domain_intent"]})
    return {"mode": mode, "total": len(cases), "correct": sum(row["correct"] for row in cases),
            "mixed_total": sum(row["kind"] == "mixed" for row in cases),
            "mixed_correct": sum(row["kind"] == "mixed" and row["correct"] for row in cases),
            "cases": cases}


def tune(validation, scorer, limit):
    candidates = []
    thresholds = sorted({number / 100 for number in range(50, 101, 5)}
                        | {number / 1000 for number in range(960, 991, 2)})
    for threshold in thresholds:
        for margin in (0, .02, .04, .05, .08, .10, .12, .15, .20, .25, .30):
            _, route = predictions(scorer, threshold, margin)
            metrics = evaluate(validation, route)
            candidates.append((threshold, margin, metrics))
    eligible = [row for row in candidates if row[2]["false_intercept_rate"] <= limit]
    if eligible:
        return max(eligible, key=lambda row: (row[2]["f1"], -row[2]["false_intercept_rate"],
                   row[2]["category_accuracy_on_small_talk"], row[0], row[1]))
    return max(candidates, key=lambda row: (-row[2]["false_intercept_rate"], row[2]["f1"], row[0], row[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--dataset", type=Path, help="Каталог подготовки с queries.json")
    data.add_argument("--control", type=Path, help="Независимый JSON со строками query/category/kind")
    data.add_argument("--calibration", type=Path, help="queries.json, используются только строки validation")
    parser.add_argument("--domain-mode", choices=("2", "ce"), help="Проверить эталонные domain_intent")
    parser.add_argument("--direct-threshold", type=float, help="Отдельный порог прямой проверки")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-false-intercept", type=float, default=.05)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--margin", type=float)
    args = parser.parse_args()
    if not 0 <= args.max_false_intercept <= 1 or (args.threshold is None) != (args.margin is None):
        parser.error("Укажите допустимый лимит и либо оба фиксированных порога, либо ни одного")
    if args.control and args.threshold is None:
        parser.error("Для независимого контроля укажите пороги, выбранные по валидации")
    if args.domain_mode and not args.control:
        parser.error("--domain-mode используется с независимым контролем")
    if args.direct_threshold is not None and (not args.control or not 0 <= args.direct_threshold <= 1):
        parser.error("--direct-threshold используется с независимым контролем и лежит в диапазоне от 0 до 1")
    if not (args.model / "config.json").is_file():
        parser.error("--model должен указывать на каталог локальной обученной модели")
    try:
        manifest_path = args.model.parent / "source/manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("scope") != "small_talk":
            raise ValueError("Нужна версия общей модели Small Talk")
        model = CrossEncoderClassifier(str(args.model.resolve()), manifest["category_descriptions"])
        if model.activation != "Sigmoid":
            raise ValueError("Нужны оценки модели с активацией sigmoid")
        scorer = CachedScorer(model)
        if args.calibration:
            rows = json.loads(args.calibration.read_text(encoding="utf-8"))
            validation = [row for row in rows if row["split"] == "validation"]
            if {row["category"] is None for row in validation} != {False, True}:
                raise ValueError("Для калибровки нужны положительные и отрицательные запросы validation")
            if args.threshold is None:
                threshold, margin, metrics = tune(validation, scorer, args.max_false_intercept)
            else:
                threshold, margin = args.threshold, args.margin
                metrics = evaluate(validation, predictions(scorer, threshold, margin)[1])
            write_report({"threshold": threshold, "margin": margin, "validation_routing": metrics}, args.output)
            return
        if args.control:
            rows = json.loads(args.control.read_text(encoding="utf-8"))
            if any(row["category"] not in (None, *LABELS) for row in rows):
                raise ValueError("Независимый контроль содержит неизвестную категорию")
            check, route = predictions(scorer, args.threshold, args.margin)
            if args.direct_threshold is not None:
                check = predictions(scorer, args.direct_threshold, args.margin)[0]
            report = {"threshold": args.threshold, "margin": args.margin,
                      "direct_threshold": args.direct_threshold if args.direct_threshold is not None else args.threshold,
                      "top1_on_pure_small_talk": evaluate(
                          [row for row in rows if row["category"] is not None],
                          lambda query: min(scorer.score_all(query).items(), key=lambda item: (-item[1], item[0]))[0]),
                      "test_classification": evaluate(rows, check), "test_routing": evaluate(rows, route)}
            if args.domain_mode:
                report["domain_processing"] = assess_domain(rows, route, args.domain_mode)
            write_report(report, args.output)
            return
        corpus_manifest = json.loads((args.dataset / "manifest.json").read_text(encoding="utf-8"))
        if any(manifest.get(key) != corpus_manifest.get(key) for key in
               ("input_sha256", "negative_sha256", "pipeline_sha256")):
            raise ValueError("Для оценки выберите набор, на котором обучена эта версия")
        queries = json.loads((args.dataset / "queries.json").read_text(encoding="utf-8"))
        validation = [row for row in queries if row["split"] == "validation"]
        test = [row for row in queries if row["split"] == "test"]
        if any({row["category"] is None for row in rows} != {False, True} for rows in (validation, test)):
            raise ValueError("В validation и test нужны положительные и предметные запросы")
        if args.threshold is None:
            threshold, margin, validation_metrics = tune(validation, scorer, args.max_false_intercept)
        else:
            threshold, margin = args.threshold, args.margin
            validation_metrics = evaluate(validation, predictions(scorer, threshold, margin)[1])
        check, route = predictions(scorer, threshold, margin)
        report = {"threshold": threshold, "margin": margin,
                  "target_false_intercept": args.max_false_intercept,
                  "validation_target_met": validation_metrics["false_intercept_rate"] <= args.max_false_intercept,
                  "validation_routing": validation_metrics, "test_classification": evaluate(test, check),
                  "test_routing": evaluate(test, route)}
        write_report(report, args.output)
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Ошибка: {exc}\n")


def write_report(report, output):
    content = json.dumps(report, ensure_ascii=False, indent=2)
    if output:
        with output.open("x", encoding="utf-8") as target:
            target.write(content)
    else:
        print(content)


if __name__ == "__main__":
    main()
