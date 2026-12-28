"""Compare the original and library GLiNER intent adapters on the saved validation split."""
from collections import Counter
from unittest.mock import patch

from infrastructure.ml.transformers_adapters import GLiNERClassifier
from .evaluate_gliner import ABSTAIN, classification_scores, observe
from .gliner_validation import checkpoints, load_model, study_args, validation_cases, write_report


def original_predictions(model, cases, labels):
    with patch("gliner.GLiNER.from_pretrained", return_value=model):
        classifier = GLiNERClassifier(class_names=list(labels))
    rows = []
    for case in cases:
        (description, score), raw, errors, _ = observe(model, lambda: classifier.classify(case["text"]))
        if errors:
            raise RuntimeError(f"The original GLiNERClassifier failed for {case['text']}: {errors}")
        candidate = max(raw, key=lambda span: span["score"]) if raw else None
        rows.append(case | {"intent": {"prediction": labels.get(description, ABSTAIN),
                                       "description": description, "score": score, "raw": raw, "errors": errors,
                                       "winning_span": candidate,
                                       "gold_label_visible": any(labels.get(span["label"]) == case["frame"]
                                                                 for span in raw)}})
    return rows, classifier.threshold


def native_predictions(model, cases, labels):
    from gliner.multitask.classification import GLiNERClassifier as LibraryClassifier

    classifier = LibraryClassifier(model=model, device=str(model.device))
    descriptions = list(labels)
    texts = [case["text"] for case in cases]
    prompts = classifier.prepare_texts(texts, descriptions)
    raw_batches = []
    run = model.run

    def record(*args, **kwargs):
        output = run(*args, **kwargs)
        raw_batches.extend(output)
        return output

    with patch.object(model, "run", side_effect=record):
        predictions = classifier(texts, classes=descriptions)

    rows = []
    for case, prompt, raw, result in zip(cases, prompts, raw_batches, predictions, strict=True):
        answer, = result
        description = answer["label"]
        winner = max(raw, key=lambda span: span["score"]) if raw else None
        if winner and winner["text"] != description:
            raise ValueError("The library's selected answer differs from the highest-scoring returned span")
        query_start = len(prompt) - len(case["text"])
        if winner is None:
            location = "no_span"
        elif description in labels:
            location = "exact_description"
        elif winner["start"] >= query_start:
            location = "query"
        elif winner["end"] <= query_start:
            location = "prefix_fragment"
        else:
            location = "crosses_query_boundary"
        containing = None
        if winner is not None and location == "prefix_fragment":
            cursor = len(classifier.prompt.split("{}", 1)[0])
            for label, frame in labels.items():
                end = cursor + len(label)
                if prompt[cursor:end] != label:
                    raise ValueError("Cannot locate the unmodified class descriptions within the native prompt")
                if cursor <= winner["start"] and winner["end"] <= end:
                    containing = frame
                cursor = end + len(", ")
        rows.append(case | {"intent": {"prediction": labels.get(description, ABSTAIN),
                                       "description": description, "score": answer["score"], "raw": raw, "errors": [],
                                       "winning_span": winner, "answer_location": location,
                                       "containing_description": containing,
                                       "gold_label_visible": any(labels.get(span["text"]) == case["frame"]
                                                                 for span in raw)}})
    return rows, classifier.prompt


def summarize(rows, labels):
    metrics = classification_scores(rows, list(labels.values()), "prediction")
    diagnostics = {}
    for frame in labels.values():
        subset = [row for row in rows if row["frame"] == frame]
        mistakes = [row for row in subset if row["intent"]["prediction"] != frame]
        diagnostics[frame] = {"wrong_predictions": dict(Counter(row["intent"]["prediction"] for row in mistakes)),
                              "wrong_with_gold_label_visible": sum(row["intent"]["gold_label_visible"] for row in mistakes),
                              "answer_locations": dict(Counter(row["intent"]["answer_location"] for row in subset
                                                               if "answer_location" in row["intent"]))}
    return {"metrics": metrics, "diagnostics_by_frame": diagnostics, "rows": rows}


def main():
    args = study_args(__doc__)
    frames, cases = validation_cases(args.fine_tuning)
    labels = {frame.category.description: name for name, frame in frames.items()}
    study = {"queries": len(cases), "labels": labels, "device": args.device, "methods": {}}
    for name, path in checkpoints(args, "intents").items():
        model = load_model(path, args.device)
        rows, threshold = original_predictions(model, cases, labels)
        study["methods"][f"ochirov_{name}"] = {"path": str(path), "threshold": threshold, **summarize(rows, labels)}
        if name == "zero_shot":
            rows, prompt = native_predictions(model, cases, labels)
            study["methods"]["native_zero_shot"] = {"path": str(path), "threshold": 0.5,
                                                    "prompt": prompt, "extraction_label": "match",
                                                    **summarize(rows, labels)}
        del model
    for name, result in study["methods"].items():
        metrics = result["metrics"]
        print(name, round(metrics["accuracy"], 6), round(metrics["macro_f1"], 6), flush=True)
    write_report(args.output, study)


if __name__ == "__main__":
    main()
