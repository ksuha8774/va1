"""Сравнивает предсказания фреймов с внешней размеченной выборкой."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from infrastructure.schema_source import read_schema_details
from scripts.evaluate_joint_cross_encoder import load_pair_scorer, read_json
from scripts.prepare_joint_cross_encoder import frame_candidate


def phrase_key(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")))


def load_checks(path, training_path, frames):
    training = {phrase_key(row["text"]) for row in read_json(training_path)}
    checked = set()
    labels = {}
    rows = read_json(path)
    for row in rows:
        key = phrase_key(row["text"])
        category = row["class"]
        if not key or category not in frames or key in training:
            raise ValueError(f"Недопустимый проверочный пример: {row}")
        if key in labels and labels[key] != category:
            raise ValueError(f"У проверочной фразы несколько классов: {row['text']}")
        labels[key] = category
        if key not in checked:
            checked.add(key)
            yield row


def bert_predict(model_path, texts, labels):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True).eval()
    if set(model.config.id2label.values()) != labels:
        raise ValueError("Набор меток модели не совпадает со схемой")
    with torch.inference_mode():
        for start in range(0, len(texts), 32):
            inputs = tokenizer(texts[start:start + 32], padding=True, truncation=True, max_length=256,
                               return_tensors="pt")
            yield from [model.config.id2label[index] for index in model(**inputs).logits.argmax(-1).tolist()]


def cross_encoder_predict(model_path, texts, frames, joint):
    score = load_pair_scorer(model_path, batch_size=32)
    candidates = [frame_candidate(frame) if joint else frame.category.description.strip()
                  for frame in frames.values()]
    names = list(frames)
    for text in texts:
        scores = score([{"query": text, "candidate": candidate} for candidate in candidates])
        yield names[max(range(len(scores)), key=scores.__getitem__)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schema", type=Path, default=ROOT / "domains/ecoassistant/schema.py")
    parser.add_argument("--training", type=Path, required=True, help="dataset_classifier.json")
    parser.add_argument("--checks", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--kind", choices=("bert", "cross-encoder", "joint"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    torch.set_num_threads(2)

    frames, _, _ = read_schema_details(args.schema)
    by_frame = {frame.category.name: frame for frame in frames}
    checks = list(load_checks(args.checks, args.training, by_frame))
    if {row["class"] for row in checks} != set(by_frame):
        raise ValueError("В проверке нужны фразы каждого фрейма")
    texts = [row["text"] for row in checks]
    predicted = (bert_predict(args.model, texts, set(by_frame)) if args.kind == "bert"
                 else cross_encoder_predict(args.model, texts, by_frame, args.kind == "joint"))
    correct, totals, confusions = Counter(), Counter(), Counter()
    predictions = []
    for row, label in zip(checks, predicted, strict=True):
        expected = row["class"]
        totals[expected] += 1
        correct[expected] += label == expected
        if label != expected:
            confusions[expected, label] += 1
        predictions.append({"text": row["text"], "expected_frame": expected, "predicted_frame": label})
    summary = {"correct": sum(correct.values()), "total": len(checks),
               "accuracy": sum(correct.values()) / len(checks),
               "by_frame": {label: {"correct": correct[label], "total": totals[label]} for label in by_frame},
               "confusions": [{"expected": a, "predicted": b, "count": count}
                              for (a, b), count in confusions.most_common()]}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump({"kind": args.kind, "model": str(args.model), **summary, "predictions": predictions},
                  output, ensure_ascii=False, indent=2)
    print(f"Фреймы: {summary['correct']}/{summary['total']} ({summary['accuracy']:.1%})")


if __name__ == "__main__":
    main()
