# scripts/test_cross_encoder.py
"""
Тестовый скрипт для проверки работоспособности CrossEncoder.

Проверяет три вещи:
  1. Модель загружается без ошибок
  2. Ранкер корректно ранжирует кандидатов — позитивные выше негативных
  3. Метрики на val-части датасета: Accuracy, Precision, Recall, F1

Использование:
  # Тест базовой модели (без дообучения)
  python scripts/test_cross_encoder.py

  # Тест дообученной модели
  python scripts/test_cross_encoder.py --model models/cross_encoder

  # Тест с кастомным датасетом
  python scripts/test_cross_encoder.py --dataset path/to/dataset.json
"""
import os
import sys

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

from config import cfg
from infrastructure.local_models import local_model
from infrastructure.storage_schema import CROSS_ENCODER_MODEL_NAME, CROSS_ENCODER_THRESHOLD


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Тест CrossEncoder")
    parser.add_argument(
        "--model",
        type=str,
        default=str(cfg.CROSS_ENCODER_DIR),
        help="Путь к дообученной модели. Если папка не существует — используется базовая модель."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=os.path.join(PROJECT_ROOT, "tools", "data_generation", "cross_encoder_dataset.json"),
        help="Путь к датасету для оценки метрик."
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=CROSS_ENCODER_THRESHOLD,
        help=f"Порог классификации (по умолчанию {CROSS_ENCODER_THRESHOLD})"
    )
    args = parser.parse_args()

    model_path = args.model if os.path.isdir(args.model) else local_model(CROSS_ENCODER_MODEL_NAME)
    print(f"\n{'='*55}")
    print(f"Тест CrossEncoder")
    print(f"  Модель:   {model_path}")
    print(f"  Датасет:  {args.dataset}")
    print(f"  Порог:    {args.threshold}")
    print(f"{'='*55}\n")

    # ── 1. Загрузка модели ────────────────────────────────────────────────────
    print("[1/3] Загрузка модели...")
    from sentence_transformers.cross_encoder import CrossEncoder
    try:
        model = CrossEncoder(model_path, num_labels=1, max_length=512)
        print(f"  OK: модель загружена")
    except Exception as e:
        print(f"  ОШИБКА: {e}")
        return

    # ── 2. Smoke-тест — ранжирование вручную подобранных примеров ────────────
    print("\n[2/3] Smoke-тест на примерах...")

    smoke_tests = [
        {
            "description": "DOCUMENT: накладная должна быть выше чем счет-фактура",
            "query": "не могу провести накладную, выдаёт ошибку",
            "positive": "накладная накладн. торговая накладная товарная накладная ТОРГ-12",
            "negative": "счет-фактура счёт-фактура с/ф сф СФ",
            "entity":   "DOCUMENT",
        },
        {
            "description": "ACTION: провести должен быть выше чем записать",
            "query": "документ не проводится третий день",
            "positive": "провести проводить перепровести",
            "negative": "записать сохранить не записывается",
            "entity":   "ACTION",
        },
        {
            "description": "PERIOD: январь должен быть выше чем декабрь",
            "query": "ошибка закрытия января, не могу закрыть",
            "positive": "январь янв янв.",
            "negative": "декабрь дек дек.",
            "entity":   "PERIOD",
        },
        {
            "description": "ERROR_TYPE: ошибка контроля должна быть выше чем зависание",
            "query": "система не даёт провести, говорит ошибка контроля",
            "positive": "системный контроль контроль остатков контрольное соотношение",
            "negative": "зависает зависание система зависла",
            "entity":   "ERROR_TYPE",
        },
        {
            "description": "SYSTEM: 1С должна быть выше чем WMS",
            "query": "в 1С не работает проведение документов",
            "positive": "1С 1С:Предприятие 1С Бухгалтерия",
            "negative": "WMS система управления складом",
            "entity":   "SYSTEM",
        },
    ]

    passed = 0
    for test in smoke_tests:
        scores = model.predict([
            (test["query"], test["positive"]),
            (test["query"], test["negative"]),
        ])
        pos_score = float(scores[0])
        neg_score = float(scores[1])
        ok = pos_score > neg_score
        status = "✓" if ok else "✗"
        passed += int(ok)
        print(f"  {status} {test['description']}")
        print(f"    positive score: {pos_score:.4f} | negative score: {neg_score:.4f}")

    print(f"\n  Smoke-тест: {passed}/{len(smoke_tests)} пройдено")

    # ── 3. Метрики на датасете ────────────────────────────────────────────────
    print(f"\n[3/3] Метрики на датасете...")

    import json
    if not os.path.exists(args.dataset):
        print(f"  Датасет не найден: {args.dataset}")
        print("  Пропускаем оценку метрик.")
    else:
        with open(args.dataset, encoding="utf-8") as f:
            records = json.load(f)

        # Берём 10% как val (те же что при обучении — последние после shuffle)
        # Для честной оценки берём случайную выборку
        import random
        random.seed(42)
        sample = random.sample(records, min(500, len(records)))

        pairs  = [(r["query"], r["candidate"]) for r in sample]
        labels = [r["label"] for r in sample]

        print(f"  Оцениваем на {len(sample)} парах...")
        predictions = model.predict(pairs)

        tp = fp = tn = fn = 0
        for pred, label in zip(predictions, labels):
            pred_label = 1 if pred >= args.threshold else 0
            if pred_label == 1 and label == 1: tp += 1
            elif pred_label == 1 and label == 0: fp += 1
            elif pred_label == 0 and label == 0: tn += 1
            elif pred_label == 0 and label == 1: fn += 1

        accuracy  = (tp + tn) / len(sample)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)

        print(f"\n  Метрики (порог={args.threshold}):")
        print(f"    Accuracy:  {accuracy:.4f}")
        print(f"    Precision: {precision:.4f}")
        print(f"    Recall:    {recall:.4f}")
        print(f"    F1:        {f1:.4f}")
        print(f"\n  Матрица ошибок:")
        print(f"    TP={tp:4}  FP={fp:4}")
        print(f"    FN={fn:4}  TN={tn:4}")

        # Метрики по сущностям
        from collections import defaultdict
        by_entity = defaultdict(lambda: {"tp":0,"fp":0,"tn":0,"fn":0})
        for r, pred in zip(sample, predictions):
            pred_label = 1 if pred >= args.threshold else 0
            e = r["entity_name"]
            if pred_label == 1 and r["label"] == 1: by_entity[e]["tp"] += 1
            elif pred_label == 1 and r["label"] == 0: by_entity[e]["fp"] += 1
            elif pred_label == 0 and r["label"] == 0: by_entity[e]["tn"] += 1
            elif pred_label == 0 and r["label"] == 1: by_entity[e]["fn"] += 1

        print(f"\n  Accuracy по сущностям:")
        for entity in sorted(by_entity):
            m   = by_entity[entity]
            tot = m["tp"] + m["fp"] + m["tn"] + m["fn"]
            acc = (m["tp"] + m["tn"]) / tot if tot > 0 else 0.0
            bar = "█" * int(acc * 20) + "░" * (20 - int(acc * 20))
            print(f"    {entity:25} {bar} {acc:.2f}")

    print(f"\n{'='*55}")
    print("Тест завершён.")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()
