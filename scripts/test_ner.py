# scripts/test_ner.py
"""
Тестирование per-entity BERT для извлечения слотов.

Для каждой сущности проверяет:
  - Нашла ли модель слот в тексте (recall)
  - Правильное ли значение (precision)
  - F1 по каждой сущности

Тестовые примеры содержат текст тикета и ожидаемые слоты.
Сравнивается с GLiNER как baseline.

Использование:
  python scripts/test_ner.py
  python scripts/test_ner.py --mode bert   # только BERT
  python scripts/test_ner.py --mode gliner # только GLiNER
  python scripts/test_ner.py --output results.json
"""
import os
import sys
import json
import time
import argparse

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)


# ── Тестовые примеры ──────────────────────────────────────────────────────────
# Формат: {text, class, slots: [{entity, value}]}
TEST_CASES = [
    {
        "text":  "не могу провести реализацию товаров",
        "class": "Документ не проводится",
        "slots": [
            {"entity": "ACTION",   "value": "провести"},
            {"entity": "DOCUMENT", "value": "реализация"},
        ],
    },
    {
        "text":  "при проведении накладной выдает ошибку",
        "class": "Документ не проводится",
        "slots": [
            {"entity": "ACTION",   "value": "провести"},
            {"entity": "DOCUMENT", "value": "накладная"},
        ],
    },
    {
        "text":  "за вчерашний день не выгрузились кассы",
        "class": "Кассы не выгружаются / проблемы с фронтолом",
        "slots": [
            {"entity": "ACTION", "value": "выгрузить"},
            {"entity": "DEVICE", "value": "касса"},
        ],
    },
    {
        "text":  "не выгрузились 4,5,6 кассы через фронтол",
        "class": "Кассы не выгружаются / проблемы с фронтолом",
        "slots": [
            {"entity": "DEVICE", "value": "касса"},
        ],
    },
    {
        "text":  "не могут сформировать отчет по продажам",
        "class": "Не формируется или некорректный отчёт",
        "slots": [
            {"entity": "ACTION",        "value": "сформировать"},
            {"entity": "REPORT_OBJECT", "value": "отчет"},
        ],
    },
    {
        "text":  "оборотная ведомость не отображается",
        "class": "Не формируется или некорректный отчёт",
        "slots": [
            {"entity": "REPORT_OBJECT", "value": "оборотно-сальдовая ведомость"},
        ],
    },
    {
        "text":  "не могут зарезервировать продукцию для отгрузки",
        "class": "Проблемы с резервами или остатками",
        "slots": [
            {"entity": "ACTION", "value": "зарезервировать"},
        ],
    },
    {
        "text":  "не могу поставить товар в резерв",
        "class": "Проблемы с резервами или остатками",
        "slots": [
            {"entity": "ACTION", "value": "поставить резерв"},
        ],
    },
    {
        "text":  "подписание УПД в ЭДО не работает",
        "class": "Проблемы с электронным документооборотом (ЭДО)",
        "slots": [
            {"entity": "ACTION",   "value": "подписать"},
            {"entity": "DOCUMENT", "value": "упд"},
        ],
    },
    {
        "text":  "вылазит сообщение с ошибкой при работе",
        "class": "Ошибка в системе (общее)",
        "slots": [
            {"entity": "ERROR_TYPE", "value": "ошибка"},
        ],
    },
    {
        "text":  "переоценка прошла но цены на кассе не обновились",
        "class": "Переоценка не дошла до кассы / цены не обновились",
        "slots": [
            {"entity": "PRICE_OBJECT", "value": "переоценка"},
            {"entity": "DEVICE",       "value": "касса"},
        ],
    },
    {
        "text":  "не работают терминалы ТСД",
        "class": "Проблемы с терминалом сбора данных (ТСД)",
        "slots": [
            {"entity": "DEVICE", "value": "тсд"},
        ],
    },
    {
        "text":  "не могут поменять статус на отгрузить",
        "class": "Не меняется статус документа",
        "slots": [
            {"entity": "ACTION",     "value": "поменять"},
            {"entity": "STATUS_TO",  "value": "отгрузить"},
        ],
    },
    {
        "text":  "задваивается возврат в документах",
        "class": "Задвоение данных в документе или отчёте",
        "slots": [
            {"entity": "DUPLICATE_OBJECT", "value": "задваивается"},
        ],
    },
    {
        "text":  "не сканируется штрихкод на терминале",
        "class": "Штрихкоды не сканируются или не формируются",
        "slots": [
            {"entity": "BARCODE_OBJECT", "value": "штрихкод"},
            {"entity": "DEVICE",         "value": "терминал"},
        ],
    },
]


def normalize(value: str) -> str:
    """Нормализует значение для сравнения."""
    return value.lower().strip().rstrip('.,!?;:')


def slot_match(predicted: str, expected: str, threshold: float = 0.7) -> bool:
    """Проверяет совпадение слотов — точное или частичное."""
    p = normalize(predicted)
    e = normalize(expected)
    if p == e:
        return True
    if p in e or e in p:
        return True
    try:
        from rapidfuzz import fuzz
        return fuzz.ratio(p, e) >= threshold * 100
    except ImportError:
        return False


def test_extractor(extractor_name: str, use_case, test_cases: list) -> dict:
    """Тестирует экстрактор слотов на тестовых примерах."""
    print(f"\n{'='*60}")
    print(f"ЭКСТРАКТОР: {extractor_name}")
    print(f"{'='*60}")

    # Статистика по сущностям
    from collections import defaultdict
    entity_tp = defaultdict(int)  # найден и верный
    entity_fp = defaultdict(int)  # найден но неверный
    entity_fn = defaultdict(int)  # не найден

    total_time   = 0.0
    results      = []

    for i, case in enumerate(test_cases, 1):
        text          = case["text"]
        expected_cls  = case["class"]
        expected_slots = case["slots"]

        t0 = time.time()
        try:
            result  = use_case.execute(text)
            elapsed = time.time() - t0
            total_time += elapsed

            predicted_cls    = result.category.name
            all_slots        = result.universal_slots + result.specific_slots

            # Сравниваем слоты
            found_entities = {}
            for sv in all_slots:
                ent = sv.description.entity.name
                if ent not in found_entities:
                    found_entities[ent] = []
                found_entities[ent].append(sv.text_value)

            slot_results = []
            for exp in expected_slots:
                ent  = exp["entity"]
                val  = exp["value"]
                pred_values = found_entities.get(ent, [])

                if any(slot_match(pv, val) for pv in pred_values):
                    entity_tp[ent] += 1
                    slot_results.append((ent, val, "✓"))
                else:
                    entity_fn[ent] += 1
                    slot_results.append((ent, val, "✗"))

            # FP — предсказанные но не ожидаемые сущности
            expected_entities = {s["entity"] for s in expected_slots}
            for ent in found_entities:
                if ent not in expected_entities:
                    entity_fp[ent] += 1

            # Вывод
            cls_match = "✓" if predicted_cls == expected_cls else "✗"
            print(f"\n[{i:2}/{len(test_cases)}] {text[:55]}")
            print(f"  Класс: {cls_match} {predicted_cls[:45]}")
            for ent, val, status in slot_results:
                pred_val = found_entities.get(ent, ["—"])[0] if found_entities.get(ent) else "—"
                print(f"  Слот:  {status} {ent:<20} ожид={val!r:<20} найдено={pred_val!r}")

            results.append({
                "text":           text,
                "expected_class": expected_cls,
                "predicted_class": predicted_cls,
                "slot_results":   slot_results,
                "elapsed":        round(elapsed, 3),
            })

        except Exception as e:
            elapsed = time.time() - t0
            print(f"\n[{i:2}/{len(test_cases)}] ОШИБКА: {e}")
            for exp in expected_slots:
                entity_fn[exp["entity"]] += 1

    # Метрики по сущностям
    print(f"\n{'─'*60}")
    print(f"Метрики по сущностям:")
    print(f"{'Сущность':<25} {'P':>6} {'R':>6} {'F1':>6} {'TP':>4} {'FP':>4} {'FN':>4}")
    print(f"{'─'*25} {'─'*6} {'─'*6} {'─'*6} {'─'*4} {'─'*4} {'─'*4}")

    all_entities = sorted(set(
        list(entity_tp.keys()) +
        list(entity_fn.keys()) +
        list(entity_fp.keys())
    ))

    f1_scores = []
    per_entity = {}
    for ent in all_entities:
        tp = entity_tp[ent]
        fp = entity_fp[ent]
        fn = entity_fn[ent]
        p  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2*p*r / (p+r) if (p+r) > 0 else 0.0
        f1_scores.append(f1)
        per_entity[ent] = {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}
        print(f"  {ent:<23} {p:>6.1%} {r:>6.1%} {f1:>6.1%} {tp:>4} {fp:>4} {fn:>4}")

    macro_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0
    avg_time = total_time / len(test_cases) if test_cases else 0

    print(f"\n  Macro F1:   {macro_f1:.1%}")
    print(f"  Ср. время:  {avg_time:.3f}s")

    return {
        "name":       extractor_name,
        "macro_f1":   round(macro_f1, 4),
        "avg_time":   round(avg_time, 3),
        "per_entity": per_entity,
        "results":    results,
    }


def print_comparison(all_stats: list):
    """Сравнительная таблица двух экстракторов."""
    if len(all_stats) < 2:
        return

    print(f"\n{'='*65}")
    print("СРАВНЕНИЕ ЭКСТРАКТОРОВ СЛОТОВ")
    print(f"{'='*65}")
    print(f"{'Режим':<20} {'Macro F1':>10} {'Время':>8}")
    print(f"{'─'*20} {'─'*10} {'─'*8}")
    for s in all_stats:
        print(f"  {s['name']:<18} {s['macro_f1']:>10.1%} {s['avg_time']:>7.3f}s")

    print(f"\n{'─'*65}")
    print("F1 по сущностям:")
    print(f"{'Сущность':<25}", end="")
    for s in all_stats:
        print(f"  {s['name'][:10]:>10}", end="")
    print()
    print(f"{'─'*25}", end="")
    for _ in all_stats:
        print(f"  {'─'*10}", end="")
    print()

    all_entities = sorted(all_stats[0]["per_entity"].keys())
    for ent in all_entities:
        f1_values = [s["per_entity"].get(ent, {}).get("f1", 0) for s in all_stats]
        if all(f == 0.0 for f in f1_values):
            continue
        print(f"  {ent:<23}", end="")
        for f1 in f1_values:
            cell = f"{f1:.1%}" if f1 > 0 else "—"
            print(f"  {cell:>10}", end="")
        print()


def main():
    parser = argparse.ArgumentParser(
        description="Тестирование per-entity BERT для извлечения слотов"
    )
    parser.add_argument(
        "--mode", choices=["bert", "gliner", "both"], default="both",
        help="Экстрактор для тестирования (по умолчанию оба)"
    )
    parser.add_argument(
        "--output", default=None,
        help="Сохранить результаты в JSON"
    )
    args = parser.parse_args()

    from fastapi import HTTPException
    from infrastructure.ml.transformers_adapters import GLiNERSlotExtractor
    from infrastructure.extractors import SmartEntityExtractor
    from infrastructure.system_factory import schema_slots
    from scripts.ner_evaluation_inputs import NerEvaluationInputs

    try:
        inputs = NerEvaluationInputs(PROJECT_ROOT)
        if inputs.profile.id != "project":
            raise ValueError("Встроенные примеры относятся к ЭкоАссистенту (project)")
        uc_bert = inputs.analysis.case("2")
        if args.mode in ("bert", "both") and not inputs.analysis.settings.NER_MODEL_DIRS:
            raise ValueError("У активной области нет совместимых BERT NER-моделей")
    except (OSError, ValueError, HTTPException) as exc:
        parser.exit(2, f"Ошибка выбора весов: {exc.detail if isinstance(exc, HTTPException) else exc}\n")
    schema_repo = inputs.analysis.schema
    classifier = uc_bert.classifier
    provenance = {"domain": inputs.profile.id, "dataset": "scripts/test_ner.py::TEST_CASES",
                  "records": len(TEST_CASES), "selected_paths": inputs.status["model_paths"],
                  "ner_models": {task: inputs.model(task)[2] for task in inputs.analysis.settings.NER_MODEL_DIRS}}
    print(json.dumps(provenance, ensure_ascii=False))

    all_stats = []

    if args.mode in ("gliner", "both"):
        print("Загрузка GLiNER...")
        from application.use_cases import AnalyzeTicketSpecificSimpleUseCase
        gliner = GLiNERSlotExtractor(threshold=0.45)
        uc_gliner = AnalyzeTicketSpecificSimpleUseCase(
            classifier=classifier,
            extractor=SmartEntityExtractor(slot_extractor=gliner),
            all_slots=schema_slots(schema_repo),
            schema=schema_repo,
        )
        stat = test_extractor("GLiNER", uc_gliner, TEST_CASES)
        all_stats.append(stat)

    if args.mode in ("bert", "both"):
        stat = test_extractor("Per-Entity BERT", uc_bert, TEST_CASES)
        all_stats.append(stat)

    if len(all_stats) > 1:
        print_comparison(all_stats)

    if args.output:
        with open(args.output, "x", encoding="utf-8") as f:
            json.dump({"inputs": provenance, "results": all_stats}, f, ensure_ascii=False, indent=2)
        print(f"\nРезультаты сохранены: {args.output}")


if __name__ == "__main__":
    main()
