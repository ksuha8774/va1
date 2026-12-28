# scripts/test_modes.py
"""
Тестирование трёх режимов анализа тикетов:
  Режим 1 — GLiNER (все слоты без схемы)
  Режим 2 — Per-Entity BERT (слоты по схеме фрейма)
  Режим 3 — LLM (класс и слоты за один запрос)

Использование:
  python scripts/test_modes.py
  python scripts/test_modes.py --mode 1        # только режим 1
  python scripts/test_modes.py --mode 2        # только режим 2
  python scripts/test_modes.py --mode 3        # только режим 3
  python scripts/test_modes.py --tickets my.json  # свои тикеты
"""
import os
import sys
import json
import time
import argparse

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)


# ── Тестовые тикеты ───────────────────────────────────────────────────────────
# По одному примеру из каждого реального класса
DEFAULT_TICKETS = [
    {
        "text":     "не могут сформировать отчет",
        "expected": "Не формируется или некорректный отчёт",
    },
    {
        "text":     "не распечатываются документы",
        "expected": "Не выводится на печать / не формируется печатная форма",
    },
    {
        "text":     "за вчерашний день не выгрузились 4,5,6,7,8,11 кассы",
        "expected": "Кассы не выгружаются / проблемы с фронтолом",
    },
    {
        "text":     "не могут зарезервировать продукцию для отгрузки",
        "expected": "Проблемы с резервами или остатками",
    },
    {
        "text":     "Не могу привязать эквайринг к возврату",
        "expected": "Проблемы с эквайрингом",
    },
    {
        "text":     "подписание УПД в ЭДО не работает",
        "expected": "Проблемы с электронным документооборотом (ЭДО)",
    },
    {
        "text":     "при проведении реализации выдает ошибку",
        "expected": "Документ не проводится",
    },
    {
        "text":     "переоценка прошла но на кассе старые цены",
        "expected": "Переоценка не дошла до кассы / цены не обновились",
    },
    {
        "text":     "не могут войти в программу нет лицензии",
        "expected": "Нет лицензии или доступа в систему",
    },
    {
        "text":     "не сканируется штрихкод на терминале",
        "expected": "Штрихкоды не сканируются или не формируются",
    },
]


def init_system(modes: list):
    """Инициализирует компоненты для выбранных режимов."""
    from infrastructure.system_factory import schema_slots
    from scripts.ner_evaluation_inputs import NerEvaluationInputs

    inputs = NerEvaluationInputs(PROJECT_ROOT)
    if 2 in modes and not inputs.analysis.settings.NER_MODEL_DIRS:
        raise ValueError(f"В активной области {inputs.profile.id} нет совместимых BERT NER-моделей")
    schema_repo = inputs.analysis.schema
    use_cases = {}
    provenance = {"domain": inputs.profile.id, "selected_paths": inputs.status["model_paths"],
                  "ner_models": {task: inputs.model(task)[2] for task in inputs.analysis.settings.NER_MODEL_DIRS}}

    # Режимы 1 и 2 требуют BERT-классификатор
    if 1 in modes or 2 in modes:
        from infrastructure.ml.transformers_adapters import GLiNERSlotExtractor
        from infrastructure.extractors import SmartEntityExtractor
        from application.use_cases import AnalyzeTicketSpecificSimpleUseCase

        bert = inputs.analysis.case("2")

        if 1 in modes:
            print("Загрузка GLiNER...")
            gliner = GLiNERSlotExtractor(threshold=0.45)
            use_cases[1] = AnalyzeTicketSpecificSimpleUseCase(
                classifier=bert.classifier,
                extractor=SmartEntityExtractor(slot_extractor=gliner),
                all_slots=schema_slots(schema_repo),
                schema=schema_repo,
            )
            print("[OK] Режим 1 (GLiNER) готов")

        if 2 in modes:
            use_cases[2] = bert
            print("[OK] Режим 2 (Per-Entity BERT) готов")

    if 3 in modes:
        from infrastructure.ml.llm_adapters import LLMAnalyzer
        from application.use_cases import AnalyzeTicketLLMUseCase
        print("Инициализация LLM...")
        analyzer = LLMAnalyzer.from_config()
        use_cases[3] = AnalyzeTicketLLMUseCase(
            analyzer=analyzer,
            schema=schema_repo,
        )
        print("[OK] Режим 3 (LLM) готов")

    return use_cases, provenance


def test_mode(mode_num: int, use_case, tickets: list) -> dict:
    """
    Тестирует один режим на списке тикетов.
    Возвращает статистику.
    """
    mode_names = {
        1: "GLiNER",
        2: "Per-Entity BERT",
        3: "LLM",
    }
    print(f"\n{'='*60}")
    print(f"РЕЖИМ {mode_num} — {mode_names[mode_num]}")
    print(f"{'='*60}")

    correct      = 0
    total_slots  = 0
    total_time   = 0.0
    results      = []

    for i, ticket in enumerate(tickets, 1):
        text     = ticket["text"]
        expected = ticket.get("expected", "")

        t_start = time.time()
        try:
            result = use_case.execute(text)
            elapsed = time.time() - t_start

            predicted  = result.category.name
            confidence = result.class_confidence
            all_slots  = result.universal_slots + result.specific_slots
            is_correct = predicted == expected

            if is_correct:
                correct += 1
            total_slots += len(all_slots)
            total_time  += elapsed

            # Вывод
            status = "✓" if is_correct else "✗"
            print(f"\n[{i}/{len(tickets)}] {status} {elapsed:.2f}s")
            print(f"  Текст:     {text[:60]}{'...' if len(text)>60 else ''}")
            if expected:
                print(f"  Ожидалось: {expected}")
            print(f"  Получено:  {predicted} ({confidence:.0%})")

            if all_slots:
                slots_str = " | ".join(
                    f"{sv.description.entity.name}={sv.text_value!r} ({sv.score:.0%})"
                    for sv in all_slots[:4]
                )
                print(f"  Слоты:     {slots_str}")
            else:
                print(f"  Слоты:     не извлечены")

            results.append({
                "text":      text,
                "expected":  expected,
                "predicted": predicted,
                "correct":   is_correct,
                "confidence": round(float(confidence), 4),
                "slots":     [
                    {
                        "entity": sv.description.entity.name,
                        "value":  sv.text_value,
                        "score":  round(float(sv.score), 3),
                    }
                    for sv in all_slots
                ],
                "elapsed":   round(elapsed, 3),
            })

        except Exception as e:
            elapsed = time.time() - t_start
            print(f"\n[{i}/{len(tickets)}] ОШИБКА ({elapsed:.2f}s): {e}")
            results.append({
                "text":      text,
                "expected":  expected,
                "predicted": "ОШИБКА",
                "correct":   False,
                "error":     str(e),
                "elapsed":   round(elapsed, 3),
            })

    # Итог режима
    accuracy    = correct / len(tickets) if tickets else 0
    avg_slots   = total_slots / len(tickets) if tickets else 0
    avg_time    = total_time / len(tickets) if tickets else 0

    print(f"\n{'─'*60}")
    print(f"Режим {mode_num} — итог:")
    print(f"  Точность:        {correct}/{len(tickets)} ({accuracy:.0%})")
    print(f"  Среднее слотов:  {avg_slots:.1f} на тикет")
    print(f"  Среднее время:   {avg_time:.2f}s на тикет")

    return {
        "mode":      mode_num,
        "name":      mode_names[mode_num],
        "accuracy":  round(accuracy, 4),
        "correct":   correct,
        "total":     len(tickets),
        "avg_slots": round(avg_slots, 2),
        "avg_time":  round(avg_time, 3),
        "results":   results,
    }


def print_summary(stats: list):
    """Выводит сравнительную таблицу всех режимов."""
    print(f"\n{'='*60}")
    print("СРАВНЕНИЕ РЕЖИМОВ")
    print(f"{'='*60}")
    print(f"{'Режим':<25} {'Точность':>10} {'Слотов':>10} {'Время':>10}")
    print(f"{'─'*25} {'─'*10} {'─'*10} {'─'*10}")
    for s in stats:
        print(
            f"{s['name']:<25} "
            f"{s['correct']}/{s['total']} ({s['accuracy']:.0%})".rjust(10) + " "
            f"{s['avg_slots']:.1f}".rjust(10) + " "
            f"{s['avg_time']:.2f}s".rjust(10)
        )


def main():
    parser = argparse.ArgumentParser(
        description="Тестирование режимов анализа тикетов"
    )
    parser.add_argument(
        "--mode", type=int, choices=[1, 2, 3], default=None,
        help="Номер режима для тестирования (по умолчанию все)"
    )
    parser.add_argument(
        "--tickets", default=None,
        help="JSON-файл с тикетами [{text, expected}, ...]. "
             "По умолчанию используются встроенные тестовые тикеты."
    )
    parser.add_argument(
        "--output", default=None,
        help="Сохранить результаты в JSON (например results.json)"
    )
    args = parser.parse_args()

    # Определяем режимы для тестирования
    modes = [args.mode] if args.mode else [1, 2, 3]

    # Загружаем тикеты
    if args.tickets:
        print(f"Загрузка тикетов из {args.tickets}...")
        with open(args.tickets, encoding="utf-8") as f:
            tickets = json.load(f)
        # Приводим к единому формату если нужно
        normalized = []
        for t in tickets:
            if isinstance(t, str):
                normalized.append({"text": t, "expected": ""})
            elif "request_text" in t:
                normalized.append({
                    "text":     t["request_text"],
                    "expected": t.get("Класс", ""),
                })
            else:
                normalized.append({
                    "text":     t.get("text", ""),
                    "expected": t.get("expected", t.get("Класс", "")),
                })
        tickets = [t for t in normalized if t["text"]]
    else:
        tickets = DEFAULT_TICKETS

    print(f"\nТикетов для тестирования: {len(tickets)}")
    print(f"Режимы: {modes}")

    # Инициализация
    print("\nИнициализация системы...")
    from fastapi import HTTPException
    try:
        use_cases, provenance = init_system(modes)
    except (OSError, ValueError, HTTPException) as exc:
        parser.exit(2, f"Ошибка выбора весов: {exc.detail if isinstance(exc, HTTPException) else exc}\n")
    provenance.update(dataset=args.tickets or "scripts/test_modes.py::DEFAULT_TICKETS", records=len(tickets))
    print(json.dumps(provenance, ensure_ascii=False))

    # Тестирование
    all_stats = []
    for mode_num in modes:
        if mode_num not in use_cases:
            print(f"\n[ПРОПУСК] Режим {mode_num} не инициализирован")
            continue
        stats = test_mode(mode_num, use_cases[mode_num], tickets)
        all_stats.append(stats)

    # Сравнение
    if len(all_stats) > 1:
        print_summary(all_stats)

    # Сохранение результатов
    if args.output:
        with open(args.output, "x", encoding="utf-8") as f:
            json.dump({"inputs": provenance, "results": all_stats}, f, ensure_ascii=False, indent=2)
        print(f"\nРезультаты сохранены: {args.output}")


if __name__ == "__main__":
    main()
