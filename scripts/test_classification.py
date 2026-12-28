# scripts/test_classification.py
"""
Сравнение классификации категорий двумя режимами:
  Режим 2 — BERT (классификатор rubert-tiny2)
  Режим 3 — LLM (классификация через языковую модель)

Режим 1 (GLiNER) исключён из сравнения — он использует тот же
BERT-классификатор что и режим 2, результаты категорий идентичны.

Метрики для каждого режима:
  - Accuracy
  - Macro F1
  - Per-class precision / recall / F1
  - Средняя уверенность
  - Время на тикет

Использование:
  python scripts/test_classification.py
  python scripts/test_classification.py --filter-zero-f1
  python scripts/test_classification.py --tickets my.json
  python scripts/test_classification.py --output results.json
"""
import os
import sys
import json
import time
import argparse

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

from config import cfg

# ── Тестовые тикеты — по 2 примера из каждого из 19 классов ──────────────────
TEST_TICKETS = [
    ("подписание УПД в ЭДО не работает",
     "Проблемы с электронным документооборотом (ЭДО)"),
    ("электронная подпись не верна при подписании документа",
     "Проблемы с электронным документооборотом (ЭДО)"),

    ("за вчерашний день не выгрузились кассы",
     "Кассы не выгружаются / проблемы с фронтолом"),
    ("не выгрузились 4,5,6 кассы через фронтол",
     "Кассы не выгружаются / проблемы с фронтолом"),

    ("не могут войти в программу нет лицензии",
     "Нет лицензии или доступа в систему"),
    ("нет свободной лицензии для входа в 1С",
     "Нет лицензии или доступа в систему"),

    ("не сканируется штрихкод на терминале",
     "Штрихкоды не сканируются или не формируются"),
    ("в журнале заказов отсутствует штрихкод",
     "Штрихкоды не сканируются или не формируются"),

    ("не распечатываются документы",
     "Не выводится на печать / не формируется печатная форма"),
    ("не могут распечатать реализации на доставку",
     "Не выводится на печать / не формируется печатная форма"),

    ("переоценка прошла но на кассе старые цены",
     "Переоценка не дошла до кассы / цены не обновились"),
    ("цены не обновились после переоценки",
     "Переоценка не дошла до кассы / цены не обновились"),

    ("не могут зарезервировать продукцию для отгрузки",
     "Проблемы с резервами или остатками"),
    ("не могу поставить товар в резерв",
     "Проблемы с резервами или остатками"),

    ("не могут сформировать отчет",
     "Не формируется или некорректный отчёт"),
    ("оборотная ведомость не отображается",
     "Не формируется или некорректный отчёт"),

    ("документ не попадает в акт сверки",
     "Проблемы с актами сверки"),
    ("не отражаются операции в актах сверки",
     "Проблемы с актами сверки"),

    ("не могу привязать эквайринг к возврату",
     "Проблемы с эквайрингом"),
    ("при проведении эквайринга выдает ошибку",
     "Проблемы с эквайрингом"),

    ("не работают терминалы ТСД",
     "Проблемы с терминалом сбора данных (ТСД)"),
    ("при загрузке терминала вылазит ошибка",
     "Проблемы с терминалом сбора данных (ТСД)"),

    ("программа 1С зависает при работе",
     "Система зависает"),
    ("система зависла не отвечает",
     "Система зависает"),

    ("при проведении реализации выдает ошибку",
     "Документ не проводится"),
    ("не могу провести накладную",
     "Документ не проводится"),

    ("не могут поменять статус на отгрузить",
     "Не меняется статус документа"),
    ("не могу поменять статус документа",
     "Не меняется статус документа"),

    ("задваивается возврат в документах",
     "Задвоение данных в документе или отчёте"),
    ("дублируются данные в документе",
     "Задвоение данных в документе или отчёте"),

    ("не могут выгрузить инвентаризацию в 1С",
     "Выгрузка данных из 1С"),
    ("интернет заказ не выгружается в 1С",
     "Выгрузка данных из 1С"),

    ("проблема с маркировкой товара",
     "Проблемы с маркировкой"),
    ("честный знак не сканируется",
     "Проблемы с маркировкой"),

    ("ошибка при создании договора реализации",
     "Ошибка при создании или изменении документа"),
    ("при обратной реализации вылазит ошибка",
     "Ошибка при создании или изменении документа"),

    ("вылазит сообщение с ошибкой",
     "Ошибка в системе (общее)"),
    ("возникла ошибка при работе в системе",
     "Ошибка в системе (общее)"),
]


# ── Инициализация ─────────────────────────────────────────────────────────────

def init_use_cases(modes: list) -> dict:
    from pipeline.enrichers import SynonymEnricher, DescriptionEnricher
    import domains.ecoassistant.entities as domain_module
    from infrastructure.schema_repository import InMemorySchemaRepository

    GEN_DIR           = os.path.join(PROJECT_ROOT, "tools", "data_generation")
    SYNONYMS_PATH     = os.path.join(GEN_DIR, "synonyms.json")
    DESCRIPTIONS_PATH = os.path.join(GEN_DIR, "slot_descriptions.json")

    all_entities = [o for o in vars(domain_module).values()
                    if type(o).__name__ == "Entity"]
    if all_entities:
        SynonymEnricher(SYNONYMS_PATH).enrich_all(all_entities)
        DescriptionEnricher(DESCRIPTIONS_PATH).enrich_all(all_entities)

    schema_repo = InMemorySchemaRepository()
    class_names = [f.category.name for f in schema_repo.get_schema().values()]
    use_cases   = {}

    if 1 in modes:
        from infrastructure.ml.transformers_adapters import GLiNERClassifier
        print("Загрузка GLiNER-классификатора...")
        gliner_clf = GLiNERClassifier(class_names=class_names)
        use_cases[1] = gliner_clf
        print("[OK] Режим 1 (GLiNER) готов")

    if 2 in modes:
        from infrastructure.ml.transformers_adapters import HuggingFaceClassifier

        print("Загрузка BERT-классификатора...")
        classifier = HuggingFaceClassifier(
            model_dir=str(cfg.CLASSIFIER_DIR),
            label_map_path=str(cfg.LABEL_MAP_PATH),
        )
        use_cases[2] = classifier
        print("[OK] Режим 2 (BERT) готов")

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

    return use_cases


# ── Метрики ───────────────────────────────────────────────────────────────────

def compute_metrics(results: list) -> dict:
    from collections import defaultdict, Counter

    total   = len(results)
    correct = sum(1 for r in results if r["correct"])

    # Средняя уверенность
    conf_c = [r["confidence"] for r in results if r["correct"]]
    conf_w = [r["confidence"] for r in results if not r["correct"]]

    # Per-class метрики
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    for r in results:
        pred = r["predicted"]
        true = r["expected"]
        if pred == true:
            tp[true] += 1
        else:
            fp[pred] += 1
            fn[true]  += 1

    all_classes = sorted({r["expected"] for r in results})
    per_class   = {}
    for cls in all_classes:
        p  = tp[cls] / (tp[cls] + fp[cls]) if (tp[cls] + fp[cls]) > 0 else 0.0
        r  = tp[cls] / (tp[cls] + fn[cls]) if (tp[cls] + fn[cls]) > 0 else 0.0
        f1 = 2*p*r / (p+r) if (p+r) > 0 else 0.0
        per_class[cls] = {
            "precision": round(p,  3),
            "recall":    round(r,  3),
            "f1":        round(f1, 3),
            "support":   tp[cls] + fn[cls],
        }

    f1s      = [v["f1"] for v in per_class.values() if v["support"] > 0]
    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0

    errors   = Counter(
        (r["expected"], r["predicted"]) for r in results if not r["correct"]
    ).most_common(5)

    return {
        "accuracy":         round(correct / total, 4) if total else 0,
        "correct":          correct,
        "total":            total,
        "macro_f1":         round(macro_f1, 4),
        "avg_conf_correct": round(sum(conf_c)/len(conf_c), 4) if conf_c else 0,
        "avg_conf_wrong":   round(sum(conf_w)/len(conf_w), 4) if conf_w else 0,
        "avg_time":         round(sum(r["elapsed"] for r in results)/total, 3),
        "per_class":        per_class,
        "top_errors":       [
            {"true": t, "pred": p, "count": c} for (t,p),c in errors
        ],
    }


# ── Запуск одного режима ──────────────────────────────────────────────────────

def run_mode(mode_num: int, use_case, tickets: list) -> dict:
    MODE_NAMES = {1: "GLiNER", 2: "BERT", 3: "LLM"}
    name       = MODE_NAMES.get(mode_num, str(mode_num))

    print(f"\n{'='*60}")
    print(f"Режим {mode_num} — {name}  ({len(tickets)} тикетов)")
    print(f"{'='*60}")

    results = []
    for i, (text, expected) in enumerate(tickets, 1):
        t0 = time.time()
        try:
            if mode_num in (1, 2):
                # Прямой вызов классификатора
                predicted, conf = use_case.classify(text)
            else:
                # LLM use case
                result    = use_case.execute(text)
                predicted = result.category.name
                conf      = float(result.class_confidence)
            elapsed   = time.time() - t0
            correct   = predicted == expected

            status = "✓" if correct else "✗"
            print(f"  [{i:2}/{len(tickets)}] {status}  "
                  f"{predicted[:45]:<45}  {conf:.0%}")
            if not correct:
                print(f"           Ожид: {expected}")

            results.append({
                "text":       text,
                "expected":   expected,
                "predicted":  predicted,
                "correct":    correct,
                "confidence": round(conf, 4),
                "elapsed":    round(elapsed, 3),
            })

        except Exception as e:
            elapsed = time.time() - t0
            print(f"  [{i:2}/{len(tickets)}] ОШИБКА: {e}")
            results.append({
                "text":       text,
                "expected":   expected,
                "predicted":  "ОШИБКА",
                "correct":    False,
                "confidence": 0.0,
                "elapsed":    round(elapsed, 3),
                "error":      str(e),
            })

    metrics = compute_metrics(results)
    print(f"\n  Accuracy:   {metrics['correct']}/{metrics['total']} "
          f"({metrics['accuracy']:.1%})")
    print(f"  Macro F1:   {metrics['macro_f1']:.1%}")
    print(f"  Ср. время:  {metrics['avg_time']:.3f}s")

    return {"mode": mode_num, "name": name, "metrics": metrics, "results": results}


# ── Сравнительная таблица ─────────────────────────────────────────────────────

def print_comparison(all_stats: list):
    print(f"\n{'='*65}")
    print("СРАВНЕНИЕ РЕЖИМОВ — КЛАССИФИКАЦИЯ КАТЕГОРИЙ")
    print(f"{'='*65}")

    # Заголовок
    print(f"{'Режим':<22} {'Accuracy':>10} {'Macro F1':>10} "
          f"{'Уверен.✓':>10} {'Уверен.✗':>10} {'Время':>8}")
    print(f"{'─'*22} {'─'*10} {'─'*10} {'─'*10} {'─'*10} {'─'*8}")

    for s in all_stats:
        m = s["metrics"]
        print(
            f"{s['name']:<22} "
            f"{m['correct']}/{m['total']}({m['accuracy']:.0%})".rjust(10) + " "
            f"{m['macro_f1']:.1%}".rjust(10) + " "
            f"{m['avg_conf_correct']:.1%}".rjust(10) + " "
            f"{m['avg_conf_wrong']:.1%}".rjust(10) + " "
            f"{m['avg_time']:.2f}s".rjust(8)
        )

    # Per-class сравнение F1 — только ненулевые
    print(f"\n{'─'*65}")
    print("F1 по классам (только ненулевые результаты):")
    print(f"{'Класс':<50}", end="")
    for s in all_stats:
        print(f"  {s['name'][:8]:>8}", end="")
    print()
    print(f"{'─'*50}", end="")
    for _ in all_stats:
        print(f"  {'─'*8}", end="")
    print()

    all_classes = sorted(all_stats[0]["metrics"]["per_class"].keys())
    for cls in all_classes:
        f1_values = [
            s["metrics"]["per_class"].get(cls, {}).get("f1", 0)
            for s in all_stats
        ]
        bert_f1 = next(
            (s["metrics"]["per_class"].get(cls, {}).get("f1", 0)
             for s in all_stats if s["mode"] == 2),
            None
        )
        # Показываем если класс в BERT_TRAINED_CLASSES или у BERT ненулевой F1
        in_trained = cls in BERT_TRAINED_CLASSES
        if not in_trained and (bert_f1 is None or bert_f1 == 0.0):
            if all(f == 0.0 for f in f1_values):
                continue
        name = cls[:48] + ".." if len(cls) > 48 else cls
        print(f"{name:<50}", end="")
        for f1 in f1_values:
            cell = f"{f1:.1%}" if f1 > 0 else "—"
            print(f"  {cell:>8}", end="")
        print()

    # Топ ошибок для каждого режима
    for s in all_stats:
        errors = s["metrics"]["top_errors"]
        if errors:
            print(f"\nТоп ошибок — {s['name']}:")
            for e in errors:
                true = e["true"][:35] + ".." if len(e["true"]) > 35 else e["true"]
                pred = e["pred"][:35] + ".." if len(e["pred"])  > 35 else e["pred"]
                print(f"  [{e['count']}x] {true}")
                print(f"       → {pred}")


# ── Main ──────────────────────────────────────────────────────────────────────

# Классы где BERT показал ненулевой F1 + несколько плохо определяемых
# для наглядного сравнения с LLM
BERT_TRAINED_CLASSES = {
    # Хорошо определяемые BERT
    "Документ не проводится",
    "Кассы не выгружаются / проблемы с фронтолом",
    "Не формируется или некорректный отчёт",
    "Ошибка в системе (общее)",
    "Проблемы с резервами или остатками",
    "Проблемы с электронным документооборотом (ЭДО)",
    # Плохо определяемые BERT — для контраста
    "Нет лицензии или доступа в систему",
    "Переоценка не дошла до кассы / цены не обновились",
    "Проблемы с актами сверки",
    "Система зависает",
}


def filter_zero_f1_classes(all_stats: list, bert_mode: int = 2) -> list:
    """
    Определяет классы с 0% F1 у BERT (режим 1 или 2)
    и возвращает список классов которые нужно исключить.
    """
    bert_stat = next((s for s in all_stats if s["mode"] == bert_mode), None)
    if not bert_stat:
        bert_stat = next((s for s in all_stats if s["mode"] == 2), None)
    if not bert_stat:
        return []

    zero_classes = [
        cls for cls, m in bert_stat["metrics"]["per_class"].items()
        if m["f1"] == 0.0 and m["support"] > 0
    ]
    return zero_classes


def main():
    parser = argparse.ArgumentParser(
        description="Сравнение классификации категорий тремя режимами"
    )
    parser.add_argument(
        "--modes", nargs="+", type=int, choices=[1, 2, 3],
        default=[1, 2, 3],
        help="Режимы: 1=GLiNER, 2=BERT, 3=LLM (по умолчанию все)"
    )
    parser.add_argument(
        "--tickets", default=None,
        help="JSON-файл с тикетами [{text, expected}] или tikety_train.json"
    )
    parser.add_argument(
        "--output", default=None,
        help="Сохранить результаты в JSON"
    )
    parser.add_argument(
        "--only-trained", action="store_true",
        help="Тестировать только на классах где BERT показал ненулевой F1"
    )
    parser.add_argument(
        "--filter-zero-f1", action="store_true",
        help="Убрать из теста классы с 0%% F1 у BERT и перезапустить сравнение"
    )
    args = parser.parse_args()

    # Загружаем тикеты
    if args.tickets:
        print(f"Загрузка тикетов: {args.tickets}")
        with open(args.tickets, encoding="utf-8") as f:
            data = json.load(f)
        tickets = []
        for r in data:
            text = (r.get("text")
                    or r.get("Текстовое описание проблемы")
                    or r.get("request_text", "")).strip()
            expected = r.get("expected") or r.get("Класс", "")
            if text:
                tickets.append((text, expected))
    else:
        tickets = TEST_TICKETS

    print(f"Тикетов: {len(tickets)} | Режимы: {args.modes}")

    # Инициализация
    print("\nИнициализация...")
    use_cases = init_use_cases(args.modes)

    # Фильтрация по обученным классам
    if args.only_trained:
        original_count = len(tickets)
        tickets = [(t, e) for t, e in tickets if e in BERT_TRAINED_CLASSES]
        print(f"\n[--only-trained] Оставлены только обученные классы ({len(BERT_TRAINED_CLASSES)}):")
        for cls in sorted(BERT_TRAINED_CLASSES):
            print(f"  - {cls}")
        print(f"Тикетов: {original_count} → {len(tickets)}")

    # Тестирование — первый прогон
    all_stats = []
    for mode_num in args.modes:
        if mode_num not in use_cases:
            print(f"\n[ПРОПУСК] Режим {mode_num} не инициализирован")
            continue
        stat = run_mode(mode_num, use_cases[mode_num], tickets)
        all_stats.append(stat)

    # Фильтрация классов с 0% F1 у BERT и повторный прогон
    if args.filter_zero_f1 and any(s["mode"] == 2 for s in all_stats):
        zero_classes = filter_zero_f1_classes(all_stats)
        if zero_classes:
            print(f"\n{'='*60}")
            print(f"ФИЛЬТРАЦИЯ: убираем {len(zero_classes)} классов с 0% F1 у BERT")
            for cls in sorted(zero_classes):
                print(f"  - {cls}")

            filtered_tickets = [
                (t, e) for t, e in tickets if e not in zero_classes
            ]
            print(f"Осталось тикетов: {len(filtered_tickets)} (было {len(tickets)})")

            print("\nПовторный прогон на отфильтрованных тикетах...")
            all_stats = []
            for mode_num in args.modes:
                if mode_num not in use_cases:
                    continue
                stat = run_mode(mode_num, use_cases[mode_num], filtered_tickets)
                all_stats.append(stat)
        else:
            print("\nНет классов с 0% F1 — фильтрация не требуется")

    # Сравнение
    if len(all_stats) > 1:
        print_comparison(all_stats)

    # Сохранение
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(all_stats, f, ensure_ascii=False, indent=2)
        print(f"\nРезультаты сохранены: {args.output}")


if __name__ == "__main__":
    main()