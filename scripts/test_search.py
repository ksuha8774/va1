# scripts/test_search.py
"""
Тестирование поиска тикетов в базе данных.

Два вида поиска:
  1. Полнотекстовый (search)    — по ключевым словам через Elasticsearch
  2. Поиск похожих (find_similar) — многокритериальный: класс + слоты + текст

Для тестирования поиска похожих используется режим 2 (BERT) для
предварительной классификации и извлечения слотов запроса.

Требования:
  - Запущенный Elasticsearch
  - Хотя бы несколько тикетов в базе (запусти import_annotated.py)

Использование:
  python scripts/test_search.py
  python scripts/test_search.py --limit 5
  python scripts/test_search.py --output results.json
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

# ── Тестовые запросы ──────────────────────────────────────────────────────────
SEARCH_QUERIES = [
    {
        "query":    "не выгрузились кассы",
        "expected": "Кассы не выгружаются / проблемы с фронтолом",
        "description": "Точное совпадение по ключевым словам",
    },
    {
        "query":    "кассы фронтол",
        "expected": "Кассы не выгружаются / проблемы с фронтолом",
        "description": "Неполный запрос — ключевые слова без контекста",
    },
    {
        "query":    "провести реализацию ошибка",
        "expected": "Документ не проводится",
        "description": "Поиск по глаголу и документу",
    },
    {
        "query":    "отчет не формируется",
        "expected": "Не формируется или некорректный отчёт",
        "description": "Поиск по типу проблемы",
    },
    {
        "query":    "эдо подписание упд",
        "expected": "Проблемы с электронным документооборотом (ЭДО)",
        "description": "Поиск по аббревиатуре",
    },
    {
        "query":    "резерв продукция отгрузка",
        "expected": "Проблемы с резервами или остатками",
        "description": "Поиск по нескольким ключевым словам",
    },
]

SIMILAR_QUERIES = [
    {
        "text":     "не могу провести накладную, выдает ошибку",
        "expected": "Документ не проводится",
        "description": "Похожий тикет о проведении документа",
    },
    {
        "text":     "кассы за вчера не выгрузились в 1С",
        "expected": "Кассы не выгружаются / проблемы с фронтолом",
        "description": "Похожий тикет о кассах",
    },
    {
        "text":     "не могут сформировать оборотную ведомость",
        "expected": "Не формируется или некорректный отчёт",
        "description": "Похожий тикет об отчётах",
    },
    {
        "text":     "не зарезервировали товар для клиента",
        "expected": "Проблемы с резервами или остатками",
        "description": "Похожий тикет о резервах",
    },
    {
        "text":     "ЭДО перестало работать не могут подписать документы",
        "expected": "Проблемы с электронным документооборотом (ЭДО)",
        "description": "Похожий тикет об ЭДО",
    },
]


def test_fulltext_search(ticket_repo, queries: list, limit: int) -> dict:
    """Тестирует полнотекстовый поиск."""
    print(f"\n{'='*60}")
    print("ПОЛНОТЕКСТОВЫЙ ПОИСК (Elasticsearch)")
    print(f"{'='*60}")

    correct    = 0
    total_time = 0.0
    results    = []

    for i, q in enumerate(queries, 1):
        query    = q["query"]
        expected = q["expected"]
        desc     = q["description"]

        t0 = time.time()
        try:
            hits    = ticket_repo.search(query=query, limit=limit)
            elapsed = time.time() - t0
            total_time += elapsed

            # Проверяем есть ли ожидаемый класс среди топ результатов
            found_classes = [h.get("category_name", "") for h in hits]
            is_correct    = expected in found_classes
            top1_class    = found_classes[0] if found_classes else "—"
            top1_score    = hits[0].get("_score", 0) if hits else 0

            if is_correct:
                correct += 1

            status = "✓" if is_correct else "✗"
            print(f"\n[{i}/{len(queries)}] {status}  {desc}")
            print(f"  Запрос:   {query!r}")
            print(f"  Ожидалось: {expected}")
            print(f"  Топ-1:     {top1_class} (score={top1_score:.2f})")
            print(f"  Всего найдено: {len(hits)}")

            if not is_correct and found_classes:
                print(f"  Все классы: {', '.join(set(found_classes[:3]))}")

            results.append({
                "query":      query,
                "expected":   expected,
                "top1_class": top1_class,
                "correct":    is_correct,
                "hits":       len(hits),
                "elapsed":    round(elapsed, 3),
            })

        except Exception as e:
            elapsed = time.time() - t0
            print(f"\n[{i}/{len(queries)}] ОШИБКА: {e}")
            results.append({"query": query, "error": str(e), "correct": False})

    accuracy  = correct / len(queries) if queries else 0
    avg_time  = total_time / len(queries) if queries else 0

    print(f"\n{'─'*60}")
    print(f"Accuracy:   {correct}/{len(queries)} ({accuracy:.0%})")
    print(f"Ср. время:  {avg_time:.3f}s")

    return {
        "type":     "fulltext",
        "accuracy": round(accuracy, 4),
        "correct":  correct,
        "total":    len(queries),
        "avg_time": round(avg_time, 3),
        "results":  results,
    }


def test_similar_search(ticket_repo, use_case, queries: list, limit: int) -> dict:
    """Тестирует поиск похожих тикетов."""
    print(f"\n{'='*60}")
    print("ПОИСК ПОХОЖИХ ТИКЕТОВ (многокритериальный)")
    print(f"{'='*60}")

    correct    = 0
    total_time = 0.0
    results    = []

    for i, q in enumerate(queries, 1):
        text     = q["text"]
        expected = q["expected"]
        desc     = q["description"]

        t0 = time.time()
        try:
            # Сначала анализируем тикет чтобы получить класс и слоты
            ticket  = use_case.execute(text)
            hits    = ticket_repo.find_similar(ticket, limit=limit)
            elapsed = time.time() - t0
            total_time += elapsed

            found_classes = [h.get("category_name", "") for h in hits]
            is_correct    = expected in found_classes
            top1_class    = found_classes[0] if found_classes else "—"
            top1_score    = hits[0].get("_score", 0) if hits else 0

            if is_correct:
                correct += 1

            status = "✓" if is_correct else "✗"
            print(f"\n[{i}/{len(queries)}] {status}  {desc}")
            print(f"  Запрос:    {text[:55]}")
            print(f"  Класс запроса: {ticket.category.name[:45]} "
                  f"({ticket.class_confidence:.0%})")
            print(f"  Ожидалось: {expected}")
            print(f"  Топ-1:     {top1_class} (score={top1_score:.2f})")
            print(f"  Найдено:   {len(hits)} похожих тикетов")

            # Показываем топ-3
            for j, hit in enumerate(hits[:3], 1):
                cls   = hit.get("category_name", "—")
                score = hit.get("_score", 0)
                txt   = hit.get("ticket_text", "")[:40]
                print(f"    [{j}] {score:.2f} | {cls[:35]} | {txt}")

            results.append({
                "text":            text,
                "expected":        expected,
                "predicted_class": ticket.category.name,
                "top1_class":      top1_class,
                "correct":         is_correct,
                "hits":            len(hits),
                "elapsed":         round(elapsed, 3),
            })

        except Exception as e:
            elapsed = time.time() - t0
            print(f"\n[{i}/{len(queries)}] ОШИБКА: {e}")
            results.append({"text": text, "error": str(e), "correct": False})

    accuracy = correct / len(queries) if queries else 0
    avg_time = total_time / len(queries) if queries else 0

    print(f"\n{'─'*60}")
    print(f"Accuracy:   {correct}/{len(queries)} ({accuracy:.0%})")
    print(f"Ср. время:  {avg_time:.3f}s")

    return {
        "type":     "similar",
        "accuracy": round(accuracy, 4),
        "correct":  correct,
        "total":    len(queries),
        "avg_time": round(avg_time, 3),
        "results":  results,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Тестирование поиска тикетов"
    )
    parser.add_argument(
        "--limit", type=int, default=10,
        help="Количество результатов поиска (по умолчанию 10)"
    )
    parser.add_argument(
        "--output", default=None,
        help="Сохранить результаты в JSON"
    )
    parser.add_argument(
        "--type", choices=["fulltext", "similar", "both"], default="both",
        help="Тип поиска для тестирования (по умолчанию оба)"
    )
    args = parser.parse_args()

    # Подключение к ES
    print("Подключение к Elasticsearch...")
    try:
        from infrastructure.elastic_repository import ElasticTicketRepository
        ticket_repo = ElasticTicketRepository(host=cfg.ES_HOST)
        total = ticket_repo.get_total_count()
        print(f"[OK] ES подключён. Тикетов в базе: {total}")
        if total == 0:
            print("[ОШИБКА] База данных пуста.")
            print("Сначала запусти: python scripts/import_annotated.py")
            sys.exit(1)
    except Exception as e:
        print(f"[ОШИБКА] ES недоступен: {e}")
        sys.exit(1)

    # Инициализация use case для поиска похожих
    use_case = None
    if args.type in ("similar", "both"):
        print("\nЗагрузка моделей для анализа запроса...")
        from pipeline.enrichers import SynonymEnricher, DescriptionEnricher
        import domains.ecoassistant.entities as domain_module
        from infrastructure.schema_repository import InMemorySchemaRepository
        from infrastructure.ml.transformers_adapters import (
            HuggingFaceClassifier, GLiNERSlotExtractor, PerEntityBertExtractor,
        )
        from infrastructure.extractors import SmartEntityExtractor
        from application.use_cases import AnalyzeTicketSchemaDrivenUseCase

        GEN_DIR           = os.path.join(PROJECT_ROOT, "tools", "data_generation")
        SYNONYMS_PATH     = os.path.join(GEN_DIR, "synonyms.json")
        DESCRIPTIONS_PATH = os.path.join(GEN_DIR, "slot_descriptions.json")

        all_entities = [o for o in vars(domain_module).values()
                        if type(o).__name__ == "Entity"]
        if all_entities:
            SynonymEnricher(SYNONYMS_PATH).enrich_all(all_entities)
            DescriptionEnricher(DESCRIPTIONS_PATH).enrich_all(all_entities)

        schema_repo = InMemorySchemaRepository()
        classifier  = HuggingFaceClassifier(
            model_dir=str(cfg.CLASSIFIER_DIR),
            label_map_path=str(cfg.LABEL_MAP_PATH),
        )
        gliner     = GLiNERSlotExtractor(threshold=0.45)
        from scripts.ner_evaluation_inputs import NerEvaluationInputs
        per_entity = PerEntityBertExtractor(
            models_dir=str(cfg.MODELS_DIR),
            model_dirs=NerEvaluationInputs(PROJECT_ROOT).analysis.settings.NER_MODEL_DIRS,
            gliner_fallback=gliner,
        )
        use_case = AnalyzeTicketSchemaDrivenUseCase(
            classifier=classifier,
            extractor=SmartEntityExtractor(slot_extractor=per_entity),
            schema=schema_repo,
        )
        print("[OK] Модели загружены")

    # Тестирование
    all_stats = []

    if args.type in ("fulltext", "both"):
        stat = test_fulltext_search(ticket_repo, SEARCH_QUERIES, args.limit)
        all_stats.append(stat)

    if args.type in ("similar", "both"):
        stat = test_similar_search(ticket_repo, use_case, SIMILAR_QUERIES, args.limit)
        all_stats.append(stat)

    # Итоговая сводка
    print(f"\n{'='*60}")
    print("ИТОГ")
    print(f"{'='*60}")
    for s in all_stats:
        name = "Полнотекстовый поиск" if s["type"] == "fulltext" else "Поиск похожих"
        print(f"  {name:<25} {s['correct']}/{s['total']} "
              f"({s['accuracy']:.0%})  {s['avg_time']:.3f}s")

    # Сохранение
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(all_stats, f, ensure_ascii=False, indent=2)
        print(f"\nРезультаты сохранены: {args.output}")


if __name__ == "__main__":
    main()
