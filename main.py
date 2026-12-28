# main.py
import os
from pathlib import Path

from config import cfg

from infrastructure.ml.transformers_adapters import (
    GLiNERSlotExtractor,
)
from infrastructure.extractors import SmartEntityExtractor
from infrastructure.model_metadata import has_model_weights
from infrastructure.schema_repository import InMemorySchemaRepository
from infrastructure.system_factory import schema_slots

from application.use_cases import (
    AnalyzeTicketSpecificSimpleUseCase,
    AnalyzeTicketRagUseCase,
)

from pipeline.enrichers import SynonymEnricher, DescriptionEnricher

from infrastructure.json_ticket_repository import JsonTicketRepository
from infrastructure.cross_encoder_ranker import CrossEncoderRanker

BASE_DIR          = os.path.dirname(os.path.abspath(__file__))
GEN_DIR           = os.path.join(BASE_DIR, "tools", "data_generation")
SYNONYMS_PATH     = os.path.join(GEN_DIR, "synonyms.json")
DESCRIPTIONS_PATH = os.path.join(GEN_DIR, "slot_descriptions.json")

MODE_NAMES = {
    "1": "specific_simple",
    "2": "schema_driven",
    "ce": "cross_encoder_schema",
    "rag": "rag",
}


def apply_enrichments(schema=None) -> None:
    schema = schema if schema is not None else InMemorySchemaRepository()
    all_entities = [slot.entity for slot in schema_slots(schema)]
    if not all_entities:
        print("[Pipeline] Сущности домена не найдены — обогащение пропущено.")
        return
    print(f"[Pipeline] Обогащение {len(all_entities)} сущностей домена")
    SynonymEnricher(SYNONYMS_PATH).enrich_all(all_entities)
    DescriptionEnricher(DESCRIPTIONS_PATH).enrich_all(all_entities)
    print("[Pipeline] Обогащение завершено.")


def init_elastic(host: str = None):
    host = host or cfg.ES_HOST
    try:
        from infrastructure.elastic_repository import ElasticTicketRepository
        repo  = ElasticTicketRepository(host=host)
        count = repo.get_total_count()
        print(f"[ES] Подключение установлено. Тикетов в базе: {count}")
        return repo
    except Exception as e:
        print(f"[ES] Не удалось подключиться к Elasticsearch: {e}")
        print("[ES] Система запущена без сохранения истории.")
        return None


def init_chroma(persist_dir: str = "./chroma_db"):
    try:
        from infrastructure.vector_repository import ChromaVectorRepository
        repo  = ChromaVectorRepository(persist_directory=persist_dir)
        count = repo.count()
        print(f"[Chroma] Инициализирована. Тикетов: {count} | Сущностей: {repo.count_entities()}")
        return repo
    except Exception as e:
        print(f"[Chroma] Не удалось инициализировать ChromaDB: {e}")
        print("[Chroma] Режим 4 недоступен.")
        return None


def print_search_results(results: list) -> None:
    if not results:
        print("  Ничего не найдено.")
        return
    for i, doc in enumerate(results, 1):
        score_str = f"  релевантность: {doc['_score']}" if "_score" in doc else ""
        slots_str = ", ".join(
            f"{s['entity_name']}={s['text_value']!r}"
            for s in doc.get("slots", [])
        ) or "—"
        print(f"  {i}. [{doc['category_name']}] {doc['ticket_text'][:70]}...")
        print(f"     Слоты: {slots_str}{score_str}")


def print_stats(stats: dict, total: int) -> None:
    if not stats:
        print("  Статистика пуста — нет сохранённых тикетов.")
        return
    print(f"  Всего тикетов: {total}\n")
    print(f"  {'Класс':<35} {'Кол-во':>8}  {'Ср. уверенность':>16}")
    print("  " + "─" * 63)
    for cls, data in sorted(stats.items(), key=lambda x: -x[1]["count"]):
        print(f"  {cls:<35} {data['count']:>8}  {data['avg_confidence']:>16.3f}")


KNOWN_COMMANDS = ["search", "slot", "similar", "stats", "delete", "chroma",
                  "export", "import", "mode", "help", "exit", "выход", "quit"]


def _looks_like_command(text: str) -> str | None:
    """
    Проверяет, похож ли текст на команду с опечаткой.
    Берёт первое слово и ищет близкое совпадение среди известных команд.
    Возвращает подсказку-строку или None если это явно не команда.
    """
    import difflib
    first_word = text.strip().split()[0].lower() if text.strip() else ""
    # Короткий ввод (1-2 символа) — не считаем командой
    if len(first_word) < 3:
        return None
    matches = difflib.get_close_matches(first_word, KNOWN_COMMANDS, n=1, cutoff=0.6)
    if matches:
        suggestion = matches[0]
        # Не подсказываем если первое слово уже точно совпадает (это тикет)
        if first_word == suggestion:
            return None
        return suggestion
    return None


def handle_es_command(user_input: str, ticket_repo, use_case=None, vector_repo=None, schema=None) -> bool:
    """
    Обрабатывает ES и Chroma команды. Возвращает True если команда была распознана,
    False если это обычный текст тикета.
    """
    cmd = user_input.strip().lower()

    # chroma — команды векторной базы
    if cmd.startswith("chroma"):
        sub = cmd[len("chroma"):].strip()

        if sub == "stats":
            if not vector_repo:
                print("[Chroma] ChromaDB недоступна.")
                return True
            print(f"\n[Chroma] Статистика:")
            print(f"  Тикеты (коллекция tickets):    {vector_repo.count()}")
            print(f"  Сущности (коллекция entities): {vector_repo.count_entities()}")
            return True

        if sub == "import":
            if not vector_repo:
                print("[Chroma] ChromaDB недоступна.")
                return True
            if not ticket_repo:
                print("[Chroma] Elasticsearch недоступен — нечего импортировать.")
                return True
            print("[Chroma] Синхронизация тикетов из ES → Chroma...")
            count = vector_repo.import_from_elastic(ticket_repo)
            print(f"[Chroma] Готово: {count} тикетов добавлено.")
            return True

        if sub == "index-entities":
            if not vector_repo:
                print("[Chroma] ChromaDB недоступна.")
                return True
            selected = schema if schema is not None else InMemorySchemaRepository()
            entities = [slot.entity for slot in schema_slots(selected)]
            print(f"[Chroma] Индексирование {len(entities)} сущностей домена...")
            count = vector_repo.index_entities(entities)
            print(f"[Chroma] Готово: {count} значений проиндексировано.")
            return True

        # Неизвестная chroma-подкоманда
        print("Доступные chroma-команды: chroma import | chroma index-entities | chroma stats")
        return True

    # similar <текст тикета> — поиск похожих по тексту
    if cmd.startswith("similar "):
        if not ticket_repo:
            print("[ES] Elasticsearch недоступен.")
            return True
        text = user_input[8:].strip()
        if not text:
            print("Формат: similar <текст тикета>")
            print("Пример: similar не могу провести накладную")
            return True
        if use_case is None:
            print("[similar] Use case недоступен.")
            return True

        print("[similar] Анализирую текст...")
        source_ticket = use_case.execute(text)

        # Показываем как система поняла запрос
        source_slots_raw = [
            {"entity_name": sv.description.entity.name,
             "text_value":  sv.text_value}
            for sv in (source_ticket.universal_slots + source_ticket.specific_slots)
        ]
        print(f"\n[ES] Запрос:")
        print(f"     [{source_ticket.category.name}] {text[:120]}")
        if source_slots_raw:
            print("     Слоты:")
            for s in source_slots_raw:
                print(f"       • {s['entity_name']}: {s['text_value']!r}")
        else:
            print("     Слоты: не извлечены")

        results = ticket_repo.find_similar(source_ticket)

        print(f"\n[ES] Похожие тикеты:")
        if not results:
            print("  Ничего не найдено.")
        for i, r in enumerate(results, 1):
            details = r.get("match_details", {})
            same    = "✓ класс" if details.get("same_class") else "✗ класс"
            matched = details.get("matched_slots", [])

            result_slots = r.get("slots", [])
            max_slots = max(len(source_slots_raw), len(result_slots))
            ratio = len(matched) / max_slots if max_slots > 0 else 0.0

            print(f"  {i}. [{r['category_name']}]")
            print(f"     {r['ticket_text'][:120]}")
            print(f"     {same} | совпавшие слоты: {', '.join(matched) or '—'} ({ratio:.0%})")
            if result_slots:
                print("     Слоты:")
                for s in result_slots:
                    marker = "●" if s["entity_name"] in matched else "○"
                    print(f"       {marker} {s['entity_name']}: {s['text_value']!r}")
        return True

    # search <фраза>
    if cmd.startswith("search "):
        if not ticket_repo:
            print("[ES] Elasticsearch недоступен.")
            return True
        query = user_input[7:].strip()
        print(f"\n[ES] Поиск: {query!r}")
        results = ticket_repo.search(query, limit=5)
        print_search_results(results)
        return True

    # slot <ENTITY> <значение>
    if cmd.startswith("slot "):
        if not ticket_repo:
            print("[ES] Elasticsearch недоступен.")
            return True
        parts = user_input.split(maxsplit=2)
        if len(parts) < 3:
            print("Формат: slot <ИМЯ_СУЩНОСТИ> <значение>")
            print("Пример: slot ACTION подписание")
            return True
        entity_name, value = parts[1].upper(), parts[2]
        print(f"\n[ES] Поиск слота {entity_name}={value!r}")
        results = ticket_repo.search_by_slot(entity_name, value, limit=5)
        print_search_results(results)
        return True

    # stats
    if cmd == "stats":
        if not ticket_repo:
            print("[ES] Elasticsearch недоступен.")
            return True
        stats = ticket_repo.get_stats()
        total = ticket_repo.get_total_count()
        print()
        print_stats(stats, total)
        return True

    # export
    if cmd == "export":
        json_repo = JsonTicketRepository()
        if not ticket_repo:
            print("[export] ES недоступен — нечего экспортировать.")
            return True
        print(f"[export] Экспорт из ES в {json_repo.path}...")
        count = json_repo.export_from_elastic(ticket_repo)
        print(f"[export] Готово: {count} тикетов сохранено в JSON.")
        return True

    # delete <id>
    if cmd.startswith("delete "):
        if not ticket_repo:
            print("[ES] Elasticsearch недоступен.")
            return True
        parts = user_input.split(maxsplit=1)
        if len(parts) < 2:
            print("Формат: delete <doc_id>")
            print("Пример: delete abc123")
            return True
        doc_id = parts[1].strip()
        deleted = ticket_repo.delete(doc_id)
        if deleted:
            if vector_repo:
                vector_repo.delete(doc_id)
                print(f"[ES+Chroma] Тикет {doc_id!r} удалён.")
            else:
                print(f"[ES] Тикет {doc_id!r} удалён.")
        else:
            print(f"[ES] Тикет {doc_id!r} не найден.")
        return True

    # import (восстановление ES из JSON)
    if cmd == "import":
        json_repo = JsonTicketRepository()
        if not ticket_repo:
            print("[import] ES недоступен.")
            return True
        count = json_repo.get_total_count()
        if count == 0:
            print(f"[import] JSON-хранилище пустое: {json_repo.path}")
            return True
        print(f"[import] Импорт {count} тикетов из JSON в ES...")
        imported = json_repo.import_to_elastic(ticket_repo)
        print(f"[import] Готово: {imported} тикетов загружено в ES.")
        return True

    # Проверяем опечатку — если похоже на команду, предупреждаем
    suggestion = _looks_like_command(user_input)
    if suggestion:
        print(f"  Неизвестная команда. Возможно, вы имели в виду: {suggestion!r}")
        print(f"  Введите 'help' для списка команд.")
        print(f"  Если это текст тикета — начните его со строчной буквы или добавьте знак препинания.")
        return True

    return False


def print_es_help(ticket_repo) -> None:
    es_status = "✓ подключён" if ticket_repo else "✗ недоступен"
    print("\n" + "=" * 55)
    print(f"  Elasticsearch: {es_status}")
    print("  Команды базы данных (доступны всегда):")
    print("    search <фраза>           — полнотекстовый поиск")
    print("    slot <ENTITY> <значение> — поиск по слоту")
    print("    similar <текст тикета>   — похожие тикеты по тексту (класс + слоты + текст)")
    print("    delete <doc_id>          — удалить тикет по id")
    print("    stats                    — статистика по классам")
    print("    export                   — выгрузить ES → JSON файл")
    print("    import                   — загрузить JSON → ES")
    print("    chroma import            — синхронизировать ES → Chroma (тикеты)")
    print("    chroma index-entities    — индексировать сущности домена в Chroma")
    print("    chroma stats             — статистика векторной базы")
    print("=" * 55)


def print_pipeline_menu(current_mode: str, ticket_repo, vector_repo=None) -> None:
    es_status     = "✓ подключён" if ticket_repo else "✗ недоступен"
    chroma_status = f"✓ {vector_repo.count()} тикетов" if vector_repo else "✗ недоступна"
    print("\n" + "=" * 55)
    print("Режимы обработки тикетов:")
    print("  1 — Специфичный пайплайн (все слоты через GLiNER)")
    print("  2 — Схема-фреймы (Per-Entity BERT)   [по умолчанию]")
    print("  3 — RAG (kNN классификация + CrossEncoder слоты)")
    print("=" * 55)
    print(f"  Текущий режим: {current_mode}  |  ES: {es_status}  |  Chroma: {chroma_status}")
    print("  'mode' — сменить режим  |  'help' — команды  |  'exit' — выход")
    print("=" * 55 + "\n")


def main():
    from infrastructure.domain_profiles import DomainRegistry
    from infrastructure.schema_analysis import SchemaAnalysis

    profile = DomainRegistry(Path(BASE_DIR)).get(os.getenv("NLU_DOMAIN"))
    engine = SchemaAnalysis(profile)
    status = engine.status()
    schema = engine.schema
    slots = schema_slots(schema)
    use_cases = {}
    for mode in status["modes"]:
        try:
            use_cases[mode] = engine.case(mode)
        except Exception as exc:
            print(f"Режим {mode} недоступен: {exc}")
    if os.getenv("NLU_ENABLE_GLINER", "0") == "1" and "2" in use_cases:
        try:
            gliner = SmartEntityExtractor(GLiNERSlotExtractor(threshold=0.45), engine.settings.EXTRACTION_POLICIES)
            use_cases["1"] = AnalyzeTicketSpecificSimpleUseCase(use_cases["2"].classifier, gliner, slots, schema)
        except Exception as exc:
            print("GLiNER недоступен:", exc)
    if not use_cases:
        print("Не удалось подключить ни один классификатор.")
        for task in ("classifier", "cross_encoder"):
            if task in status["model_errors"]:
                print(f"{task}: {status['model_errors'][task]}")
        return 1
    print("Активные категории:", ", ".join(schema.get_schema()))
    print("2 — BERT + фреймы; ce — Cross-Encoder + те же фреймы.")
    print("Оба режима используют общие модели извлечения сущностей.")
    print("mode — выбрать классификатор; exit — завершить; help — команды хранения.")
    storage_enabled = os.getenv("NLU_ENABLE_STORAGE", "0") == "1"
    ticket_repo = init_elastic(host=cfg.ES_HOST) if storage_enabled else None
    vector_repo = init_chroma(persist_dir=str(cfg.CHROMA_DIR)) if storage_enabled else None
    if vector_repo and (cfg.CROSS_ENCODER_DIR / "config.json").is_file() and has_model_weights(cfg.CROSS_ENCODER_DIR):
        use_cases["rag"] = AnalyzeTicketRagUseCase(
            vector_repo, CrossEncoderRanker(str(cfg.CROSS_ENCODER_DIR)), schema, all_slots=slots)
        print("rag — исходный kNN + ранкер значений (отдельная стратегия).")
    mode = "2" if "2" in use_cases else next(iter(use_cases))
    while True:
        try:
            text = input(f"[{mode}] > ").strip()
            if not text:
                continue
            if text.lower() in {"exit", "выход", "quit"}:
                return 0
            if text.lower() == "mode":
                selected = input("Режим (" + "/".join(use_cases) + "): ").strip()
                if selected in use_cases:
                    mode = selected
                continue
            if text.lower() == "help":
                print_es_help(ticket_repo)
                continue
            if handle_es_command(text, ticket_repo, use_case=use_cases[mode], vector_repo=vector_repo, schema=schema):
                continue
            result = use_cases[mode].execute(text)
            print(f"Категория: {result.category.name if result.category else 'не определена'}; оценка {result.class_confidence:.3f}")
            for value in result.universal_slots + result.specific_slots:
                print(f"  {value.description.entity.name}: {value.text_value} (из текста: {value.raw_text})")
        except (KeyboardInterrupt, EOFError):
            return 0
        except Exception as exc:
            print("Ошибка обработки:", exc)


if __name__ == "__main__":
    raise SystemExit(main())
