# scripts/import_annotated.py
"""
Импорт размеченных реальных тикетов в ES и Chroma.

Читает готовый размеченный файл (real_ner_tickets.json или real_tikety_train.json)
и сохраняет каждый тикет напрямую в ES и Chroma без повторного анализа.

Использование:
  python scripts/import_annotated.py
  python scripts/import_annotated.py --file runs/real_ner_tickets.json
  python scripts/import_annotated.py --dry-run
"""
import os
import sys
import json
import argparse

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

from config import cfg


def build_processed_ticket(record: dict, slots=None):
    """
    Строит ProcessedTicket из размеченной записи.
    Поддерживает оба формата:
      - real_ner_tickets.json  (с полями tokens, labels, class)
      - real_tikety_train.json (с полями Текстовое описание проблемы, Класс)
    """
    from framework_domain.entity_types import (
        ProcessedTicket, Category, SlotValue, SlotDescription, Entity
    )
    from infrastructure.schema_repository import InMemorySchemaRepository
    from infrastructure.system_factory import schema_slots
    slots = slots if slots is not None else schema_slots(InMemorySchemaRepository())

    # Текст тикета
    text = (
        record.get("text")
        or record.get("Текстовое описание проблемы")
        or record.get("request_text")
        or ""
    ).strip()

    # Класс
    class_name = (
        record.get("class")
        or record.get("Класс")
        or ""
    ).strip()

    if not text or not class_name:
        return None

    category = Category(name=class_name)

    # Слоты из BIO-разметки (если есть поля tokens и labels)
    specific_slots = []
    tokens = record.get("tokens", [])
    labels = record.get("labels", [])

    if tokens and labels:
        # Собираем spans из BIO-меток
        current_entity = None
        current_tokens = []

        for token, label in zip(tokens, labels):
            if label == "O":
                if current_entity and current_tokens:
                    specific_slots.append((current_entity, " ".join(current_tokens)))
                current_entity = None
                current_tokens = []
            elif label.startswith("B-"):
                if current_entity and current_tokens:
                    specific_slots.append((current_entity, " ".join(current_tokens)))
                # B-ACTION_EXP → entity_name = ACTION
                entity_name    = label[2:].split("_")[0]
                current_entity = entity_name
                current_tokens = [token]
            elif label.startswith("I-"):
                if current_entity:
                    current_tokens.append(token)

        if current_entity and current_tokens:
            specific_slots.append((current_entity, " ".join(current_tokens)))

    # Строим SlotValue для каждого span
    slot_values = []
    for entity_name, value in specific_slots:
        # Ищем SlotDescription для данной сущности
        slot_desc = next(
            (sd for sd in slots if sd.entity.name == entity_name),
            None
        )
        if slot_desc is None:
            # Создаём заглушку
            from framework_domain.entity_types import SlotDescription, Entity
            slot_desc = SlotDescription(
                entity=Entity(name=entity_name, values=[])
            )

        sv = SlotValue(
            text_value  = value,
            raw_text    = value,
            description = slot_desc,
            score       = 1.0,  # разметка вручную — уверенность максимальная
        )
        slot_values.append(sv)

    return ProcessedTicket(
        ticket_text      = text,
        category         = category,
        class_confidence = 1.0,  # разметка вручную
        universal_slots  = [],
        specific_slots   = slot_values,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Импорт размеченных тикетов в ES и Chroma"
    )
    parser.add_argument(
        "--file", default=None,
        help=(
            "Путь к размеченному файлу. "
            "По умолчанию: runs/real_ner_tickets.json"
        )
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Только разбор без сохранения в БД"
    )
    parser.add_argument(
        "--skip-chroma", action="store_true",
        help="Не сохранять в Chroma"
    )
    args = parser.parse_args()

    file_path = args.file or os.path.join(
        PROJECT_ROOT, "runs", "real_ner_tickets.json"
    )

    # Если NER-файл не найден — пробуем clf-файл
    if not os.path.exists(file_path):
        alt = os.path.join(PROJECT_ROOT, "runs", "real_tikety_train.json")
        if os.path.exists(alt):
            print(f"[INFO] {file_path} не найден, использую {alt}")
            file_path = alt
        else:
            print(f"[ОШИБКА] Файл не найден: {file_path}")
            print("Сначала запусти: python scripts/annotate_real_tickets.py")
            sys.exit(1)

    # Загружаем данные
    print(f"Загрузка: {file_path}")
    with open(file_path, encoding="utf-8") as f:
        records = json.load(f)
    print(f"Записей: {len(records)}")

    if args.dry_run:
        print("\n[DRY-RUN] Проверяем разбор без сохранения...")

    # Инициализация репозиториев
    ticket_repo = None
    vector_repo = None

    if not args.dry_run:
        try:
            from infrastructure.elastic_repository import ElasticTicketRepository
            ticket_repo = ElasticTicketRepository(host=cfg.ES_HOST)
            ticket_repo.get_total_count()
            print(f"[OK] ES подключён: {cfg.ES_HOST}")
        except Exception as e:
            print(f"[ОШИБКА] ES недоступен: {e}")
            sys.exit(1)

        if not args.skip_chroma:
            try:
                from infrastructure.vector_repository import ChromaVectorRepository
                vector_repo = ChromaVectorRepository(
                    persist_directory=str(cfg.CHROMA_DIR)
                )
                print(f"[OK] Chroma подключена")
            except Exception as e:
                print(f"[ВНИМАНИЕ] Chroma недоступна: {e} — продолжаем без неё")

    # Обогащение сущностей синонимами
    from pipeline.enrichers import SynonymEnricher, DescriptionEnricher
    from infrastructure.schema_repository import InMemorySchemaRepository
    from infrastructure.system_factory import schema_slots

    GEN_DIR           = os.path.join(PROJECT_ROOT, "tools", "data_generation")
    SYNONYMS_PATH     = os.path.join(GEN_DIR, "synonyms.json")
    DESCRIPTIONS_PATH = os.path.join(GEN_DIR, "slot_descriptions.json")

    slots = schema_slots(InMemorySchemaRepository())
    all_entities = [slot.entity for slot in slots]
    if all_entities:
        SynonymEnricher(SYNONYMS_PATH).enrich_all(all_entities)
        DescriptionEnricher(DESCRIPTIONS_PATH).enrich_all(all_entities)

    # Обработка и сохранение
    print(f"\nОбработка...")
    print("─" * 55)

    saved    = 0
    skipped  = 0
    errors   = 0

    from collections import Counter
    class_counts = Counter()
    slot_counts  = Counter()

    for i, record in enumerate(records, 1):
        try:
            ticket = build_processed_ticket(record, slots)

            if ticket is None:
                skipped += 1
                continue

            class_counts[ticket.category.name] += 1
            for sv in ticket.specific_slots:
                slot_counts[sv.description.entity.name] += 1

            if args.dry_run:
                slots_str = ", ".join(
                    f"{sv.description.entity.name}={sv.text_value!r}"
                    for sv in ticket.specific_slots[:3]
                ) or "нет слотов"
                print(f"[{i:3}] {ticket.category.name[:40]}")
                print(f"      {ticket.ticket_text[:60]}")
                print(f"      Слоты: {slots_str}")
                saved += 1
                continue

            # Сохраняем в ES — pipeline_mode совпадает с режимом 2 (схема-фреймы)
            doc_id = ticket_repo.save(
                ticket, pipeline_mode="schema_driven"
            )

            # Сохраняем в Chroma
            if vector_repo and doc_id:
                vector_repo.add(ticket, doc_id=doc_id)

            saved += 1

            if i % 50 == 0:
                print(f"  Сохранено: {saved}/{len(records)}")

        except Exception as e:
            print(f"[{i}] ОШИБКА: {e}")
            errors += 1

    # Итог
    print(f"\n{'='*55}")
    print(f"Результат:")
    if args.dry_run:
        print(f"  [DRY-RUN] Успешно разобрано: {saved}")
    else:
        print(f"  Сохранено в ES:    {saved}")
        if vector_repo:
            print(f"  Сохранено в Chroma: {saved}")
    print(f"  Пропущено:         {skipped}")
    if errors:
        print(f"  Ошибок:            {errors}")

    print(f"\nПо классам:")
    for cls, cnt in class_counts.most_common():
        print(f"  {cnt:4} | {cls}")

    if slot_counts:
        print(f"\nПо слотам:")
        for slot, cnt in slot_counts.most_common():
            print(f"  {cnt:4} | {slot}")


if __name__ == "__main__":
    main()
