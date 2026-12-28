# scripts/annotate_tickets.py
"""
Автоматическая разметка тикетов для обучающей выборки.

Шаг 1: Классификация через LLM
  - Уверенность >= 70%  → класс принят автоматически
  - Уверенность < 70%   → помечается для ручной проверки (needs_review=true)

Шаг 2: BIO-разметка слотов через словарь EntityValue + rapidfuzz
  - Для каждого токена проверяется совпадение с известными значениями
  - Совпадение по синонимам через нечёткий поиск

Шаг 3: Сохранение в формат ner_specific_tickets.json
  - Готово для добавления в обучающую выборку и переобучения NER

Использование:
  python scripts/annotate_tickets.py --file runs/extracted_tickets.json
"""
import os
import sys
import json
import re
import argparse

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

from config import cfg


# ── BIO-тэггер ────────────────────────────────────────────────────────────────

def simple_tokenize(text: str) -> list:
    """Простая токенизация по пробелам с сохранением пунктуации."""
    # Разбиваем по пробелам, знаки препинания оставляем при токенах
    tokens = []
    for part in text.split():
        # Отделяем знаки препинания в конце
        match = re.match(r'^(.*?)([,.!?;:)]+)$', part)
        if match and match.group(1):
            tokens.append(match.group(1))
            tokens.append(match.group(2))
        else:
            tokens.append(part)
    return [t for t in tokens if t]


def find_span(tokens: list, phrase: str) -> list:
    """
    Ищет phrase в списке токенов (нечёткий поиск).
    Возвращает список индексов токенов которые соответствуют фразе.
    """
    phrase_tokens = phrase.lower().split()
    n = len(phrase_tokens)
    if n == 0:
        return []

    for start in range(len(tokens) - n + 1):
        window = [t.lower().strip('.,!?;:') for t in tokens[start:start + n]]
        # Точное совпадение
        if window == phrase_tokens:
            return list(range(start, start + n))
        # Нечёткое совпадение через rapidfuzz
        try:
            from rapidfuzz import fuzz
            score = fuzz.ratio(' '.join(window), ' '.join(phrase_tokens))
            if score >= 85:
                return list(range(start, start + n))
        except ImportError:
            pass
    return []


def bio_tag(tokens: list, all_slots, active_entity_names: list) -> list:
    """
    Строит BIO-разметку для списка токенов.
    Проверяет каждую сущность из active_entity_names.
    """
    labels = ['O'] * len(tokens)

    for sd in all_slots:
        entity = sd.entity
        if entity.name not in active_entity_names:
            continue

        for ev in entity.values:
            # Собираем все варианты значения — само значение и синонимы
            variants = [ev.value] + ev.synonyms
            code     = ev.entity_code.code if ev.entity_code.code else ""
            bio_label = f"B-{entity.name}" + (f"_{code}" if code else "")
            bio_inside = f"I-{entity.name}" + (f"_{code}" if code else "")

            for variant in variants:
                if not variant.strip():
                    continue
                indices = find_span(tokens, variant)
                if indices:
                    # Проверяем что эти позиции ещё не заняты
                    if all(labels[i] == 'O' for i in indices):
                        labels[indices[0]] = bio_label
                        for i in indices[1:]:
                            labels[i] = bio_inside

    return labels


def get_active_slots_for_class(class_name: str, schema) -> list:
    """Возвращает список имён сущностей для данного класса из схемы."""
    frame = schema.get_frame(class_name)
    if frame:
        return [s.entity.name for s in frame.slots]
    # Если класс не в схеме — берём базовый набор
    return ["ACTION", "DOCUMENT", "PERIOD", "ERROR_TYPE", "ERROR_MSG"]


def main():
    parser = argparse.ArgumentParser(
        description="Автоматическая разметка тикетов для обучающей выборки"
    )
    parser.add_argument(
        "--file", required=True,
        help="Путь к JSON-файлу с извлечёнными тикетами (extracted_tickets.json)"
    )
    parser.add_argument(
        "--output", default=None,
        help="Путь к выходному файлу. По умолчанию: runs/annotated_tickets.json"
    )
    args = parser.parse_args()

    output_path = args.output or os.path.join(
        PROJECT_ROOT, "runs", "annotated_tickets.json"
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # ── Загружаем тикеты ──────────────────────────────────────────────────────
    print(f"Загрузка: {args.file}")
    with open(args.file, encoding="utf-8") as f:
        tickets = json.load(f)
    print(f"Тикетов: {len(tickets)}")

    # ── Инициализация системы ─────────────────────────────────────────────────
    print("\nИнициализация системы...")

    from pipeline.enrichers import SynonymEnricher, DescriptionEnricher
    from infrastructure.schema_repository import InMemorySchemaRepository
    from infrastructure.system_factory import schema_slots

    GEN_DIR           = os.path.join(PROJECT_ROOT, "tools", "data_generation")
    SYNONYMS_PATH     = os.path.join(GEN_DIR, "synonyms.json")
    DESCRIPTIONS_PATH = os.path.join(GEN_DIR, "slot_descriptions.json")

    schema = InMemorySchemaRepository()
    slots = schema_slots(schema)
    all_entities = [slot.entity for slot in slots]
    if all_entities:
        SynonymEnricher(SYNONYMS_PATH).enrich_all(all_entities)
        DescriptionEnricher(DESCRIPTIONS_PATH).enrich_all(all_entities)

    class_names = [f.category.name for f in schema.get_schema().values()]

    print("Инициализация LLM-классификатора...")
    from infrastructure.ml.llm_adapters import LLMAnalyzer
    llm = LLMAnalyzer.from_config()
    print("[OK] LLM готова")

    # ── Обрабатываем тикеты ───────────────────────────────────────────────────
    print(f"\nОбработка {len(tickets)} тикетов через LLM...")
    print("-" * 60)

    annotated          = []
    auto_classified    = 0
    needs_review       = 0
    errors             = 0

    # Стартовый ID
    start_id = 1

    for i, ticket in enumerate(tickets, 1):
        text = ticket.get("request_text", "").strip()
        if not text:
            continue

        try:
            # ── Классификация через LLM ───────────────────────────────────────
            result     = llm.analyze(
                text             = text,
                class_names      = class_names,
                slot_descriptions = [],   # слоты извлекаем отдельно через bio_tag
            )
            class_name = result["class"]
            confidence = float(result["confidence"])

            # LLM уверенность < 0.7 — помечаем на проверку
            needs_manual = confidence < 0.7

            # ── BIO-разметка слотов ───────────────────────────────────────────
            tokens = simple_tokenize(text)
            active_slots = get_active_slots_for_class(class_name, schema)
            labels = bio_tag(tokens, slots, active_slots)

            # ── Формируем запись ──────────────────────────────────────────────
            record_id = f"T{start_id + i:04d}"
            record = {
                "id":           record_id,
                "software":     ticket.get("software") or "1С",
                "class":        class_name,
                "confidence":   round(confidence, 4),
                "needs_review": needs_manual,
                "active_slots": active_slots,
                "text":         text,
                "tokens":       tokens,
                "labels":       labels,
                "ner_tags":     [[t, l] for t, l in zip(tokens, labels)],
                # Метаданные из исходного тикета
                "source": {
                    "ticket_number": ticket.get("ticket_number"),
                    "datetime":      ticket.get("datetime"),
                    "person":        ticket.get("person"),
                    "department":    ticket.get("department"),
                }
            }
            annotated.append(record)

            if needs_manual:
                needs_review += 1
                status = f"⚠ {confidence:.0%}"
            else:
                auto_classified += 1
                status = f"✓ {confidence:.0%}"

            # Показываем найденные слоты
            found_slots = [
                f"{l.lstrip('BI-').split('_')[0]}={t}"
                for t, l in zip(tokens, labels) if l != 'O' and l.startswith('B-')
            ]
            slots_str = ", ".join(found_slots[:3]) or "—"

            print(f"[{i}/{len(tickets)}] {status} {class_name[:40]}")
            print(f"         Текст: {text[:60]}{'...' if len(text)>60 else ''}")
            print(f"         Слоты: {slots_str}")

        except Exception as e:
            print(f"[{i}/{len(tickets)}] ОШИБКА: {e}")
            errors += 1

    # ── Сохраняем результат ───────────────────────────────────────────────────
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(annotated, f, ensure_ascii=False, indent=2)

    # ── Итог ──────────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Результат:")
    print(f"  Всего обработано:        {len(annotated)}")
    print(f"  Авто-размечено (>=70%):  {auto_classified}")
    print(f"  Требуют проверки (<70%): {needs_review}")
    if errors:
        print(f"  Ошибок:                  {errors}")
    print(f"  Сохранено в:             {output_path}")
    print(f"\nЗаписи с needs_review=true нужно проверить вручную:")
    print(f"  Открой {output_path}")
    print(f"  Найди записи где needs_review=true")
    print(f"  Исправь поле class и проверь labels")


if __name__ == "__main__":
    main()
