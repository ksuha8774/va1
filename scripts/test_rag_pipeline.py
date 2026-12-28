# scripts/test_rag_pipeline.py
"""
Тестовый скрипт RAG pipeline с изолированной временной базой Chroma.

Создаёт отдельную базу в temp-папке, наполняет её тестовыми тикетами,
индексирует сущности и прогоняет несколько запросов через полный pipeline:
  kNN классификация → CrossEncoder извлечение слотов → вывод результата.

База НЕ связана с ES и удаляется после теста (или сохраняется с --keep).

Использование:
  python scripts/test_rag_pipeline.py
  python scripts/test_rag_pipeline.py --model models/cross_encoder
  python scripts/test_rag_pipeline.py --keep   # не удалять базу после теста
"""
import os
import sys
import shutil
import tempfile

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

from domain.entities import (
    ProcessedTicket, Category, SlotValue, SlotDescription, Entity, ALL_SLOTS
)
from config import cfg
from infrastructure.storage_schema import CROSS_ENCODER_MODEL_NAME
from infrastructure.schema_repository import InMemorySchemaRepository


# ── Тестовые тикеты ───────────────────────────────────────────────────────────
# Охватывают несколько разных классов — для проверки kNN голосования

def make_ticket(text, class_name, slots_raw):
    """Создаёт ProcessedTicket из сырых данных."""
    cat   = Category(name=class_name)
    slots = []
    for entity_name, value in slots_raw:
        ent = Entity(name=entity_name)
        sd  = SlotDescription(entity=ent)
        slots.append(SlotValue(
            text_value=value, raw_text=value, description=sd, score=1.0
        ))
    return ProcessedTicket(
        ticket_text=text,
        class_confidence=1.0,
        universal_slots=[],
        specific_slots=slots,
        category=cat,
    )


TEST_TICKETS = [
    # Класс: Документ не проводится из-за системного контроля (5 тикетов)
    make_ticket(
        "не могу провести накладную, выдаёт ошибку системного контроля",
        "Документ не проводится из-за системного контроля",
        [("ACTION", "провести"), ("DOCUMENT", "накладная"), ("CONTROL_TYPE", "системный контроль")]
    ),
    make_ticket(
        "счет-фактура не проводится, ругается на контроль остатков",
        "Документ не проводится из-за системного контроля",
        [("ACTION", "провести"), ("DOCUMENT", "счет-фактура"), ("CONTROL_TYPE", "контроль остатков")]
    ),
    make_ticket(
        "при проведении акта выдаёт сообщение о системном контроле",
        "Документ не проводится из-за системного контроля",
        [("ACTION", "провести"), ("DOCUMENT", "акт"), ("CONTROL_TYPE", "системный контроль")]
    ),
    make_ticket(
        "накладная завернулась из-за контроля по заказу, срочно",
        "Документ не проводится из-за системного контроля",
        [("ACTION", "провести"), ("DOCUMENT", "накладная"), ("CONTROL_TYPE", "контроль по заказу")]
    ),
    make_ticket(
        "ошибка при проведении договора — системный контроль не пускает",
        "Документ не проводится из-за системного контроля",
        [("ACTION", "провести"), ("DOCUMENT", "договор"), ("CONTROL_TYPE", "системный контроль")]
    ),

    # Класс: Документы за прошлые периоды не проводятся (5 тикетов)
    make_ticket(
        "не могу провести документ за январь, период закрыт",
        "Документы за прошлые периоды не проводятся",
        [("ACTION", "провести"), ("DOCUMENT", "накладная"), ("PERIOD", "январь")]
    ),
    make_ticket(
        "накладная за прошлый период не проходит, что делать",
        "Документы за прошлые периоды не проводятся",
        [("ACTION", "провести"), ("DOCUMENT", "накладная"), ("PERIOD", "прошлый период")]
    ),
    make_ticket(
        "попытка провести счет-фактуру за декабрь — период недоступен",
        "Документы за прошлые периоды не проводятся",
        [("ACTION", "провести"), ("DOCUMENT", "счет-фактура"), ("PERIOD", "декабрь")]
    ),
    make_ticket(
        "документы за март не проводятся, закрытый период",
        "Документы за прошлые периоды не проводятся",
        [("ACTION", "провести"), ("PERIOD", "март")]
    ),
    make_ticket(
        "прошлый год заблокирован, акт не проходит",
        "Документы за прошлые периоды не проводятся",
        [("ACTION", "провести"), ("DOCUMENT", "акт"), ("PERIOD", "прошлый период")]
    ),

    # Класс: Не записывается после изменения реквизита (4 тикета)
    make_ticket(
        "изменил ИНН контрагента — документ не сохраняется",
        "Не записывается после изменения реквизита",
        [("ACTION", "записать"), ("REQUISITE", "ИНН")]
    ),
    make_ticket(
        "после правки адреса запись не проходит, выдаёт ошибку",
        "Не записывается после изменения реквизита",
        [("ACTION", "записать"), ("REQUISITE", "адрес")]
    ),
    make_ticket(
        "не могу записать документ после изменения КПП",
        "Не записывается после изменения реквизита",
        [("ACTION", "записать"), ("REQUISITE", "КПП")]
    ),
    make_ticket(
        "система не даёт сохранить после редактирования реквизита",
        "Не записывается после изменения реквизита",
        [("ACTION", "записать")]
    ),

    # Класс: В отчете данные задваиваются или некорректны (4 тикета)
    make_ticket(
        "в отчёте по продажам строки задваиваются",
        "В отчете данные задваиваются или некорректны",
        [("REPORT_OBJECT", "отчёт по продажам"), ("DUPLICATE_OBJECT", "дублируются строки")]
    ),
    make_ticket(
        "оборотно-сальдовая ведомость показывает дубли за январь",
        "В отчете данные задваиваются или некорректны",
        [("REPORT_OBJECT", "ОСВ"), ("DUPLICATE_OBJECT", "дублируются строки"), ("PERIOD", "январь")]
    ),
    make_ticket(
        "в анализе субконто данные некорректны, одни и те же строки дважды",
        "В отчете данные задваиваются или некорректны",
        [("REPORT_OBJECT", "анализ субконто"), ("DUPLICATE_OBJECT", "дублируются строки")]
    ),
    make_ticket(
        "отчёт задваивает записи, невозможно работать",
        "В отчете данные задваиваются или некорректны",
        [("DUPLICATE_OBJECT", "дублируются строки")]
    ),

    # Класс: Контроль по заказу блокирует проведение поступления (3 тикета)
    make_ticket(
        "поступление товаров не проводится из-за контроля по заказу",
        "Контроль по заказу блокирует проведение поступления",
        [("CONTROL_TYPE", "контроль по заказу"), ("DOCUMENT_TARGET", "поступление")]
    ),
    make_ticket(
        "при проведении поступления ссылается на заказ, блокирует",
        "Контроль по заказу блокирует проведение поступления",
        [("CONTROL_TYPE", "контроль по заказу"), ("DOCUMENT_TARGET", "поступление")]
    ),
    make_ticket(
        "поступление заблокировано контролем, заказ не найден",
        "Контроль по заказу блокирует проведение поступления",
        [("CONTROL_TYPE", "контроль по заказу"), ("DOCUMENT_TARGET", "поступление"), ("ORDER_REF", "заказ")]
    ),
]

# ── Тестовые запросы ──────────────────────────────────────────────────────────

TEST_QUERIES = [
    {
        "text":     "не могу провести счет-фактуру, системный контроль блокирует",
        "expected": "Документ не проводится из-за системного контроля",
    },
    {
        "text":     "документ за февраль не проходит, период закрыт",
        "expected": "Документы за прошлые периоды не проводятся",
    },
    {
        "text":     "после правки реквизита КПП документ не записывается",
        "expected": "Не записывается после изменения реквизита",
    },
    {
        "text":     "в отчёте одни и те же строки появляются дважды",
        "expected": "В отчете данные задваиваются или некорректны",
    },
    {
        "text":     "поступление не проводится, блокирует контроль по заказу",
        "expected": "Контроль по заказу блокирует проведение поступления",
    },
]


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Тест RAG pipeline с изолированной Chroma DB")
    parser.add_argument(
        "--model",
        type=str,
        default=str(cfg.CROSS_ENCODER_DIR),
        help="Путь к дообученной CrossEncoder модели."
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        help="Не удалять временную базу Chroma после теста."
    )
    args = parser.parse_args()

    model_path = args.model if os.path.isdir(args.model) else CROSS_ENCODER_MODEL_NAME

    # ── Создаём временную папку для изолированной Chroma ─────────────────────
    chroma_dir = tempfile.mkdtemp(prefix="chroma_rag_test_")
    print(f"\n{'='*55}")
    print(f"RAG Pipeline Test")
    print(f"  Chroma DB:  {chroma_dir}")
    print(f"  CrossEncoder: {model_path}")
    print(f"{'='*55}\n")

    try:
        # ── Инициализация компонентов ─────────────────────────────────────────
        print("[1/4] Инициализация компонентов...")
        from infrastructure.vector_repository import ChromaVectorRepository
        from infrastructure.cross_encoder_ranker import CrossEncoderRanker
        from application.use_cases import AnalyzeTicketRagUseCase

        vector_repo = ChromaVectorRepository(persist_directory=chroma_dir)
        ranker      = CrossEncoderRanker(model_dir=model_path)
        schema      = InMemorySchemaRepository()
        use_case    = AnalyzeTicketRagUseCase(
            vector_repo=vector_repo,
            ranker=ranker,
            schema=schema,
        )
        print("  OK")

        # ── Наполняем базу тестовыми тикетами ────────────────────────────────
        print(f"\n[2/4] Индексируем {len(TEST_TICKETS)} тестовых тикетов...")
        for i, ticket in enumerate(TEST_TICKETS):
            doc_id = f"test_{i:03d}"
            vector_repo.add(ticket, doc_id=doc_id)
        print(f"  Тикетов в Chroma: {vector_repo.count()}")

        # ── Индексируем сущности домена ───────────────────────────────────────
        print(f"\n[3/4] Индексируем сущности домена ({len(ALL_SLOTS)} сущностей)...")
        entities  = [sd.entity for sd in ALL_SLOTS]
        n_indexed = vector_repo.index_entities(entities)
        print(f"  Значений EntityValue проиндексировано: {n_indexed}")

        # ── Прогоняем тестовые запросы ────────────────────────────────────────
        print(f"\n[4/4] Тестируем {len(TEST_QUERIES)} запросов...")
        print("=" * 55)

        correct = 0
        for i, q in enumerate(TEST_QUERIES, 1):
            print(f"\nЗапрос {i}: {q['text']!r}")
            print(f"  Ожидается: {q['expected']}")

            result = use_case.execute(q["text"])

            class_ok = result.category.name == q["expected"]
            status   = "✓" if class_ok else "✗"
            correct += int(class_ok)

            print(f"  {status} Получено:  {result.category.name} (conf={result.class_confidence:.2f})")

            if result.specific_slots:
                print(f"  Слоты:")
                for sv in result.specific_slots:
                    print(f"    [{sv.description.entity.name}] {sv.text_value!r} (score={sv.score:.3f})")
            else:
                print(f"  Слоты: не извлечены")

        print(f"\n{'='*55}")
        print(f"Классификация: {correct}/{len(TEST_QUERIES)} верно")

        if correct == len(TEST_QUERIES):
            print("Все запросы классифицированы верно ✓")
        else:
            print(f"Ошибок: {len(TEST_QUERIES) - correct}")

    finally:
        # ── Удаляем временную базу ────────────────────────────────────────────
        if args.keep:
            print(f"\nБаза сохранена: {chroma_dir}")
        else:
            shutil.rmtree(chroma_dir, ignore_errors=True)
            print(f"\nВременная база удалена.")

    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()
