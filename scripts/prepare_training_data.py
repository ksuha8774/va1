# scripts/prepare_training_data.py
"""
Извлечение текстов обращений из JSON-выгрузки Telegram-архива
и подготовка к разметке для обучающей выборки.

Формат входного файла:
  Список объектов с полями: ticket, message, replies
  Текст сообщения: "СОФТ/ИМЯ/ДАТА/ВРЕМЯ/НОМЕР[/ДОППОЛ]/ТЕКСТ ОБРАЩЕНИЯ"
  Текст обращения всегда после последнего метаданного поля.

Использование:
  python scripts/prepare_training_data.py --file tickets_tree.json
  python scripts/prepare_training_data.py --file tickets_tree.json --output my_output.json
"""
import os
import sys
import json
import re
import argparse

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

# Паттерны метаданных — части которые точно не являются текстом обращения
META_PATTERNS = [
    r'^\d{1,2}:\d{2}$',            # время: 09:12
    r'^\d{1,2}\.\d{2}(\.\d{4})?$', # дата: 29.08 или 29.08.2024
    r'^№?\s*\d{5,6}$',             # номер тикета: 32688 или № 32688
    r'^\+?7\d{10}$',               # телефон: +79001234567
    r'^[a-z_]{3,20}$',             # логин: tgasanova, nbelopotapova
    r'^(1с|1c|ут|ерп|erp|crm|wms|битрикс|бухгалтерия|зуп|упп|ртк)$', # софт
    r'^(роща|горка|[а-я]{3,15})$', # короткое место без пробелов
    r'^br$',                        # метка BR (срочность)
    r'^\d{2}\.\d{2}$',             # краткая дата
]

META_RE = [re.compile(p, re.IGNORECASE) for p in META_PATTERNS]


def get_raw_text(message: dict) -> str:
    """Извлекает сырой текст из объекта message."""
    text = message.get("text", "")
    if isinstance(text, list):
        text = "".join(
            p if isinstance(p, str) else p.get("text", "")
            for p in text
        )
    return text.strip()


def is_meta(part: str) -> bool:
    """Определяет является ли часть метаданными а не текстом обращения."""
    part = part.strip()
    if not part:
        return True
    if len(part) > 50:
        return False   # длинная часть — это точно текст
    if len(part.split()) > 5:
        return False   # много слов — это текст
    return any(p.match(part) for p in META_RE)


def extract_request_text(raw: str) -> str | None:
    """
    Извлекает текст обращения из строки формата:
    СОФТ/ИМЯ/ДАТА/ВРЕМЯ/НОМЕР[/ДОППОЛЯ]/ТЕКСТ ОБРАЩЕНИЯ

    Алгоритм:
    1. Ищем номер тикета (5+ цифр или № XXXXX) — текст после него
    2. Пропускаем оставшиеся метаданные (УТ, Роща и т.п.)
    3. Всё что осталось — текст обращения
    """
    raw = raw.strip()
    if not raw:
        return None

    # Убираем служебные сообщения
    service_markers = ["ЗАДАЧУ ЗАКРЫВАЕМ", "https://t.me/", "ЗАКРЫТО"]
    if any(m.lower() in raw.lower() for m in service_markers):
        return None

    # Стратегия 1: ищем № XXXXX
    m = re.search(r'№\s*(\d{4,6})\s*/?\s*(.*)', raw, re.DOTALL)
    if m:
        after_num = m.group(2).strip()
        return _skip_leading_meta(after_num)

    # Стратегия 2: ищем 5-значный номер тикета между слэшами
    m = re.search(r'/\s*(\d{5,6})\s*/\s*(.*)', raw, re.DOTALL)
    if m:
        after_num = m.group(2).strip()
        return _skip_leading_meta(after_num)

    # Стратегия 3: для коротких записей — последняя часть после /
    parts = [p.strip() for p in raw.split("/")]
    if len(parts) <= 10:
        # Идём с конца и берём первую не-мета часть
        for part in reversed(parts):
            if part and not is_meta(part) and len(part) > 10:
                return part.strip()

    return None


def _skip_leading_meta(text: str) -> str | None:
    """
    Пропускает ведущие метаданные после номера тикета.
    Например: 'УТ/Роща/ Отдел строительных материалов/ Данную надпись...'
    → 'Отдел строительных материалов/ Данную надпись...'  ← нет, слишком короткое
    → 'Данную надпись...'  ← да
    """
    if not text:
        return None

    parts = [p.strip() for p in text.split("/")]
    result_parts = []
    found_text   = False

    for part in parts:
        if found_text:
            result_parts.append(part)
        elif not is_meta(part) and len(part) > 10:
            found_text = True
            result_parts.append(part)

    if not result_parts:
        # Ничего не нашли — возвращаем текст целиком если он не пустой
        clean = text.strip()
        return clean if len(clean) > 10 else None

    return "/".join(result_parts).strip()


def clean_text(text: str) -> str:
    """Очищает текст от лишних пробелов и артефактов."""
    # Убираем упоминания канала передачи (вацап, телеграмм и т.п.)
    text = re.sub(r'\s*\(\s*(вацап|вацапп|whatsapp|телеграмм?|telegram)\s*\)',
                  '', text, flags=re.IGNORECASE)
    # Нормализуем пробелы
    text = re.sub(r'\s+', ' ', text)
    # Убираем ссылки
    text = re.sub(r'https?://\S+', '', text)
    return text.strip()


def main():
    parser = argparse.ArgumentParser(
        description="Подготовка обучающих данных из Telegram-архива тикетов"
    )
    parser.add_argument("--file",   required=True, help="Путь к tickets_tree.json")
    parser.add_argument("--output", default=None,  help="Путь к выходному файлу")
    parser.add_argument(
        "--min-length", type=int, default=10,
        help="Минимальная длина текста обращения (по умолчанию 10)"
    )
    args = parser.parse_args()

    output_path = args.output or os.path.join(
        PROJECT_ROOT, "runs", "extracted_tickets.json"
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # ── Загружаем данные ──────────────────────────────────────────────────────
    print(f"Загрузка: {args.file}")
    with open(args.file, encoding="utf-8") as f:
        data = json.load(f)
    print(f"Записей в файле: {len(data)}")

    # ── Обрабатываем ─────────────────────────────────────────────────────────
    extracted   = []
    skipped     = 0
    no_text     = 0

    for item in data:
        ticket  = item.get("ticket", {})
        message = item.get("message", {})

        # Пропускаем служебные сообщения
        if message.get("type") == "service":
            skipped += 1
            continue

        raw = get_raw_text(message)
        if not raw:
            no_text += 1
            continue

        request_text = extract_request_text(raw)
        if not request_text:
            skipped += 1
            continue

        request_text = clean_text(request_text)
        if len(request_text) < args.min_length:
            skipped += 1
            continue

        # Собираем запись
        record = {
            # Текст обращения — главное поле
            "request_text": request_text,

            # Метаданные из ticket-объекта
            "ticket_number": ticket.get("ticket_number"),
            "datetime":      ticket.get("datetime"),
            "person":        ticket.get("person"),
            "software":      ticket.get("software"),
            "config":        ticket.get("config"),
            "department":    ticket.get("department"),

            # Для обучающей выборки — класс нужно проставить вручную
            "Класс": "",
        }
        extracted.append(record)

    # ── Сохраняем ─────────────────────────────────────────────────────────────
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(extracted, f, ensure_ascii=False, indent=2)

    print(f"\nРезультат:")
    print(f"  Извлечено текстов: {len(extracted)}")
    print(f"  Пропущено:         {skipped}")
    print(f"  Без текста:        {no_text}")
    print(f"  Сохранено в:       {output_path}")

    # ── Примеры ───────────────────────────────────────────────────────────────
    print(f"\nПримеры извлечённых текстов:")
    for r in extracted[:10]:
        sw  = r.get("software") or "?"
        txt = r["request_text"]
        print(f"  [{sw}] {txt[:80]}{'...' if len(txt)>80 else ''}")

    print(f"""
Следующий шаг — разметка классов:
  1. Открой {output_path}
  2. Для каждой записи заполни поле "Класс" одним из известных классов системы
  3. Добавь размеченные записи в data/tikety_train.json
  4. Переобучи классификатор через вкладку "Обучение моделей"
""")


if __name__ == "__main__":
    main()
