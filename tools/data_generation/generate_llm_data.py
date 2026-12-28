# tools/data_generation/generate_llm_data.py
import json
import re
import os
from pathlib import Path
from openai import OpenAI

# ==========================================
# КОНФИГУРАЦИЯ
# ==========================================

LLM_MODEL         = "llama-3.3-70b-versatile"
TICKETS_PER_RUN   = 5
TOTAL_TO_GENERATE = 50

BASE_DIR         = Path(__file__).parent
SLOT_DICT_PATH   = BASE_DIR / "slot_dictionary.json"
LABEL_MAP_PATH   = BASE_DIR / "label_map.json"
OUT_PATH         = BASE_DIR / "dataset.json"

SYSTEM_PROMPT = """\
Ты — генератор обучающих данных для системы поддержки 1С/CRM/WMS.
Пиши от лица сотрудника (бухгалтер, кладовщик, менеджер) — разговорный стиль,
1-3 предложения. В каждом тикете упоминай 2–4 слота из справочника.

Формат ответа — строго JSON-массив:
[
  {
    "text":  "текст тикета",
    "class": "точное название класса из списка",
    "slots": { "ИМЯ_СЛОТА": "значение как в тексте" }
  }
]
Никакого лишнего текста — только JSON.
"""


# ==========================================
# BIO-РАЗМЕТЧИК
# ==========================================

def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)


def to_bio(text: str, slots: dict) -> dict:
    """Преобразует текст и найденные слоты в BIO-разметку."""
    tokens = _tokenize(text)
    labels = ["O"] * len(tokens)

    # Длинные значения обрабатываем первыми, чтобы не перекрывались
    for slot_name, slot_value in sorted(slots.items(), key=lambda x: -len(x[1])):
        sv_tokens = _tokenize(str(slot_value))
        n = len(sv_tokens)
        for i in range(len(tokens) - n + 1):
            if (
                [t.lower() for t in tokens[i:i+n]] == [t.lower() for t in sv_tokens]
                and all(labels[i+j] == "O" for j in range(n))
            ):
                labels[i] = f"B-{slot_name}"
                for j in range(1, n):
                    labels[i+j] = f"I-{slot_name}"
                break

    return {"tokens": tokens, "labels": labels}


# ==========================================
# ГЕНЕРАТОР ДАТАСЕТА
# ==========================================

class DatasetGenerator:
    """
    Генерирует обучающие тикеты через LLM и сохраняет их
    в едином формате (text + class + BIO-разметка).
    """

    def __init__(
        self,
        slot_dict: dict,
        classes: list[str],
        api_key: str,
        base_url: str = "https://api.groq.com/openai/v1",
        model: str = LLM_MODEL,
    ):
        self.slot_dict = slot_dict
        self.classes   = classes
        self.model     = model
        self.client    = OpenAI(api_key=api_key, base_url=base_url, timeout=60.0)

    # ---------- промпт ----------

    def _build_prompt(self, n: int) -> str:
        classes_str = "\n".join(f"- {c}" for c in self.classes)
        slots_str   = "\n".join(
            f"- {k} ({v['desc']}): {', '.join(v['values'][:5])}"
            for k, v in self.slot_dict.items()
        )
        return (
            f"Сгенерируй {n} тикетов, равномерно распределённых по классам.\n\n"
            f"Классы:\n{classes_str}\n\n"
            f"Слоты:\n{slots_str}"
        )

    # ---------- вызов LLM ----------

    def _call_llm(self, n: int) -> list[dict]:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": self._build_prompt(n)},
            ],
            temperature=0.85,
        )
        raw = resp.choices[0].message.content.strip()
        try:
            data = json.loads(raw)
            if isinstance(data, list):
                return data
            if isinstance(data, dict):
                return next(iter(data.values())) if data else []
        except json.JSONDecodeError:
            print("Ошибка парсинга JSON от модели:", raw[:200])
        return []

    # ---------- валидация ----------

    def _validate(self, item: dict) -> bool:
        return (
            "text" in item
            and "class" in item
            and item["class"] in self.classes
        )

    # ---------- основной метод ----------

    def generate(
        self,
        total: int         = TOTAL_TO_GENERATE,
        batch_size: int    = TICKETS_PER_RUN,
        out_path: Path     = OUT_PATH,
    ) -> list[dict]:
        """
        Генерирует `total` тикетов партиями по `batch_size`.
        Дополняет существующий датасет по пути `out_path`.
        """
        print(f"🚀 Цель: {total} тикетов.")
        new_records: list[dict] = []

        while len(new_records) < total:
            remaining = total - len(new_records)
            batch     = min(batch_size, remaining)
            print(f"⏳ Генерируем партию {batch} шт. (осталось {remaining})...")

            try:
                raw = self._call_llm(batch)
            except Exception as e:
                print(f"⚠️ Ошибка API: {e}. Повтор...")
                continue

            if not raw:
                print("⚠️ Модель вернула пустой результат. Повтор...")
                continue

            for item in raw:
                if not self._validate(item):
                    continue
                bio = to_bio(item["text"], item.get("slots", {}))
                new_records.append({
                    "text":   item["text"],
                    "class":  item["class"],
                    "tokens": bio["tokens"],
                    "labels": bio["labels"],
                })

            print(f"✅ Получено в этой партии: {len(raw)} шт. Итого: {len(new_records)}")

        # Дополняем существующий датасет
        existing = []
        if out_path.exists():
            with open(out_path, encoding="utf-8") as f:
                existing = json.load(f)

        combined = existing + new_records
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(combined, f, ensure_ascii=False, indent=2)

        print(f"🎉 Добавлено {len(new_records)} записей. Всего в файле: {len(combined)}")
        return new_records


# ==========================================
# ТОЧКА ВХОДА
# ==========================================

def main():
    # API-ключ из переменной окружения — никогда не хардкодить в коде
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "Переменная окружения GROQ_API_KEY не задана.\n"
            "Запусти: set GROQ_API_KEY=gsk_... (Windows) или export GROQ_API_KEY=gsk_... (Linux/Mac)"
        )

    with open(SLOT_DICT_PATH, encoding="utf-8") as f:
        slot_dict = json.load(f)
    with open(LABEL_MAP_PATH, encoding="utf-8") as f:
        label_map = json.load(f)

    classes = list(label_map.values())

    generator = DatasetGenerator(
        slot_dict=slot_dict,
        classes=classes,
        api_key=api_key,
    )
    generator.generate(total=TOTAL_TO_GENERATE, batch_size=TICKETS_PER_RUN)


if __name__ == "__main__":
    main()