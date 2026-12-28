# tools/export_config.py
"""
Экспорт конфигурации системы в JSON-файлы.

Создаёт два файла:
  categories.json   — классы обращений с фразами-примерами
  slots_config.json — слоты с их возможными значениями и синонимами
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from infrastructure.schema_repository import InMemorySchemaRepository
from infrastructure.system_factory import schema_slots

BASE_DIR = Path(__file__).parent


def export_categories(output_path: Path) -> None:
    """
    Формат:
    [
      {
        "name": "Документ не проводится из-за системного контроля",
        "phrases": ["Не могу провести накладную...", "При отклонении заказа..."]
      },
      ...
    ]
    """
    result = []
    for frame in InMemorySchemaRepository().get_schema().values():
        cat = frame.category
        if cat:
            result.append({
                "name":    cat.name,
                "phrases": cat.phrases,
            })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"[export] categories.json — {len(result)} категорий → {output_path}")


def export_slots_config(output_path: Path) -> None:
    """
    Формат:
    [
      {
        "name": "DOCUMENT",
        "description": "первая метка GLiNER",
        "values": [{"value": "счет-фактура", "synonyms": [...]}]
      },
      ...
    ]
    """
    entities = sorted(
        [slot.entity for slot in schema_slots(InMemorySchemaRepository())],
        key=lambda e: e.name,
    )

    result = []
    for entity in entities:
        desc = entity.description[0].description if entity.description else ""
        values = [
            {"value": ev.value, "synonyms": ev.synonyms}
            for ev in entity.values
        ]
        result.append({
            "name":        entity.name,
            "description": desc,
            "values":      values,
        })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"[export] slots_config.json — {len(result)} слотов → {output_path}")


if __name__ == "__main__":
    out_dir = BASE_DIR / "export"
    out_dir.mkdir(exist_ok=True)

    export_categories(out_dir / "categories.json")
    export_slots_config(out_dir / "slots_config.json")

    print("[export] Готово.")
