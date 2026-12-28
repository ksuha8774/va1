# tools/data_generation/infrastructure/json_descriptions_repository.py
import json
from pathlib import Path
from typing import List
from tools.data_generation.application.interfaces import IDescriptionsRepository
from framework_domain.entity_types import SlotDescriptionRecord, InstructionDescription


class JsonDescriptionsRepository(IDescriptionsRepository):
    def __init__(self, path: Path):
        self.path = path

    def load(self) -> List[SlotDescriptionRecord]:
        if not self.path.exists():
            return []
        with open(self.path, encoding="utf-8") as f:
            data = json.load(f)
        records = []
        for r in data:
            if not isinstance(r, dict) or "slot_name" not in r or "descriptions" not in r:
                continue
            descriptions = []
            for i, d in enumerate(r["descriptions"]):
                if isinstance(d, dict) and "description" in d:
                    # Новый формат: {"description": "...", "priority": 1}
                    descriptions.append(InstructionDescription(
                        description=d["description"],
                        priority=d.get("priority", i + 1),
                    ))
                elif isinstance(d, str):
                    # Старый формат: просто строка — конвертируем на лету
                    descriptions.append(InstructionDescription(
                        description=d,
                        priority=i + 1,
                    ))
            records.append(SlotDescriptionRecord(
                slot_name=r["slot_name"],
                descriptions=descriptions,
            ))
        return records

    def save(self, records: List[SlotDescriptionRecord]) -> None:
        data = [
            {
                "slot_name": r.slot_name,
                "descriptions": [
                    {"description": d.description, "priority": d.priority}
                    for d in r.descriptions
                ],
            }
            for r in records
        ]
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
