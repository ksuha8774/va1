# tools/data_generation/infrastructure/json_cross_encoder_repository.py
import json
import os
from typing import List, Dict

from tools.data_generation.application.interfaces import ICrossEncoderDatasetRepository


class JsonCrossEncoderRepository(ICrossEncoderDatasetRepository):
    """
    Хранит датасет CrossEncoder в JSON-файле.

    Каждая запись:
    {
        "query":       "текст тикета",
        "candidate":   "display_text кандидата (value + synonyms)",
        "entity_name": "DOCUMENT",
        "label":       1   # 1 = подходит, 0 = не подходит
    }
    """

    def __init__(self, path: str = "runs/cross_encoder_dataset.json"):
        self.path = path

    def load(self) -> List[Dict]:
        if not os.path.exists(self.path):
            return []
        with open(self.path, encoding="utf-8") as f:
            return json.load(f)

    def save(self, records: List[Dict]) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
