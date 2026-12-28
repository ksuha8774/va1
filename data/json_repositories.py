# infrastructure/data/json_repositories.py
import json
from typing import List, Dict, Any, Tuple
from application.interfaces import IClassificationDatasetRepository, INerDatasetRepository


class JsonClassificationRepository(IClassificationDatasetRepository):
    """
    Читает датасет для классификатора.
    Поддерживает два формата:
      - сгенерированный: {"text": "...", "class": "..."}
      - старый ручной:   {"Текстовое описание проблемы": "...", "Класс": "..."}
    """
    def __init__(self, file_path: str):
        self.file_path = file_path

    def load_data(self) -> Tuple[List[str], List[str]]:
        with open(self.file_path, "r", encoding="utf-8") as f:
            tickets = json.load(f)

        texts, labels = [], []
        for t in tickets:
            if "text" in t and "class" in t:
                # Формат dataset.json (генератор)
                texts.append(t["text"])
                labels.append(t["class"])
            elif "Текстовое описание проблемы" in t and "Класс" in t:
                # Старый ручной формат
                texts.append(t["Текстовое описание проблемы"])
                labels.append(t["Класс"])
            else:
                print(f"[JsonClassificationRepository] Пропуск неизвестной записи: {list(t.keys())}")

        print(f"[JsonClassificationRepository] Загружено {len(texts)} записей из {self.file_path}")
        return texts, labels


class JsonNerRepository(INerDatasetRepository):
    """
    Читает датасет для NER.
    Ожидает записи вида: {"text": "...", "tokens": [...], "labels": [...]}
    """
    def __init__(self, file_path: str):
        self.file_path = file_path

    def load_data(self) -> List[Dict[str, Any]]:
        with open(self.file_path, encoding="utf-8") as f:
            return json.load(f)
