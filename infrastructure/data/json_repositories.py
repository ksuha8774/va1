# infrastructure/data/json_repositories.py
import json
from typing import List, Dict, Any, Tuple
from application.interfaces import IClassificationDatasetRepository, INerDatasetRepository
from application.training_data import classification_rows


class JsonClassificationRepository(IClassificationDatasetRepository):
    """
    Читает датасет для классификатора.
    Поддерживает два формата:
      - сгенерированный: {"text": "...", "class": "..."}
      - старый ручной:   {"Текстовое описание проблемы": "...", "Класс": "..."}
    """
    def __init__(self, file_path: str):
        self.file_path = file_path

    def load_rows(self):
        with open(self.file_path, encoding="utf-8-sig") as f:
            return classification_rows(json.load(f))

    def load_data(self) -> Tuple[List[str], List[str]]:
        rows = self.load_rows()
        return [row["text"] for row in rows], [row["class"] for row in rows]


class JsonNerRepository(INerDatasetRepository):
    """
    Читает датасет для NER.
    Ожидает записи вида: {"text": "...", "tokens": [...], "labels": [...]}
    """
    def __init__(self, file_path: str, entity: str = None, *, strict_entity=False):
        self.file_path = file_path
        self.entity = entity
        self.strict_entity = strict_entity

    def load_data(self) -> List[Dict[str, Any]]:
        with open(self.file_path, encoding="utf-8-sig") as f:
            rows = json.load(f)
        return self.parse_rows(rows)

    def parse_rows(self, rows):
        from framework_domain.entity_types import SlotAnnotation
        from tools.data_generation.domain.bio_tagger import BioTagger

        if not isinstance(rows, list) or not rows:
            raise ValueError("Для NER нужен непустой список записей")
        records = []
        for index, row in enumerate(rows, 1):
            if not isinstance(row, dict):
                raise ValueError(f"Запись {index}: нужен объект с разметкой")
            if "tokens" in row and "labels" in row:
                if not isinstance(row["tokens"], list) or not isinstance(row["labels"], list):
                    raise ValueError(f"Запись {index}: tokens и labels должны быть списками")
                annotation = SlotAnnotation(row["tokens"], row["labels"])
            elif "entities" in row and "text" in row:
                # Старый формат читается адаптером; отдельный процесс конвертации не нужен.
                if not isinstance(row["entities"], dict) or not isinstance(row["text"], str):
                    raise ValueError(f"Запись {index}: ожидались текст и словарь сущностей")
                if self.strict_entity and self.entity not in row["entities"]:
                    raise ValueError(f"Запись {index}: отсутствие {self.entity} не подтверждено")
                slots = {name: values for name, values in row["entities"].items()
                         if self.entity is None or name == self.entity}
                pairs = [(name, value) for name, values in slots.items()
                         for value in (values if isinstance(values, list) else [values])]
                tagger = BioTagger(use_codes=False)
                merged = None
                for name, value in pairs:
                    tagged = tagger.tag(row["text"], {name: value})
                    if not any(label != "O" for label in tagged.labels):
                        raise ValueError(f"Запись {index}: значение {name} не найдено по границам токенов")
                    if merged is None:
                        merged = SlotAnnotation(tagged.tokens, ["O"] * len(tagged.tokens))
                    for i, label in enumerate(tagged.labels):
                        if label != "O":
                            if merged.labels[i] not in {"O", label}:
                                raise ValueError(f"Запись {index}: разметка сущностей пересекается")
                            merged.labels[i] = label
                annotation = merged or tagger.tag(row["text"], {})
            else:
                raise ValueError(f"Запись {index}: нужны tokens/labels либо text/entities")
            labels = annotation.labels
            if self.entity and not self.strict_entity:
                if any(not isinstance(label, str) for label in labels):
                    raise ValueError(f"Запись {index}: BIO-метки должны быть строками")
                labels = [label if label == "O" or label[2:] == self.entity
                          or label[2:].startswith(self.entity + "_") else "O" for label in labels]
            records.append({**row, "tokens": annotation.tokens, "labels": labels})
        return records
