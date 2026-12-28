# tools/data_generation/infrastructure/json_repository.py
import json
from pathlib import Path
from typing import List
from tools.data_generation.application.interfaces import IDatasetRepository, ISynonymsRepository
from typing import Dict
from framework_domain.entity_types import DataRecord, SlotAnnotation


class JsonDatasetRepository(IDatasetRepository):
    """
    Сохраняет датасет в файлы:
    - dataset.json               — все записи (полный датасет)
    - dataset_{ENTITY}.json      — записи содержащие метки данной Entity
                                   (для обучения отдельной BERT модели на каждую Entity)

    Разбивка по Entity определяется по меткам BIO: если в записи есть
    метка B-DOCUMENT_* или B-DOCUMENT — она попадает в dataset_DOCUMENT.json.
    """

    def __init__(self, path: Path, export_entities=None, entity_names=None, universal_entities=None):
        self.path = path
        self.entity_names = entity_names
        self.universal_entities = universal_entities
        # None сохраняет прежний экспорт всех сущностей для исходного проекта.
        self.export_entities = None if export_entities is None else set(export_entities)

    def load(self) -> List[DataRecord]:
        if not self.path.exists():
            return []
        with open(self.path, encoding="utf-8") as f:
            raw = json.load(f)
        return [
            DataRecord(
                text=r["text"],
                class_name=r["class"],
                annotation=SlotAnnotation(
                    tokens=r["tokens"],
                    labels=r["labels"],
                ),
            )
            for r in raw
        ]

    @staticmethod
    def _extract_entity_name(label: str, entity_names: List[str]) -> str:
        """
        Извлекает точное имя сущности из BIO-метки.
        Например: B-ORDER_MAIN_MAIN → ORDER_MAIN
                  B-DEVIATION_VALUE_PCT → DEVIATION_VALUE
                  B-DOCUMENT_SF → DOCUMENT
        Сортировка по убыванию длины гарантирует что ORDER_MAIN
        находится раньше чем ORDER при сравнении с префиксом.
        """
        body = label[2:]  # убираем B- или I-
        for name in entity_names:
            if body == name or body.startswith(name + "_"):
                return name
        return body.split("_")[0]  # fallback

    @staticmethod
    def _filter_labels(labels: List[str], entity_name: str, entity_names: List[str]) -> List[str]:
        """
        Оставляет только метки указанной Entity, остальные заменяет на O.
        B-DOCUMENT_SF → оставить (если entity_name=DOCUMENT)
        B-ORDER_MAIN_MAIN → оставить (если entity_name=ORDER_MAIN)
        B-ORDER_LINKED_LINKED → O (если entity_name=ORDER_MAIN)
        """
        result = []
        for label in labels:
            if label == "O":
                result.append("O")
            elif label.startswith(("B-", "I-")):
                label_entity = JsonDatasetRepository._extract_entity_name(label, entity_names)
                if label_entity == entity_name:
                    result.append(label)
                else:
                    result.append("O")
            else:
                result.append("O")
        return result

    def save(self, records: List[DataRecord]) -> None:
        from domain import entities as framework_entities

        names = self.entity_names
        if names is None:
            from infrastructure.schema_repository import InMemorySchemaRepository
            frames = InMemorySchemaRepository().get_schema().values()
            names = {slot.entity.name for frame in frames for slot in frame.slots}
        # Longer keys precede prefixes shared by multiple entity names.
        all_entity_names = sorted(names, key=lambda name: (-len(name), name))
        known_entities = set(all_entity_names)

        all_data = []
        # Словарь {entity_name: [записи только с метками этой entity]}
        per_entity: dict = {}

        for r in records:
            row = {
                "text":   r.text,
                "class":  r.class_name,
                "tokens": r.annotation.tokens,
                "labels": r.annotation.labels,
            }
            all_data.append(row)

            # Определяем какие Entity упомянуты в метках
            entities_in_record = set()
            for label in r.annotation.labels:
                if label.startswith("B-"):
                    entity_name = self._extract_entity_name(label, all_entity_names)
                    entities_in_record.add(entity_name)

            # Для каждой Entity создаём запись только с её метками
            for entity_name in entities_in_record:
                if self.export_entities is not None and entity_name not in self.export_entities:
                    continue
                filtered_labels = self._filter_labels(r.annotation.labels, entity_name, all_entity_names)
                # Пропускаем если после фильтрации нет ни одной не-O метки
                if not any(l != "O" for l in filtered_labels):
                    continue
                entity_row = {
                    "text":   r.text,
                    "class":  r.class_name,
                    "tokens": r.annotation.tokens,
                    "labels": filtered_labels,
                }
                per_entity.setdefault(entity_name, []).append(entity_row)

        if self.universal_entities is not None:
            universal_slot_names = self.universal_entities
        else:
            universal_slot_names = getattr(framework_entities, 'UNIVERSAL_SLOT_NAMES', ())

        # Сохраняем полный датасет
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(all_data, f, ensure_ascii=False, indent=2)
        print(f"[JsonDatasetRepository] dataset.json: {len(all_data)} записей")

        # Сохраняем по Entity — только метки своей Entity, остальное O
        for entity_name, entity_records in sorted(per_entity.items()):
            # Пропускаем мусорные имена которых нет в домене
            if entity_name not in known_entities:
                print(f"[JsonDatasetRepository] ПРОПУСК: недопустимое имя entity {entity_name!r} — вероятно ошибка модели")
                continue
            entity_path = self.path.parent / f"dataset_{entity_name}.json"
            with open(entity_path, "w", encoding="utf-8") as f:
                json.dump(entity_records, f, ensure_ascii=False, indent=2)
            print(f"[JsonDatasetRepository] dataset_{entity_name}.json: {len(entity_records)} записей")

        # Сохраняем universal датасет — только универсальные слоты без кодов
        universal_data = []
        for row in all_data:
            universal_labels = [
                l if l == "O" or l[2:].split("_")[0] in universal_slot_names else "O"
                for l in row["labels"]
            ]
            if any(l != "O" for l in universal_labels):
                universal_data.append({**row, "labels": universal_labels})
        universal_path = self.path.parent / "dataset_universal.json"
        with open(universal_path, "w", encoding="utf-8") as f:
            json.dump(universal_data, f, ensure_ascii=False, indent=2)
        print(f"[JsonDatasetRepository] dataset_universal.json: {len(universal_data)} записей")


class JsonSynonymsRepository(ISynonymsRepository):
    """
    Хранит синонимы в формате зеркалирующем структуру домена:
    {
        "DOCUMENT": {
            "счет-фактура": ["счет фактуру", "счёт-фактуру"],
            "накладная":    ["накладную", "накладной"]
        },
        ...
    }
    """
    def __init__(self, path: Path):
        self.path = path

    def load(self) -> Dict[str, Dict[str, List[str]]]:
        if not self.path.exists():
            return {}
        with open(self.path, encoding="utf-8") as f:
            data = json.load(f)
        # Обратная совместимость со старым форматом List[{slot_name, base_value, synonyms}]
        if isinstance(data, list):
            result: Dict[str, Dict[str, List[str]]] = {}
            for r in data:
                slot = r.get("slot_name", "")
                base = r.get("base_value", "")
                syns = r.get("synonyms", [])
                if slot and base:
                    result.setdefault(slot, {})[base] = syns
            return result
        return data if isinstance(data, dict) else {}

    def save(self, synonyms: Dict[str, Dict[str, List[str]]]) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(synonyms, f, ensure_ascii=False, indent=2)
