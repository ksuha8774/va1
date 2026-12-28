# infrastructure/json_domain_loader.py
"""
Загрузчик доменных объектов из JSON-файлов.

Читает data/schema.json и data/entities.json и строит
объекты домена (Frame, Category, Entity, EntityValue) в памяти.

Позволяет добавлять новые классы и значения слотов без изменения кода —
достаточно обновить JSON и вызвать reload().
"""
import json
import os
from typing import List, Dict, Optional

from framework_domain.entity_types import (
    Category, Frame, Entity, EntityValue, EntityCode,
    InstructionDescription, SlotDescription,
)


class JsonDomainLoader:
    """
    Загружает схему классов и значения сущностей из JSON.
    Поддерживает горячую перезагрузку через reload().
    """

    def __init__(
        self,
        schema_path:   str,
        entities_path: str = None,
        strict: bool = False,
        *,
        fallback_frames=None,
    ):
        self.schema_path   = schema_path
        self.entities_path = entities_path
        self.strict = strict
        self.fallback_frames = fallback_frames

        # Текущее состояние после загрузки
        self._frames:   List[Frame]            = []
        self._entities: Dict[str, Entity]      = {}
        self._slots:    Dict[str, SlotDescription] = {}

        self.reload()

    # ── Публичный API ─────────────────────────────────────────────────────────

    def reload(self) -> dict:
        """
        Перечитывает JSON-файлы и пересобирает объекты домена.
        Возвращает статистику загрузки.
        """
        stats = {}

        has_schema = os.path.exists(self.schema_path)
        has_entities = self.entities_path and os.path.exists(self.entities_path)
        fallback = self.fallback_frames
        if fallback is None and (not has_schema or not has_entities):
            from infrastructure.schema_repository import InMemorySchemaRepository
            fallback = InMemorySchemaRepository().get_schema().values()
        fallback = tuple(fallback or ())
        if has_entities:
            self._entities, self._slots = self._load_entities()
            stats["entities"] = len(self._entities)
            stats["slots"]    = len(self._slots)
        else:
            self._slots = {slot.entity.name: slot for frame in fallback for slot in frame.slots}
            self._entities = {name: sd.entity for name, sd in self._slots.items()}
            stats["entities"] = len(self._entities)
            stats["slots"]    = len(self._slots)

        if has_schema:
            self._frames = self._load_schema()
            stats["frames"] = len(self._frames)
        else:
            self._frames = list(fallback)
            stats["frames"] = len(self._frames)

        return stats

    @property
    def frames(self) -> List[Frame]:
        return self._frames

    @property
    def entities(self) -> Dict[str, Entity]:
        return self._entities

    @property
    def all_slots(self) -> List[SlotDescription]:
        return list(self._slots.values())

    def get_frame(self, class_name: str) -> Optional[Frame]:
        return next((f for f in self._frames if f.category.name == class_name), None)

    def get_class_names(self) -> List[str]:
        return [f.category.name for f in self._frames]

    # ── Загрузка entities.json ────────────────────────────────────────────────

    def _load_entities(self):
        with open(self.entities_path, encoding="utf-8") as f:
            data = json.load(f)

        entities = {}
        slots    = {}

        for item in data:
            name   = item["name"]
            values = [
                EntityValue(
                    value       = v["value"],
                    entity_code = EntityCode(v.get("code", "")),
                    synonyms    = v.get("synonyms", []),
                    patterns    = v.get("patterns", []),
                    priority    = v.get("priority", 1),
                )
                for v in item.get("values", [])
            ]

            description = [InstructionDescription(**entry) if isinstance(entry, dict)
                           else InstructionDescription(entry)
                           for entry in item.get("description", [])]

            entity = Entity(
                name        = name,
                values      = values,
                description = description,
            )
            entities[name] = entity
            slots[name]    = SlotDescription(entity=entity)

        return entities, slots

    # ── Загрузка schema.json ──────────────────────────────────────────────────

    def _load_schema(self) -> List[Frame]:
        with open(self.schema_path, encoding="utf-8") as f:
            data = json.load(f)

        frames = []
        for item in data:
            category = Category(
                name    = item.get("category", item.get("name")),
                phrases = item.get("phrases", []),
            )
            if not isinstance(category.name, str) or not category.name.strip():
                raise ValueError("У фрейма должна быть строковая category")
            if not isinstance(category.phrases, list) or any(not isinstance(p, str) or not p.strip() for p in category.phrases):
                raise ValueError(f"{category.name}: phrases должен содержать непустые строки")
            if self.strict and any(f.category.name == category.name for f in frames):
                raise ValueError(f"Категория повторяется: {category.name}")
            if not isinstance(item.get("slots", []), list) or any(not isinstance(name, str) for name in item.get("slots", [])):
                raise ValueError(f"{category.name}: slots должен быть списком имён сущностей")
            # Собираем SlotDescription для каждого слота фрейма
            frame_slots = []
            for slot_name in item.get("slots", []):
                if slot_name in self._slots:
                    frame_slots.append(self._slots[slot_name])
                else:
                    if self.strict:
                        raise ValueError(f"{category.name}: неизвестная сущность {slot_name}")
                    # Слот не найден в entities.json — создаём пустой
                    entity = Entity(name=slot_name, values=[])
                    frame_slots.append(SlotDescription(entity=entity))

            frames.append(Frame(category=category, slots=frame_slots))

        return frames
