# pipeline/enrichers.py
"""
Обогатители (Enrichers) — связующее звено между подсистемой генерации данных
и подсистемой классификации.

SynonymEnricher:     применяет synonyms.json → Entity.values[*].synonyms
DescriptionEnricher: применяет SlotDescriptionRecord из slot_descriptions.json → Entity.description
"""
import json
from pathlib import Path
from typing import List, Dict
from framework_domain.entity_types import Entity, InstructionDescription


class SynonymEnricher:
    """
    Загружает synonyms.json и обогащает Entity.values синонимами.
    Формат файла: {slot_name: {base_value: [synonyms]}}
    Поддерживает обратную совместимость со старым форматом List[{slot_name, base_value, synonyms}].
    """

    def __init__(self, synonyms_path: str | Path):
        self._index: Dict[str, Dict[str, List[str]]] = {}
        self._load(Path(synonyms_path))

    def _load(self, path: Path) -> None:
        if not path.exists():
            print(f"[SynonymEnricher] Файл не найден: {path}. Обогащение пропущено.")
            return
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)

        if isinstance(raw, dict):
            # Новый формат: {slot_name: {base_value: [synonyms]}}
            self._index = {
                slot: {base.lower(): syns for base, syns in values.items()}
                for slot, values in raw.items()
            }
        elif isinstance(raw, list):
            # Старый формат: [{slot_name, base_value, synonyms}]
            for r in raw:
                slot = r.get("slot_name", "")
                base = r.get("base_value", "")
                syns = r.get("synonyms", [])
                if slot and base:
                    self._index.setdefault(slot, {})[base.lower()] = syns

        print(f"[SynonymEnricher] Загружено: {sum(len(v) for v in self._index.values())} записей "
              f"для {len(self._index)} слотов.")

    def enrich_entity(self, entity: Entity) -> Entity:
        """
        Обогащает одну Entity синонимами из словаря.
        Возвращает ту же Entity (мутирует in-place) для удобства chaining.
        """
        slot_synonyms = self._index.get(entity.name, {})
        if not slot_synonyms:
            return entity

        for ev in entity.values:
            key = ev.value.lower()
            extra = slot_synonyms.get(key, [])
            if extra:
                existing = set(s.lower() for s in ev.synonyms)
                new_syns = [s for s in extra if s.lower() not in existing]
                ev.synonyms.extend(new_syns)

        return entity

    def enrich_all(self, entities: List[Entity]) -> List[Entity]:
        """Обогащает список сущностей."""
        for entity in entities:
            self.enrich_entity(entity)
        return entities


class DescriptionEnricher:
    """
    Загружает slot_descriptions.json и обогащает Entity.description
    объектами InstructionDescription.

    Логика:
    - Для каждой Entity ищем slot_name в SlotDescriptionRecord
    - Найденные описания заменяют (или дополняют) Entity.description
    - Если у Entity уже есть description — сохраняем её как fallback
    """

    def __init__(self, descriptions_path: str | Path):
        self._index: Dict[str, List[InstructionDescription]] = {}
        self._load(Path(descriptions_path))

    def _load(self, path: Path) -> None:
        if not path.exists():
            print(f"[DescriptionEnricher] Файл не найден: {path}. Обогащение пропущено.")
            return
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        for r in raw:
            if "slot_name" not in r or "descriptions" not in r:
                continue
            slot_name = r["slot_name"]
            # Поддерживаем оба формата descriptions:
            # новый: [{"description": str, "priority": int}, ...]
            # старый: [str, ...]
            instructions = []
            for i, d in enumerate(r["descriptions"]):
                if isinstance(d, dict) and "description" in d:
                    instructions.append(InstructionDescription(
                        description=d["description"],
                        priority=d.get("priority", i + 1),
                    ))
                elif isinstance(d, str):
                    instructions.append(InstructionDescription(
                        description=d,
                        priority=i + 1,
                    ))
            if instructions:
                self._index[slot_name] = instructions
        print(f"[DescriptionEnricher] Загружено описаний для {len(self._index)} слотов.")

    def enrich_entity(self, entity: Entity) -> Entity:
        """
        Обогащает одну Entity описаниями из файла.
        Если у Entity уже есть описания (заданные вручную в entities.py) —
        пропускает её, приоритет ручных описаний выше сгенерированных.
        Возвращает ту же Entity (мутирует in-place).
        """
        # Приоритет ручных описаний — не перезаписываем
        if entity.description:
            return entity

        instructions = self._index.get(entity.name)
        if not instructions:
            return entity

        entity.description = instructions
        return entity

    def enrich_all(self, entities: List[Entity]) -> List[Entity]:
        """Обогащает список сущностей."""
        for entity in entities:
            self.enrich_entity(entity)
        return entities
