"""Изолированная схема ЭкоАссистента. Определения второго проекта не изменяются."""
from dataclasses import replace
from pathlib import Path

from framework_domain.training_model import InformationModel
from infrastructure.schema_loader import read_schema_details

ECO_CATEGORIES = {"О1": "Описание вида", "О3": "Изображение вида",
                  "О5": "Где встречается вид", "О12": "Животные и растения в заданном месте"}
_ECO_SLOT_ORDER = ("OBJECT_TYPE", "OBJECT_NAME", "MODALITY", "FEATURE", "LOCATION")
ECO_ENTITIES = frozenset(_ECO_SLOT_ORDER)
ECO_NER_TASKS = frozenset({"OBJECT_NAME", "LOCATION", "FEATURE"})


def create_eco_model():
    source, _, _ = read_schema_details(Path(__file__).with_name("schema.py"))
    frames = [
        replace(frame, slots=[slot for slot in frame.slots if slot.entity.name in ECO_ENTITIES])
        for frame in source if frame.category and frame.category.name in ECO_CATEGORIES
    ]
    slots_by_name = {slot.entity.name: slot for frame in source for slot in frame.slots}
    slots = [slots_by_name[name] for name in _ECO_SLOT_ORDER if name in slots_by_name]
    model = InformationModel.from_schema(frames, slots)
    if set(model.entities) != ECO_ENTITIES or {frame.category.name for frame in model.frames} != set(ECO_CATEGORIES):
        raise ValueError("Определения экологической схемы неполны")
    for frame in model.frames:
        frame.category.description = ECO_CATEGORIES[frame.category.name]
    return model
