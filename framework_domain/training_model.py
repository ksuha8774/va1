"""Информационная модель обучающих фраз, независимая от формата датасетов."""
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
from typing import Dict, List
from framework_domain.entity_types import Category, Entity, EntityTrainingExample, Frame, SlotDescription, TrainingPhrase


def phrase_id(category_name, phrase):
    content = json.dumps([category_name, phrase.text, phrase.tokens], ensure_ascii=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:24]


@dataclass
class InformationModel:
    frames: List[Frame]
    entities: Dict[str, Entity]
    pending: List[dict] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @classmethod
    def from_schema(cls, frames, all_slots=()):
        # Сохраняем общие ссылки Entity, но не меняем глобальную CLASS_SCHEMA.
        frames, slots = deepcopy((list(frames), list(all_slots)))
        entities = {slot.entity.name: slot.entity for slot in slots}
        for frame in frames:
            for slot in frame.slots:
                entities.setdefault(slot.entity.name, slot.entity)
                slot.entity = entities[slot.entity.name]
        return cls(frames, entities)

    def get_frame(self, category_name):
        return next((frame for frame in self.frames
                     if frame.category and frame.category.name == category_name), None)

    def ensure_frame(self, category_name):
        frame = self.get_frame(category_name)
        if frame is None:
            frame = Frame(slots=[], category=Category(name=category_name))
            self.frames.append(frame)
        return frame

    def rebuild_indexes(self):
        for entity in self.entities.values():
            entity.training_phrases.clear()
        for frame in self.frames:
            if frame.category is None:
                continue
            phrases = dict.fromkeys(frame.category.phrases)
            slot_names = {slot.entity.name for slot in frame.slots}
            for phrase in frame.training_phrases:
                phrases[phrase.text] = None
                identifier = phrase_id(frame.category.name, phrase)
                for mention in phrase.mentions:
                    mention.entity = self.entities[mention.entity.name]
                    mention.entity.training_phrases.append(EntityTrainingExample(
                        frame.category.name, identifier, phrase.text, mention.start,
                        mention.end, mention.entity_code,
                    ))
                    if mention.entity.name not in slot_names:
                        frame.slots.append(SlotDescription(mention.entity))
                        slot_names.add(mention.entity.name)
            frame.category.phrases[:] = phrases

    def statistics(self):
        return {
            "frames": len(self.frames), "entities": len(self.entities),
            "training_phrases": sum(len(frame.training_phrases) for frame in self.frames),
            "mentions": sum(len(entity.training_phrases) for entity in self.entities.values()),
            "pending": len(self.pending),
            "categories": {frame.category.name: len(frame.training_phrases)
                           for frame in self.frames if frame.category},
        }
