"""JSON-хранилище frame/category/entity с обучающими фразами и очередью проверки."""
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
from threading import RLock
from uuid import uuid4
from framework_domain.bio_conversion import from_spans, reviewed_entity_bio, to_bio
from framework_domain.entity_types import (Category, Entity, EntityCode, EntityValue, Frame,
                             InstructionDescription, SlotDescription, TrainingMention, TrainingPhrase)
from framework_domain.training_model import InformationModel
from application.interfaces import INerDatasetRepository, IClassificationDatasetRepository

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "data" / "information_model.json"


def phrase_to_dict(phrase):
    return {"text": phrase.text, "tokens": phrase.tokens,
            "mentions": [{"entity": m.entity.name, "start": m.start, "end": m.end,
                          "code": m.entity_code.code} for m in phrase.mentions],
            "annotated_entities": phrase.annotated_entities, "sources": phrase.sources,
            "category_origin": phrase.category_origin}


def phrase_from_dict(row, entities):
    phrase = TrainingPhrase(
        row["text"], row["tokens"],
        [TrainingMention(entities[m["entity"]], m["start"], m["end"], EntityCode(m.get("code", "")))
         for m in row["mentions"]],
        row["annotated_entities"], row.get("sources", []), row.get("category_origin", "explicit"),
    )
    to_bio(phrase)
    return phrase


def model_to_dict(model):
    entities = []
    for entity in sorted(model.entities.values(), key=lambda item: item.name):
        entities.append({"name": entity.name, "regex": entity.regex,
                         "description": [{"description": d.description, "priority": d.priority}
                                         for d in entity.description],
                         "values": [{"value": v.value, "code": v.entity_code.code,
                                     "synonyms": v.synonyms, "patterns": v.patterns, "priority": v.priority}
                                    for v in entity.values]})
    frames = []
    for frame in model.frames:
        if not frame.category:
            continue
        training_texts = {phrase.text for phrase in frame.training_phrases}
        frames.append({
            "category": {"name": frame.category.name, "description": frame.category.description,
                         # Не дублируем большой корпус строк в JSON; при чтении индекс восстанавливается.
                         "phrases": [text for text in frame.category.phrases if text not in training_texts],
                         "training_phrases": [phrase_to_dict(phrase) for phrase in frame.training_phrases]},
            "slots": [slot.entity.name for slot in frame.slots], "slot_rules": frame.slot_rules,
        })
    return {"format_version": 1, "entities": entities, "frames": frames,
            "pending": model.pending, "metadata": model.metadata}


def model_from_dict(data):
    if data.get("format_version") != 1:
        raise ValueError("Неподдерживаемая версия информационной модели")
    entities = {}
    for row in data["entities"]:
        if row["name"] in entities:
            raise ValueError("Повторяющееся имя сущности")
        entities[row["name"]] = Entity(
            name=row["name"], regex=row.get("regex", []),
            values=[EntityValue(v["value"], EntityCode(v.get("code", "")), v.get("synonyms", []),
                                v.get("patterns", []), v.get("priority", 1)) for v in row.get("values", [])],
            description=[InstructionDescription(d["description"], d.get("priority", 1))
                         for d in row.get("description", [])],
        )
    frames, names = [], set()
    for row in data["frames"]:
        category = row["category"]
        if category["name"] in names:
            raise ValueError("Повторяющееся имя категории")
        names.add(category["name"])
        frames.append(Frame(
            slots=[SlotDescription(entities[name]) for name in row["slots"]],
            category=Category(category["name"], category.get("phrases", []), category.get("description", ""),
                              [phrase_from_dict(p, entities) for p in category.get("training_phrases", [])]),
            slot_rules=row.get("slot_rules", {}),
        ))
    model = InformationModel(frames, entities, data.get("pending", []), data.get("metadata", {}))
    model.rebuild_indexes()
    return model


class JsonInformationModelRepository:
    def __init__(self, path=DEFAULT_MODEL_PATH):
        self.path = Path(path)
        self.lock = RLock()
        self._cached = None
        self._signature = None

    def load(self):
        with self.lock:
            stat = self.path.stat()
            signature = (stat.st_mtime_ns, stat.st_size)
            if signature != self._signature:
                self._cached = model_from_dict(json.loads(self.path.read_text(encoding="utf-8")))
                self._signature = signature
            return self._cached

    def save(self, model):
        with self.lock:
            model.rebuild_indexes()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_name(self.path.name + "." + uuid4().hex + ".tmp")
            try:
                temporary.write_text(json.dumps(model_to_dict(model), ensure_ascii=False, indent=2), encoding="utf-8")
                temporary.replace(self.path)
            finally:
                temporary.unlink(missing_ok=True)
            self._cached = model
            stat = self.path.stat()
            self._signature = (stat.st_mtime_ns, stat.st_size)

    def approve(self, record, pending_id=None):
        """Сохраняет проверенный человеком ответ и снимает связанные неоднозначности."""
        if not record.get("reviewed"):
            raise ValueError("Требуется подтверждение проверки разметки")
        with self.lock:
            model = deepcopy(self.load())
            frame = model.get_frame(record["category"])
            if frame is None:
                raise ValueError("Категория отсутствует в информационной модели")
            phrase = from_spans(record["text"], record["spans"], model.entities, model.entities,
                                source="web_annotations:" + record["id"])
            for other in model.frames:
                if not other.category:
                    continue
                other.category.training_phrases[:] = [p for p in other.training_phrases if p.text != record["text"]]
                other.category.phrases[:] = [text for text in other.category.phrases if text != record["text"]]
            frame.category.training_phrases.append(phrase)
            model.pending[:] = [item for item in model.pending
                                if item["id"] != pending_id and item["record"].get("text") != record["text"]]
            self.save(model)
            return model.statistics()


@lru_cache(maxsize=16)
def _repository_for_path(path):
    return JsonInformationModelRepository(path)


def get_model_repository(path=DEFAULT_MODEL_PATH):
    return _repository_for_path(str(Path(path).resolve()))


class InformationModelNerRepository(INerDatasetRepository):
    """Репозиторий для существующего TrainNerUseCase: JSON-BIO больше не источник истины."""
    def __init__(self, path=DEFAULT_MODEL_PATH, entity=None, use_codes=True, include_negatives=True):
        self.repository = get_model_repository(path)
        self.entity = entity
        self.use_codes = use_codes
        self.include_negatives = include_negatives

    def load_data(self):
        return list(ner_records(self.repository.load(), self.entity, self.use_codes, self.include_negatives))


def ner_records(model, entity=None, use_codes=True, include_negatives=True):
    if entity is not None and entity not in model.entities:
        raise ValueError(f"Неизвестная сущность {entity}")
    for frame in model.frames:
        if not frame.category:
            continue
        for phrase in frame.training_phrases:
            # Неразмеченное не превращаем в отрицательный обучающий пример.
            if entity is None:
                if not set(model.entities).issubset(phrase.annotated_entities):
                    continue
                row = to_bio(phrase, frame.category.name, use_codes=use_codes)
                row["annotated_entities"] = sorted(phrase.annotated_entities)
            else:
                row = reviewed_entity_bio(phrase, entity, frame.category.name, use_codes)
                if row is None:
                    continue
            if include_negatives or any(label != "O" for label in row["labels"]):
                yield row


class InformationModelClassificationRepository(IClassificationDatasetRepository):
    def __init__(self, path=DEFAULT_MODEL_PATH):
        self.repository = get_model_repository(path)

    def load_data(self):
        seen, texts, labels = set(), [], []
        for frame in self.repository.load().frames:
            if frame.category:
                for text in frame.category.phrases:
                    key = (text, frame.category.name)
                    if key not in seen:
                        texts.append(text)
                        labels.append(frame.category.name)
                        seen.add(key)
        return texts, labels
