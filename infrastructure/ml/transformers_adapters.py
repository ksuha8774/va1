# infrastructure/ml/transformers_adapters.py
import numpy as np
# Патч для совместимости seqeval/transformers с NumPy 2.0
if not hasattr(np, "float_"):
    np.float_ = np.float64
if not hasattr(np, "int_"):
    np.int_ = np.int64
import torch
import math
from functools import lru_cache
from typing import Tuple, List, Optional
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from infrastructure.local_models import local_model
from application.interfaces import ITicketClassifier, INerUniversalExtractor, ISlotExtractor
from framework_domain.entity_types import SlotValue, SlotDescription, Entity
from infrastructure.model_metadata import classifier_labels, has_model_weights
from infrastructure.ml.input_validation import (
    InputLengthError, check_gliner_length, check_length, check_pipeline_length, token_limit,
)
from infrastructure.name_normalization import get_morph, match_known_name

class HuggingFaceClassifier(ITicketClassifier):
    """Общий BERT-адаптер для заданного набора категорий."""
    def __init__(self, model_dir: str, label_map_path: str = None, allowed_labels=None):
        self.model_dir = model_dir
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        self.id2label = classifier_labels(model_dir, self.model.config.to_dict(), label_map_path)
        self.allowed_labels = tuple(allowed_labels or self.id2label.values())
        missing = set(self.allowed_labels) - set(self.id2label.values())
        if missing:
            raise ValueError(f"В весах классификатора нет категорий: {sorted(missing)}")
        self.allowed_ids = [i for i, label in self.id2label.items() if label in self.allowed_labels]

    def classify(self, text: str) -> Tuple[str, float]:
        inputs = self.tokenizer(text, return_tensors="pt", truncation=False, verbose=False)
        check_length(inputs["input_ids"].shape[1], token_limit(self.tokenizer, self.model.config, 256))
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            logits = self.model(**inputs).logits[0][self.allowed_ids]
            probabilities = torch.softmax(logits, dim=-1)
        if not torch.isfinite(probabilities).all().item():
            raise RuntimeError("BERT вернул некорректные вероятности")
        local_id = int(probabilities.argmax().item())
        return self.id2label[self.allowed_ids[local_id]], float(probabilities[local_id].item())


class GLiNERClassifier(ITicketClassifier):
    """
    Классификатор тикетов через GLiNER (zero-shot).

    Использует GLiNER не для извлечения сущностей а для классификации:
    подаёт текст тикета и список названий классов как метки,
    берёт класс с максимальным score.

    Не требует обучения — работает на основе языкового понимания модели.
    """

    def __init__(
        self,
        model_name: str = "knowledgator/gliner-multitask-large-v0.5",
        class_names: List[str] = None,
        threshold: float = 0.0,
        *, model=None, raise_errors: bool = True,
    ):
        if model is None:
            from gliner import GLiNER
            model = GLiNER.from_pretrained(local_model(model_name), local_files_only=True)
        self.model       = model
        self.class_names = class_names or []
        self.threshold   = threshold
        self.raise_errors = raise_errors

    def set_classes(self, class_names: List[str]):
        """Обновляет список классов без перезагрузки модели."""
        self.class_names = class_names

    def classify(self, text: str) -> Tuple[Optional[str], float]:
        """
        Классифицирует текст тикета.
        Возвращает (class_name, confidence).

        GLiNER ищет в тексте упоминания каждого класса как сущности.
        Класс с наибольшим score становится предсказанием.
        При отсутствии кандидатов возвращает (None, 0.0).
        """
        if not self.class_names:
            return None, 0.0

        try:
            check_gliner_length(self.model, text, self.class_names)
            entities = self.model.predict_entities(
                text,
                self.class_names,
                threshold=self.threshold,
            )

            candidates = [(row["label"], float(row["score"])) for row in entities
                          if row["label"] in self.class_names]
            best = max((row for row in candidates if math.isfinite(row[1]) and 0 < row[1] <= 1),
                       key=lambda row: row[1], default=None)
            return (best[0], round(best[1], 4)) if best else (None, 0.0)

        except InputLengthError:
            raise
        except Exception:
            if getattr(self, "raise_errors", False):
                raise
            return None, 0.0


class GLiNERSlotExtractor(ISlotExtractor):
    """Extract slots using the label mode recorded in the GLiNER checkpoint."""

    def __init__(
        self,
        model_name: str = "knowledgator/gliner-multitask-large-v0.5",
        threshold: float = 0.45,
        *, model=None,
    ):
        if model is None:
            from gliner import GLiNER
            model = GLiNER.from_pretrained(local_model(model_name), local_files_only=True)
        self.model = model
        self.threshold = threshold

    @property
    def slot_label_mode(self) -> str:
        mode = getattr(getattr(self.model, "config", None), "slot_label_mode", "instructions")
        if mode not in ("instructions", "entity_name"):
            raise ValueError(f"Unknown GLiNER slot_label_mode: {mode!r}")
        return mode

    def labels_for(self, slot: SlotDescription) -> List[str]:
        if self.slot_label_mode == "entity_name":
            return [slot.entity.name]
        return [instr.description for instr in slot.entity.description]

    def extract(self, text: str, slot: SlotDescription) -> List[SlotValue]:
        entity = slot.entity
        labels = self.labels_for(slot)
        if not labels:
            return []
        check_gliner_length(self.model, text, labels)

        by_name = self.slot_label_mode == "entity_name"
        label_index = {}
        if not by_name:
            for instr in entity.description:
                for ev in entity.values:
                    variants = [ev.value] + ev.synonyms
                    if any(v.lower() in instr.description.lower() for v in variants):
                        label_index[instr.description] = ev
                        break

        options = {"flat_ner": False} if by_name else {}
        raw_entities = self.model.predict_entities(text, labels, threshold=self.threshold, **options)

        slots = []
        for ent in raw_entities:
            start, end = ent.get("start"), ent.get("end")
            span = text[start:end] if start is not None and end is not None else ent["text"]
            matched_ev = label_index.get(ent["label"])
            if by_name and entity.values:
                matched_ev = match_known_name(span, entity)
            slots.append(SlotValue(
                text_value=matched_ev.value if matched_ev else span,
                raw_text=span,
                description=slot,
                score=round(float(ent["score"]), 2),
                start=start, end=end,
            ))
        return slots
class BertNerSlotExtractor(ISlotExtractor):
    """
    Реализация ISlotExtractor через BERT NER (supervised).
    Фильтрует результаты по имени сущности (entity_group начинается с entity.name).
    """

    def __init__(self, model_dir: str):
        device = 0 if torch.cuda.is_available() else -1
        self.pipe = pipeline(
            "ner",
            model=model_dir,
            tokenizer=model_dir,
            aggregation_strategy="simple",
            device=device,
        )

    def _clean(self, text: str) -> str:
        import re
        text = text.strip(" .,:-")
        # Убираем пробелы вокруг дефиса которые добавляет HuggingFace токенизатор
        # "счет - фактура" → "счет-фактура"
        text = re.sub(r'\s*-\s*', '-', text)
        return text

    @staticmethod
    @lru_cache(maxsize=16384)
    def _normal_form(word: str) -> str:
        return get_morph().parse(word)[0].normal_form

    @staticmethod
    @lru_cache(maxsize=65536)
    def _lemmatize(text: str) -> str:
        """
        Приводит все слова текста к начальной форме через pymorphy3.
        Используется для нормализации падежных форм:
        'накладной' → 'накладная', 'акта' → 'акт'.
        Если pymorphy3 недоступен — возвращает текст как есть.
        """
        try:
            return " ".join(BertNerSlotExtractor._normal_form(word) for word in text.split())
        except ImportError:
            return text

    def _normalize(self, span: str, entity) -> str:
        """
        Нормализует span до EntityValue.value.
        Этапы:
          1. Точное совпадение с value или synonym (регистронезависимо).
          2. Лемматизация через pymorphy3 — снимает падежные формы.
          3. Нечёткое совпадение через rapidfuzz (порог 75) — для опечаток
             и составных фраз типа "систему CRM" → "CRM".
        Если ничего не нашли — возвращаем span как есть.
        """
        if not entity.values:
            return span
        span_lower = span.lower()

        # Этап 1: точное совпадение
        for ev in entity.values:
            if ev.value.lower() == span_lower:
                return ev.value
            for syn in ev.synonyms:
                if syn.lower() == span_lower:
                    return ev.value

        # Этап 2: лемматизация — снимаем падежные формы
        span_lemma = self._lemmatize(span_lower)
        if span_lemma != span_lower:
            for ev in entity.values:
                if self._lemmatize(ev.value.lower()) == span_lemma:
                    return ev.value
                for syn in ev.synonyms:
                    if self._lemmatize(syn.lower()) == span_lemma:
                        return ev.value

        # Этап 3: нечёткое совпадение
        try:
            from rapidfuzz import fuzz
            best_ev, best_score = None, 0.0
            for ev in entity.values:
                for candidate in [ev.value] + ev.synonyms:
                    score = fuzz.token_set_ratio(span_lower, candidate.lower())
                    if score > best_score:
                        best_score, best_ev = score, ev
            if best_ev and best_score >= 75:
                return best_ev.value
        except ImportError:
            pass

        return span

    def extract(self, text: str, slot: SlotDescription) -> List[SlotValue]:
        entity = slot.entity
        check_pipeline_length(self.pipe, text)
        ner_res = self.pipe(text)
        slots = []
        for ent in ner_res:
            # entity_group может быть DOCUMENT_SF, DOCUMENT_NAKL — берём по префиксу
            label = ent["entity_group"]
            if label != entity.name and not label.startswith(entity.name + "_"):
                continue
            start, end = ent.get("start"), ent.get("end")
            # Prefer source offsets to tokenizer text with subword markers.
            cleaned = text[start:end] if start is not None and end is not None else self._clean(ent["word"])
            normalized = self._normalize(cleaned, entity)
            slots.append(SlotValue(
                text_value=normalized,
                raw_text=cleaned,
                description=slot,
                score=round(float(ent["score"]), 2),
                start=start, end=end,
            ))
        return slots


class PerEntityBertExtractor(ISlotExtractor):
    """
    Загружает отдельную BERT NER модель для каждой сущности (режим 3).
    Модели загружаются лениво при первом обращении и кэшируются в памяти.

    Структура папки моделей:
        models/rubert-ner-DOCUMENT/
        models/rubert-ner-ACTION/
        ...

    Если модель для сущности не найдена — fallback на GLiNER.
    """

    def __init__(self, models_dir: str, gliner_fallback: "ISlotExtractor" = None, model_dirs=None):
        self.models_dir = models_dir
        self.model_dirs = dict(model_dirs or {})
        self.fallback   = gliner_fallback
        self._cache: dict = {}  # entity_name → BertNerSlotExtractor | None
        self.model_states = {}

    def _load(self, entity_name: str):
        """Загружает модель для entity_name, кэширует результат."""
        if entity_name in self._cache:
            return self._cache[entity_name]

        import os
        model_dir = self.model_dirs.get(entity_name)
        if model_dir is None and self.models_dir is not None:
            model_dir = os.path.join(self.models_dir, f"rubert-ner-{entity_name}")
        if model_dir is not None and has_model_weights(model_dir):
            try:
                extractor = BertNerSlotExtractor(str(model_dir))
            except Exception:
                self.model_states[entity_name] = "load_error"
                raise
            self._cache[entity_name] = extractor
            self.model_states[entity_name] = "loaded"
        else:
            self._cache[entity_name] = None  # нет модели — будет fallback
        return self._cache[entity_name]

    def extract(self, text: str, slot: SlotDescription) -> List[SlotValue]:
        entity_name = slot.entity.name
        extractor = self._load(entity_name)
        if extractor is not None:
            try:
                slots = extractor.extract(text, slot)
            except InputLengthError:
                raise
            except Exception:
                self.model_states[entity_name] = "processing_error"
                raise
            self.model_states[entity_name] = "ready"
            return slots
        if self.fallback is not None:
            return self.fallback.extract(text, slot)
        return []
    
class HuggingFaceNerExtractor(INerUniversalExtractor):
    """
    Адаптер BERT-NER.
    Реализует INerUniversalExtractor: извлекает все сущности,
    которые видит нейросеть, без привязки к схеме.
    Используется как fallback внутри SmartEntityExtractor,
    а также напрямую в Universal/Specific use case'ах.
    """

    def __init__(self, model_dir: str):
        device = 0 if torch.cuda.is_available() else -1
        self.pipe = pipeline(
            "ner",
            model=model_dir,
            tokenizer=model_dir,
            aggregation_strategy="simple",
            device=device
        )

    def _clean_slot_text(self, text: str) -> str:
        return text.strip(" .,:-")

    def extract_universal(self, text: str) -> List[SlotValue]:
        check_pipeline_length(self.pipe, text)
        ner_res = self.pipe(text)
        slots = []
        for ent in ner_res:
            detected_entity = Entity(name=ent['entity_group'])
            slot_desc = SlotDescription(entity=detected_entity)
            cleaned = self._clean_slot_text(ent['word'])
            slots.append(SlotValue(
                text_value=cleaned,
                raw_text=cleaned,
                description=slot_desc,
                score=round(ent['score'], 2)
            ))
        return slots
