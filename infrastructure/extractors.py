"""Extraction ordered by an optional policy for each declared entity."""
import re
from dataclasses import dataclass, replace
from typing import Callable

from application.interfaces import ProcessTextFromEntity, ISlotExtractor
from application.slot_rules import overlap
from framework_domain.entity_types import SlotValue
from infrastructure.name_normalization import match_known_name


@dataclass(frozen=True)
class ExtractionPolicy:
    sources: tuple = ("regex", "dictionary", "ner")
    matching: str = "fuzzy"
    allow_unknown: bool = True
    supplement_dictionary: bool = False
    prefer_dictionary_on_overlap: bool = True
    alias_allowed: Callable | None = None
    prepare_text: Callable | None = None
    filter_spans: Callable | None = None
    fallback: Callable | None = None

    def __post_init__(self):
        if (not isinstance(self.sources, (tuple, list)) or
                not self.sources or any(source not in {"regex", "dictionary", "ner"} for source in self.sources)):
            raise ValueError("Допустимые источники извлечения: regex, dictionary, ner")
        if self.matching not in {"exact", "strict", "fuzzy"}:
            raise ValueError("Допустимое сопоставление: exact, strict, fuzzy")


class SmartEntityExtractor(ProcessTextFromEntity):
    def __init__(self, slot_extractor: ISlotExtractor, policies=None):
        self.slot_extractor = slot_extractor
        self.policies = dict(policies or {})
        self._dictionary_indexes = {}

    def __call__(self, text, frame):
        return [value for value, _ in self.extract_with_sources(text, frame)]

    def extract_with_sources(self, text, frame):
        policy = self.policies.get(frame.entity.name, ExtractionPolicy())
        results = []
        for source in policy.sources:
            if source == "ner":
                results, actual_source = self._ner_with_source(text, frame, policy)
            else:
                method = self._regex if source == "regex" else self._dict_lookup
                results, actual_source = method(text, frame, policy), source
            if results:
                break
        tagged = [(value, actual_source) for value in results]
        if policy.supplement_dictionary and source in {"dictionary", "ner"}:
            known = self._known_name_lookup(text, frame)
            if policy.filter_spans:
                known = policy.filter_spans(text, frame, known)
            tagged_known = [(value, "dictionary") for value in known]
            if policy.prefer_dictionary_on_overlap:
                return tagged_known + [item for item in tagged if not any(overlap(item[0], value) for value in known)]
            return tagged + [item for item in tagged_known if not any(overlap(item[0], slot) for slot in results)]
        return tagged

    @staticmethod
    def _regex(text, frame, policy):
        return [SlotValue(match.group(), match.group(), frame, 1.0, match.start(), match.end())
                for pattern in frame.entity.regex
                for match in re.finditer(pattern, text, re.IGNORECASE)]

    def _ner_with_source(self, text, frame, policy):
        model_text = policy.prepare_text(text) if policy.prepare_text else text
        if len(model_text) != len(text):
            raise ValueError("Подготовка текста для NER должна сохранять координаты")
        results = self.slot_extractor.extract(model_text, frame)
        if policy.filter_spans:
            results = policy.filter_spans(text, frame, results)
        results = self._normalize_ner_results(results, frame.entity, frame, policy)
        if not results and policy.fallback:
            return self._normalize_ner_results(policy.fallback(text, frame), frame.entity, frame, policy), "rule"
        return results, "ner"

    def _known_name_lookup(self, text, frame):
        """Find complete token sequences, preferring the longest unambiguous alias."""
        key = id(frame.entity)
        if key not in self._dictionary_indexes:
            aliases, canonical = {}, {}
            for value in frame.entity.values:
                normalized = _fold(value.value)
                canonical.setdefault(normalized, value.value)
                for alias in (value.value, *value.synonyms):
                    parts = tuple(_fold(token.group()) for token in _tokens(alias))
                    if parts:
                        aliases.setdefault(parts[0], {}).setdefault(parts, set()).add(normalized)
            self._dictionary_indexes[key] = frame.entity, aliases, canonical
        _, index, canonical = self._dictionary_indexes[key]
        tokens = _tokens(text)
        words = [_fold(token.group()) for token in tokens]
        result, position = [], 0
        while position < len(tokens):
            options = index.get(words[position], {})
            for phrase in sorted(options, key=lambda parts: (-len(parts), parts)):
                end = position + len(phrase)
                if tuple(words[position:end]) != phrase:
                    continue
                if len(options[phrase]) == 1:
                    start_char, end_char = tokens[position].start(), tokens[end - 1].end()
                    result.append(SlotValue(canonical[next(iter(options[phrase]))],
                                            text[start_char:end_char], frame, 1.0, start_char, end_char))
                position = end
                break
            else:
                position += 1
        return result

    def _dict_lookup(self, text, frame, policy):
        results = []
        found_priority = None
        for value in sorted(frame.entity.values, key=lambda item: item.priority):
            if found_priority is not None and value.priority > found_priority:
                break
            if policy.matching in {"exact", "strict"}:
                patterns = [r"(?<!\w)" + re.escape(alias) + r"(?!\w)" for alias in (value.value, *value.synonyms)]
            else:
                patterns = [r"(?<!\w)" + re.escape(alias) + r"\w*" for alias in (value.value, *value.synonyms)]
            for pattern in [*patterns, *value.patterns]:
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    results.append(SlotValue(value.value, match.group(), frame, 1.0, match.start(), match.end()))
                    found_priority = value.priority
                    break
        return results

    @staticmethod
    def _match_to_known_value(span, entity, fuzzy_threshold=80.0, policy=None):
        policy = policy or ExtractionPolicy()
        if policy.matching == "strict":
            return match_known_name(span, entity, alias_allowed=policy.alias_allowed)
        span = _fold(span)
        for item in entity.values:
            if any(span == _fold(alias) for alias in (item.value, *item.synonyms)):
                return item
        if policy.matching != "fuzzy":
            return None
        try:
            from rapidfuzz import fuzz
        except ImportError:
            return None
        best, score = None, 0.0
        for item in entity.values:
            for alias in (item.value, *item.synonyms):
                similarity = fuzz.token_set_ratio(span, _fold(alias))
                if similarity > score:
                    best, score = item, similarity
        return best if score >= fuzzy_threshold else None

    def _normalize_ner_results(self, ner_results, entity, frame, policy=None):
        policy = policy or self.policies.get(entity.name, ExtractionPolicy())
        normalized = []
        for slot in ner_results:
            known = self._match_to_known_value(slot.raw_text, entity, policy=policy)
            if known is not None:
                normalized.append(replace(slot, text_value=known.value, description=frame))
            elif policy.allow_unknown:
                value = slot.text_value if policy.matching == "fuzzy" else slot.raw_text
                normalized.append(replace(slot, text_value=value, description=frame))
        return normalized


def _fold(value):
    return value.casefold().replace("ё", "е")


def _tokens(text):
    return list(re.finditer(r"\w+|[^\w\s]", text, re.UNICODE))
