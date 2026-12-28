"""Strict matching for names: inflection is allowed, fuzzy substitution is not."""
import re
from functools import lru_cache
from typing import Optional

from framework_domain.entity_types import Entity, EntityValue


WORD_PATTERN = re.compile(r"\w+(?:[-‐‑–]\w+)*", re.UNICODE)


@lru_cache(maxsize=1)
def get_morph():
    import pymorphy3

    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=16384)
def normalize_word(word: str) -> str:
    word = word.casefold().replace("ё", "е")
    parses = get_morph().parse(word)
    # Названия склоняются, но глагольный разбор омонима здесь не нужен.
    nominal = [parse for parse in parses if parse.tag.POS in {"NOUN", "ADJF", "ADJS", "NUMR"}]
    return (nominal[0] if nominal else parses[0]).normal_form


def normalize_name(text: str) -> str:
    return " ".join(normalize_word(m.group()) for m in WORD_PATTERN.finditer(text))


def nominal_alias(canonical: str, alias: str) -> bool:
    """Ограничить морфологическое расширение алиаса исходной частью речи."""
    original = WORD_PATTERN.findall(canonical)
    variant = WORD_PATTERN.findall(alias)
    if len(original) != len(variant):
        return True
    morph = get_morph()
    for source, replacement in zip(original, variant):
        def preferred(word):
            parses = morph.parse(word)
            nominal = [p for p in parses if p.tag.POS in {"NOUN", "ADJF", "ADJS", "NUMR"}]
            return (nominal or parses)[0]
        if preferred(source).tag.POS == "NOUN" and preferred(replacement).tag.POS in {"ADJF", "ADJS"}:
            return False
    return True


def match_known_name(text: str, entity: Entity, *, alias_allowed=None) -> Optional[EntityValue]:
    """Require the same complete words, allowing case and grammatical forms."""
    exact = " ".join(text.casefold().replace("ё", "е").split())
    for value in entity.values:
        if any(exact == " ".join(v.casefold().replace("ё", "е").split())
               for v in [value.value] + value.synonyms):
            return value

    normalized = normalize_name(text)
    if normalized:
        for value in entity.values:
            if any(normalized == normalize_name(v)
                   for v in [value.value] + value.synonyms
                   if alias_allowed is None or alias_allowed(value.value, v)):
                return value
    return None


def is_complete_span(text: str, start: int, end: int) -> bool:
    """Проверить, что границы интервала не разрезают слово."""
    if not 0 <= start < end <= len(text):
        return False
    if start and text[start - 1].isalnum() and text[start].isalnum():
        return False
    if end < len(text) and text[end - 1].isalnum() and text[end].isalnum():
        return False
    return True
