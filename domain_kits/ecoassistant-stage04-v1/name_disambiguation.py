"""Keep biological names out of geographical extraction."""
import re
from typing import List

from domain.entities import SlotDescription, SlotValue
from framework_domain.bio_conversion import TOKEN_PATTERN
from infrastructure.name_normalization import (
    WORD_PATTERN, get_morph, is_complete_span, match_known_name, nominal_alias,
)
from .object_catalog import legacy_ecology


_PLACE_PREFIX = re.compile(
    r"(?:\b(?:в|во|на|у|около|возле|близ|под|из|до|к|по|за)|\bрядом\s+с)\s+$",
    re.IGNORECASE,
)


def territorial_context(text, start):
    return start is not None and bool(_PLACE_PREFIX.search(text[:start]))


def location_input(text: str, *, catalog=None) -> str:
    """Hide verified species names from LOCATION NER, preserving all offsets."""
    catalog = catalog if catalog is not None else legacy_ecology()[0]
    characters = list(text)
    for start, end in catalog.find_object_spans(text, biological_only=True):
        characters[start:end] = " " * (end - start)
    return "".join(characters)


def fallback_locations(text: str, slot_description: SlotDescription, *, catalog=None):
    """Recover explicit geographical nouns missed by NER, without fuzzy stems.

    Require the leading morphological analysis to be a geographical NOUN and
    a locative preposition. An adjective like 'байкальском' is not enough.
    """
    model_text = location_input(text, catalog=catalog)
    result = []
    for word in WORD_PATTERN.finditer(model_text):
        if not territorial_context(text, word.start()):
            continue
        analysis = get_morph().parse(word.group())[0]
        if analysis.tag.POS != "NOUN" or "Geox" not in analysis.tag:
            continue
        raw = text[word.start():word.end()]
        known = match_known_name(raw, slot_description.entity, alias_allowed=nominal_alias)
        result.append(SlotValue(
            text_value=known.value if known else raw,
            raw_text=raw, description=slot_description, score=1.0,
            start=word.start(), end=word.end(),
        ))
    return result


def source_spans(text: str, slot: SlotValue):
    tokens = list(TOKEN_PATTERN.finditer(text))
    starts = {token.start() for token in tokens}
    ends = {token.end() for token in tokens}
    if slot.start is not None and slot.end is not None:
        if (slot.start in starts and slot.end in ends
                and is_complete_span(text, slot.start, slot.end)
                and text[slot.start:slot.end].strip(" .,:-").casefold()
                == slot.raw_text.strip(" .,:-").casefold()):
            return [(slot.start, slot.end)]
        return []
    if not slot.raw_text.strip():
        return []
    pattern = re.compile(re.escape(slot.raw_text.strip()), re.IGNORECASE)
    return [(match.start(), match.end()) for match in pattern.finditer(text)
            if match.start() in starts and match.end() in ends
            and is_complete_span(text, match.start(), match.end())]


def filter_name_spans(text: str, slots: List[SlotValue], entity_name: str, *, catalog=None, location=None):
    """Require source evidence and reject LOCATION overlapping a species.

    Check occurrences, rather than text values: the same word can legitimately
    occur again elsewhere in the request as a geographical name.
    """
    if catalog is None:
        catalog, location = legacy_ecology()
    protected = catalog.find_object_spans(text, biological_only=True) if entity_name == "LOCATION" else []
    result = []
    for slot in slots:
        if not slot.raw_text.strip():
            continue
        is_place_name = (entity_name == "OBJECT_NAME"
                         and match_known_name(slot.raw_text, location, alias_allowed=nominal_alias))
        for start, end in source_spans(text, slot):
            if is_place_name and (not catalog.get_object_type(slot.raw_text)
                                  or territorial_context(text, start)):
                continue
            if any(start < object_end and object_start < end
                   for object_start, object_end in protected):
                continue
            slot.start, slot.end = start, end
            result.append(slot)
            break
    return result
