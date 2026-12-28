"""Explicit extraction and postprocessing rules for the ecological domain."""
from dataclasses import replace
from functools import partial
import re

from application.interfaces import ISlotPostprocessor
from application.slot_rules import apply_frame_rules, overlap
from domain.entities import SlotValue
from infrastructure.extractors import ExtractionPolicy, SmartEntityExtractor
from .name_disambiguation import fallback_locations, filter_name_spans, location_input, territorial_context
from infrastructure.name_normalization import match_known_name, nominal_alias
from .object_catalog import SpeciesCatalog, legacy_ecology


def build_slot_rules(frames, files):
    entities = {slot.entity.name: slot.entity for frame in frames for slot in frame.slots}
    catalog = SpeciesCatalog(files[0], entities["OBJECT_NAME"])
    return ecological_extraction_policies(catalog, entities["LOCATION"]), EcoSlotPostprocessor(catalog)


def ecological_extraction_policies(catalog=None, location=None):
    if catalog is None:
        catalog, location = legacy_ecology()

    def filter_spans(text, description, candidates):
        return filter_name_spans(text, candidates, description.entity.name,
                                 catalog=catalog, location=location)

    return {
        "OBJECT_NAME": ExtractionPolicy(
            sources=("regex", "ner"), matching="strict", supplement_dictionary=True, filter_spans=filter_spans),
        "LOCATION": ExtractionPolicy(
            sources=("regex", "ner", "dictionary"), matching="strict", alias_allowed=nominal_alias,
            prepare_text=partial(location_input, catalog=catalog), filter_spans=filter_spans,
            fallback=partial(fallback_locations, catalog=catalog)),
        "FEATURE": ExtractionPolicy(sources=("regex", "ner", "dictionary"), allow_unknown=False),
    }


class EcoSlotPostprocessor(ISlotPostprocessor):
    def __init__(self, catalog=None):
        self.catalog = catalog if catalog is not None else legacy_ecology()[0]
        self.feature_lookup = SmartEntityExtractor(None, {
            "FEATURE": ExtractionPolicy(sources=("dictionary",), matching="strict"),
        })

    def validate_names(self, frame, slots):
        validated = []
        for slot in slots:
            rules = frame.slot_rules.get(slot.description.entity.name, {})
            if rules.get("validate") != "object_catalog":
                validated.append(slot)
                continue
            name = self.catalog.find_longest_object_prefix(slot.raw_text or slot.text_value)
            if name:
                value = match_known_name(name, slot.description.entity)
                end = slot.start + len(name) if slot.start is not None else None
                validated.append(replace(slot, raw_text=name, end=end, text_value=value.value if value else name))
        return validated

    def process(self, text, frame, slots):
        descriptions = {slot.entity.name: slot for slot in frame.slots}
        validated = self.validate_names(frame, slots)
        self._apply_contextual_aliases(text, descriptions, validated)
        eligible = apply_frame_rules(frame, validated, text=text, add_fixed=False, select_single=False)
        feature = descriptions.get("FEATURE")
        allowed = frame.slot_rules.get("FEATURE", {}).get("allowed_values")
        if feature is not None and allowed is not None and not any(
                slot.description.entity.name == "FEATURE" for slot in eligible):
            values = [value for value in feature.entity.values if value.value in allowed]
            restricted = replace(feature, entity=replace(feature.entity, values=values))
            eligible.extend(self.feature_lookup(text, restricted))
        names = [slot for slot in eligible if slot.description.entity.name == "OBJECT_NAME"]
        places = [slot for slot in eligible if slot.description.entity.name == "LOCATION"]
        names = [slot for slot in names if not (
            self.catalog.get_object_type(slot.text_value) == "достопримечательность"
            and territorial_context(text, slot.start)
            and any(overlap(slot, place) for place in places)
        )]
        result = [slot for slot in eligible if slot.description.entity.name not in {"OBJECT_NAME", "LOCATION"}]

        if frame.slot_rules.get("OBJECT_NAME", {}).get("single"):
            selected = [max(names, key=lambda slot: slot.score)] if names else []
        else:
            selected = sorted(names, key=lambda slot: (
                self.catalog.get_object_type(slot.text_value) != "услуга", slot.text_value.casefold(),
            ))

        result.extend(selected)
        result.extend(place for place in places if not any(overlap(place, name) for name in selected))
        type_slot = descriptions.get("OBJECT_TYPE")
        primary = selected[0] if selected else None
        if (type_slot is not None and primary is not None
                and "fixed_value" not in frame.slot_rules.get("OBJECT_TYPE", {})
                and not any(slot.description.entity.name == "OBJECT_TYPE" for slot in result)):
            kind = self.catalog.get_object_type(primary.text_value)
            if kind:
                result.append(SlotValue(kind, primary.raw_text, type_slot, 1.0))
        return result

    @staticmethod
    def _apply_contextual_aliases(text, descriptions, slots):
        for name in ("OBJECT_NAME", "LOCATION"):
            description = descriptions.get(name)
            if description is None:
                continue
            for item in description.entity.values:
                for pattern in item.patterns:
                    for match in re.finditer(pattern, text, re.IGNORECASE):
                        candidate = SlotValue(item.value, match.group(), description, 1.0,
                                              match.start(), match.end())
                        if any(existing.description.entity.name == name
                               and existing.text_value == item.value and overlap(existing, candidate)
                               for existing in slots):
                            continue
                        slots.append(candidate)


def cleanup_slots(frame, slots):
    """Compatibility entry point for explicit ecological name validation."""
    return apply_frame_rules(frame, EcoSlotPostprocessor().validate_names(frame, slots))
