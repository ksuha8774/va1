"""Apply the declared rules of a frame to extracted slot values."""
from dataclasses import replace
import re

from application.interfaces import ISlotPostprocessor
from framework_domain.entity_types import SlotValue


def overlap(left, right):
    return (None not in (left.start, left.end, right.start, right.end)
            and left.start < right.end and right.start < left.end)


class FrameSlotPostprocessor(ISlotPostprocessor):
    def __init__(self, domain_processor=None):
        self.domain_processor = domain_processor

    def process(self, text, frame, slots):
        if self.domain_processor is not None:
            slots = self.domain_processor.process(text, frame, slots)
        return apply_frame_rules(frame, slots, text=text)


def apply_frame_rules(frame, slots, *, text=None, add_fixed=True, select_single=True):
    descriptions = {slot.entity.name: slot for slot in frame.slots}
    result = []
    for name, description in descriptions.items():
        rules = frame.slot_rules.get(name, {})
        fixed, allowed = rules.get("fixed_value"), rules.get("allowed_values")
        known = {value.value for value in description.entity.values}
        candidates = [replace(slot, description=description) for slot in slots
                      if slot.description.entity.name == name
                      and (fixed is None or str(slot.text_value).strip().casefold() == str(fixed).strip().casefold())
                      and (allowed is None or slot.text_value in allowed)
                      and (not rules.get("closed_dictionary") or slot.text_value in known
                           or _matches_regex(text, slot, description.entity.regex))]
        if not candidates and add_fixed and fixed is not None and (allowed is None or fixed in allowed):
            candidates = [SlotValue(str(fixed), "", description, 1.0)]
        result.extend(candidates)

    if not select_single:
        return result

    # Prefer better evidence when the frame explicitly forbids an overlap.
    # Try all admissible candidates before discarding alternatives under single.
    selected = []
    for index, slot in sorted(enumerate(result), key=lambda pair: -pair[1].score):
        name = slot.description.entity.name
        rules = frame.slot_rules.get(name, {})
        if any(_conflicts(frame.slot_rules, name, rules, slot, other) for _, other in selected):
            continue
        selected.append((index, slot))
    return [slot for _, slot in sorted(selected)]


def _conflicts(all_rules, name, rules, slot, other):
    other_name = other.description.entity.name
    if name == other_name:
        return bool(rules.get("single"))
    return overlap(slot, other) and (other_name in rules.get("exclusive_with", ())
                                    or name in all_rules.get(other_name, {}).get("exclusive_with", ()))


def _matches_regex(text, slot, patterns):
    return (text is not None and slot.start is not None and slot.end is not None
            and slot.text_value == text[slot.start:slot.end]
            and any((match.start(), match.end()) == (slot.start, slot.end)
                    for pattern in patterns for match in re.finditer(pattern, text, re.IGNORECASE)))
