"""Дополнительное ограничение Д6 через штатный предметный постпроцессор."""
from fastapi import HTTPException

from application.slot_rules import apply_frame_rules


COMBINED_PARAMETERS = frozenset({"DOCUMENT_NUMBER", "DATE", "TIME", "AMOUNT"})


class DocumentSlotPostprocessor:
    def process(self, text, frame, slots):
        if frame.category.name == "Д6":
            accepted = apply_frame_rules(frame, slots, text=text, add_fixed=False)
            present = {slot.description.entity.name for slot in accepted}
            if len(present & COMBINED_PARAMETERS) < 2:
                raise HTTPException(422, "Для Д6 укажите минимум два условия: номер, дата, время или сумма.")
        return slots


def build_slot_rules(frames, files):
    return {}, DocumentSlotPostprocessor()
