from domain.entities import Entity, EntityValue, SlotDescription

DOCUMENT = SlotDescription(Entity("DOCUMENT_TYPE", [EntityValue("платёжное поручение")]))
NUMBER = SlotDescription(Entity("DOCUMENT_NUMBER", regex=[r"(?<=№ )\d+\b"]))
DATE = SlotDescription(Entity("DOCUMENT_DATE", regex=[r"\b\d{2}\.\d{2}\.\d{4}\b"]))
TOTAL = SlotDescription(Entity("AMOUNT", regex=[r"\b\d{1,3}(?: \d{3})*,\d{2} ₽"]))
PROJECT = SlotDescription(Entity("OBJECT_NAME", [EntityValue("Север"), EntityValue("Юг")]))
