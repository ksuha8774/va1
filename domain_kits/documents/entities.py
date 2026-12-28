"""Словарь и сущности предметной области «Документы»."""

from domain.entity_types import *  # noqa: F403

from .regex_patterns import AMOUNT_REGEX, DATE_REGEX, TIME_REGEX, document_type_patterns


E_DOCUMENT_TYPE = Entity(
    name="DOCUMENT_TYPE",
    values=[
        EntityValue(
            value="платёжное поручение",
            synonyms=[
                "платежное поручение", "платёжного поручения", "платежного поручения",
                "платёжные поручения", "платежные поручения", "платёжных поручений",
                "платежных поручений", "платёжными поручениями", "платежными поручениями",
                "платёжному поручению", "платежному поручению", "платёжным поручениям",
                "платежным поручениям", "платёжном поручении", "платежном поручении",
                "платёжка", "платежка", "платёжку", "платежку", "платёжки", "платежки",
                "платёжек", "платежек", "платёжке", "платежке", "платёжкой", "платежкой",
                "платёжкам", "платежкам", "платёжками", "платежками", "платёжках", "платежках",
            ],
        ),
        EntityValue(
            value="договор",
            synonyms=[
                "договора", "договоры", "договоров", "договору", "договоре", "договором",
                "договорами", "договорах", "договорам",
            ],
        ),
        EntityValue(
            value="заявка",
            synonyms=[
                "заявку", "заявки", "заявок", "заявке", "заявкой", "заявками", "заявках",
                "заявкам",
            ],
        ),
    ],
    description=[
        InstructionDescription(description="Тип документа"),
    ],
)

_DOCUMENT_NUMBER_REGEX, _QUANTITY_REGEX = document_type_patterns(E_DOCUMENT_TYPE.values)

E_DOCUMENT_NUMBER = Entity(
    name="DOCUMENT_NUMBER",
    regex=_DOCUMENT_NUMBER_REGEX,
    description=[
        InstructionDescription(description="Номер или идентификатор документа"),
    ],
)

E_DATE = Entity(
    name="DATE",
    regex=list(DATE_REGEX),
    description=[
        InstructionDescription(description="Дата создания или оформления документа"),
    ],
)

E_TIME = Entity(
    name="TIME",
    regex=list(TIME_REGEX),
    description=[
        InstructionDescription(description="Время оформления документа или ограничение по времени"),
    ],
)

E_AMOUNT = Entity(
    name="AMOUNT",
    regex=list(AMOUNT_REGEX),
    description=[
        InstructionDescription(description="Денежная сумма"),
    ],
)

E_QUANTITY = Entity(
    name="QUANTITY",
    regex=_QUANTITY_REGEX,
    description=[
        InstructionDescription(description="Количество документов"),
    ],
)


S_DOCUMENT_TYPE = SlotDescription(E_DOCUMENT_TYPE)
S_DOCUMENT_NUMBER = SlotDescription(E_DOCUMENT_NUMBER)
S_DATE = SlotDescription(E_DATE)
S_TIME = SlotDescription(E_TIME)
S_AMOUNT = SlotDescription(E_AMOUNT)
S_QUANTITY = SlotDescription(E_QUANTITY)


# Preserve the existing imports of document slots.
DOCUMENT_TYPE = S_DOCUMENT_TYPE
DOCUMENT_NUMBER = S_DOCUMENT_NUMBER
DATE = S_DATE
TIME = S_TIME
AMOUNT = S_AMOUNT
QUANTITY = S_QUANTITY
