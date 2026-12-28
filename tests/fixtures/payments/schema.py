from domain.entities import Category, Frame
from .entities import DATE, DOCUMENT, NUMBER, PROJECT, TOTAL

QUERY = "Покажи платёжное поручение № 0010 от 15.11.2026 на 12 500,50 ₽ по проекту Север"
CLASS_SCHEMA = [
    Frame([DOCUMENT, NUMBER, DATE, TOTAL, PROJECT],
          Category("payment_find", [QUERY], "Поиск платёжного документа"),
          {"DOCUMENT_NUMBER": {"single": True},
           "OBJECT_NAME": {"allowed_values": ["Север"], "closed_dictionary": True, "single": True}}),
    Frame([PROJECT], Category("project_list", ["Перечисли документы проекта Север"], "Список документов проекта")),
]
