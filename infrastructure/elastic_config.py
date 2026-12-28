# infrastructure/elastic_config.py
"""
Конфигурация Elasticsearch — перевод доменной схемы в ES-маппинг.
Маппинг строится динамически через _build_properties().
"""

from infrastructure.storage_schema import TICKET_COLLECTION, TICKET_FIELDS

INDEX_NAME = TICKET_COLLECTION

INDEX_SETTINGS = {
    "analysis": {
        "analyzer": {
            "russian": {
                "type":      "custom",
                "tokenizer": "standard",
                "filter":    ["lowercase", "russian_stop", "russian_stemmer"],
            }
        },
        "filter": {
            "russian_stop":    {"type": "stop",    "stopwords": "_russian_"},
            "russian_stemmer": {"type": "stemmer", "language":  "russian"},
        }
    }
}

# Соответствие доменных типов ES-типам.
# "text" и "text_search" оба используют русский анализатор;
# "text_search" дополнительно создаёт .keyword subfield для точной фильтрации.
_DOMAIN_TO_ES = {
    "keyword":     {"type": "keyword"},
    "float":       {"type": "float"},
    "datetime":    {"type": "date"},
    "text":        {"type": "text", "analyzer": "russian"},
    "text_search": {
        "type":     "text",
        "analyzer": "russian",
        "fields":   {"keyword": {"type": "keyword", "ignore_above": 512}},
    },
}


def _build_properties(fields: dict) -> dict:
    """
    Строит ES-свойства из доменной схемы полей.
    Поддерживает два формата значений в схеме:
      - строка:"keyword" | "text" | "text_search" | "float" | "datetime"
      - кортеж ("nested", {nested_fields_dict}): вложенный объект
    """
    properties = {}
    for field_name, field_type in fields.items():
        if isinstance(field_type, tuple):
            kind, nested_fields = field_type
            if kind != "nested":
                raise ValueError(f"Неизвестный составной тип '{kind}' для поля '{field_name}'")
            properties[field_name] = {
                "type":       "nested",
                "properties": _build_properties(nested_fields),
            }
        else:
            mapping = _DOMAIN_TO_ES.get(field_type)
            if mapping is None:
                raise ValueError(f"Неизвестный доменный тип '{field_type}' для поля '{field_name}'")
            properties[field_name] = mapping
    return properties


INDEX_MAPPINGS = {"properties": _build_properties(TICKET_FIELDS)}