# infrastructure/storage_schema.py
"""
Схема хранения тикетов.
Описывает какие поля и типы данных составляют сохраняемый тикет.

Поддерживаемые доменные типы:
    "keyword"     — точное совпадение, не анализируется
    "text"        — полнотекстовый поиск с русским анализатором
    "text_search" — то же что "text", но дополнительно индексируется как keyword (subfield)
    "float"       — числовое поле с плавающей точкой
    "datetime"    — дата/время
    ("nested", fields_dict) — вложенный объект; fields_dict — схема вложенных полей

"""

# Название коллекции/индекса — логическое имя в домене
TICKET_COLLECTION = "ai_assistant_tickets"

# Схема вложенного объекта слота.
# Объявлена до TICKET_FIELDS, потому что на неё ссылается поле "slots".
SLOT_FIELDS = {
    "entity_name": "keyword",   # имя сущности (ACTION, DOCUMENT и т.д.)
    "text_value":  "text",      # нормализованное значение слота
    "raw_text":    "text",      # оригинальный текст из тикета
    "score":       "float",     # уверенность модели
    "slot_type":   "keyword",   # universal или specific
}

# Схема полей тикета — единственный источник правды о структуре документа.
TICKET_FIELDS = {
    "ticket_text":      "text_search",          # полнотекстовый поиск + keyword subfield
    "category_name":    "keyword",              # точное совпадение по классу
    "class_confidence": "float",                # уверенность классификатора
    "pipeline_mode":    "keyword",              # режим обработки
    "created_at":       "datetime",             # время создания записи
    "slots":            ("nested", SLOT_FIELDS),# список извлечённых слотов
}

# Название коллекции в ChromaDB
VECTOR_COLLECTION = "tickets"
 
# Конфигурация модели эмбеддингов.
VECTOR_MODEL_NAME = "BAAI/bge-m3"
VECTOR_DIMENSION  = 1024   # размерность эмбеддингов bge-m3
VECTOR_CHUNK_SIZE = 512    # оптимальный размер чанка по результатам исследования
 
# Метаданные которые хранятся рядом с каждым вектором.
# Chroma поддерживает только примитивы (str, int, float, bool) —
# поэтому слоты сериализуются в JSON-строку.
VECTOR_METADATA_FIELDS = {
    "doc_id":        str,   # идентификатор из ES (для синхронизации)
    "category_name": str,   # класс тикета
    "ticket_text":   str,   # текст тикета (обрезается до VECTOR_CHUNK_SIZE)
    "slots_json":    str,   # слоты в виде JSON-строки
}

# Количество ближайших соседей для голосования при kNN классификации
KNN_NEIGHBORS   = 5
 
# ── ChromaDB — коллекция сущностей ───────────────────────────────────────────
 
# Название коллекции сущностей в ChromaDB (для Stage 1 retrieval слотов)
ENTITY_COLLECTION = "entities"
 
# Метаданные которые хранятся рядом с каждым вектором сущности.
# Каждый вектор соответствует одному значению EntityValue (value + synonyms).
ENTITY_METADATA_FIELDS = {
    "entity_name":  str,   # имя сущности (ACTION, DOCUMENT и т.д.)
    "value":        str,   # нормализованное значение (EntityValue.value)
    "code":         str,   # код значения (EntityValue.code)
    "display_text": str,   # текст по которому строился эмбеддинг (value + synonyms)
}
 
# Количество кандидатов для Stage 1 retrieval перед CrossEncoder ранжированием
ENTITY_RETRIEVAL_TOP_K = 10
 
# ── CrossEncoder ─────────────────────────────────────────────────────────────
 
# Модель для CrossEncoder ранжирования кандидатов.
# DeepPavlov/rubert-base-cased рекомендована в исследовании для русскоязычных задач
# ранжирования и entity linking как base модель для дообучения.
CROSS_ENCODER_MODEL_NAME = "DeepPavlov/rubert-base-cased"
 
# Порог уверенности CrossEncoder — если score ниже, слот не извлекается.
# Значение подбирается на валидации после обучения.
CROSS_ENCODER_THRESHOLD = 0.7