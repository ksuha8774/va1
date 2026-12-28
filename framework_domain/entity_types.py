# Общие информационные классы
from dataclasses import dataclass, field
from typing import List, Dict, Optional


# ==========================================
# 1. СТРУКТУРЫ ДАННЫХ
# ==========================================

@dataclass
class EntityCode:
    """
    код значения сущности для NER-разметки.
    Например: EntityCode("SF") даёт метки B-DOCUMENT_SF, I-DOCUMENT_SF.
    """
    code: str = ""   # метки (например SF, ACT, NAKL)

# Значение сущности
@dataclass
class EntityValue:
    """
    Одно конкретное значение сущности.
    """
    value: str                                                      # значение сущности
    entity_code: EntityCode = field(default_factory=EntityCode)     # код для разметки классификатора BERT
    synonyms: List[str] = field(default_factory=list)               # список синонимов
    patterns: List[str] = field(default_factory=list)               # список регулярных выражений
    priority: int = 1                                               # приоритет поиска значения
    # data: Dict = field(default_factory=dict)                      # метаданные (не используется)

@dataclass
class InstructionDescription:
    """
    Инструкция для нейросети, описывающая, что именно нужно найти в тексте.
    """ 
    description: str       # текстовое описание для извлечения значения сущности
    priority: int = 1      # приоритет инструкции

@dataclass
class Category:
    """
    Категория обращения. Хранит имя класса и обучающие фразы —
    примеры текстов тикетов, относящихся к данному классу.
    Используется как источник обучающих данных для классификатора.
    """
    name: str                                                  # название класса (совпадает с ключом CLASS_SCHEMA)
    phrases: List[str] = field(default_factory=list)           # обучающие тексты тикетов данной категории
    description: str = ""                                      # человекочитаемое описание класса проблемы
    training_phrases: List["TrainingPhrase"] = field(default_factory=list, repr=False)

# сущность
@dataclass
class Entity:
    """
    Сущность
    """
    name: str                                                               # имя сущности
    values: List[EntityValue] = field(default_factory=list)                 # список конкретных значений сущности
    regex: List[str] = field(default_factory=list)                          # регулярные выражения для всей сущности
    # gliner_label: str = ""  # читаемое описание для GLiNER 
    description: List[InstructionDescription] = field(default_factory=list) # текстовое описание для GLiNER 
    training_phrases: List["EntityTrainingExample"] = field(default_factory=list, repr=False, compare=False)


@dataclass
class TrainingMention:
    """Размеченный фрагмент: исходные границы и ссылка на сущность модели."""
    entity: Entity
    start: int
    end: int
    entity_code: EntityCode = field(default_factory=EntityCode)

    @property
    def label(self) -> str:
        return self.entity.name + ("_" + self.entity_code.code if self.entity_code.code else "")


@dataclass
class TrainingPhrase:
    """Фраза категории. Неизвестная разметка отличается от проверенного O."""
    text: str
    tokens: List[str]
    mentions: List[TrainingMention] = field(default_factory=list)
    annotated_entities: List[str] = field(default_factory=list)
    sources: List[str] = field(default_factory=list)
    category_origin: str = "explicit"


@dataclass
class EntityTrainingExample:
    """Индекс употреблений Entity с категорией и ID исходной обучающей фразы."""
    category_name: str
    phrase_id: str
    text: str
    start: int
    end: int
    entity_code: EntityCode = field(default_factory=EntityCode)

# описание(оболочка слота)
@dataclass
class SlotDescription:
    """
    Описание(оболочка слота)
    """
    entity: Entity    # ссылка на объект сущности

# Значение слота
@dataclass
class SlotValue:
    text_value: str                             # нормализованное значение (EntityValue.value)
    raw_text: str                               # оригинальный текст из сообщения пользователя
    description: SlotDescription                # ссылка на описание слота
    score: float                                # уверенность алгоритма с извлеченном значении
    start: Optional[int] = None                 # границы фрагмента в исходном тексте
    end: Optional[int] = None                   # правая граница не включается
    # data: Dict = field(default_factory=dict)  # метаданные (не используется)

# Набор слотов
@dataclass
class Frame:
    """
    Шаблон ожидаемых данных (слотов) для конкретного класса проблемы.
    """
    slots: List[SlotDescription]                # список слотов, подлежащих извлечению для данного фрейма
    category: Optional[Category] = None         # необязательна: класс проблемы задаётся ключом CLASS_SCHEMA
    # Правила постобработки слотов конкретного Frame.
    #
    # Пример:
    # {
    #     "MODALITY": {
    #         "single": True,
    #         "fixed_value": "гео",
    #     },
    #     "LOCATION": {
    #         "single": True,
    #     }
    # }
    slot_rules: Dict[str, Dict] = field(default_factory=dict)

    @property
    def training_phrases(self) -> List[TrainingPhrase]:
        return self.category.training_phrases if self.category else []
# Запись описаний для одного слота.
# Используется подсистемой генерации — результат сразу совместим
# с Entity.description, не требует преобразования.
@dataclass
class SlotDescriptionRecord:
    slot_name: str                                                      # имя сущности (например, "ACTION")
    descriptions: List[InstructionDescription] = field(default_factory=list)


# Финальное представление обращения
@dataclass
class MessageNode:
    """Узел истории переписки по тикету."""
    text:      str = ""
    sender:    str = ""
    timestamp: str = ""


@dataclass
class Ticket:
    """
    Входящий тикет из внешней системы.
    Представляет сырые данные ДО обработки NLU-системой.

    Отличие от ProcessedTicket:
      - Ticket          — входные данные (что пришло из внешней системы)
      - ProcessedTicket — результат классификации и NER
    """
    ticket_id:       str
    datetime:        str
    software:        str
    config:          str
    department:      str
    request_text:    str
    message_history: List[MessageNode] = field(default_factory=list)


@dataclass
class ProcessedTicket:
    """
    Итоговый объект, представляющий результат работы всей подсистемы классификации.
    """
    ticket_text: str                            # текст обращения пользователя
    class_confidence: float                     # уверенность классификатора в предсказанном классе
    universal_slots: List[SlotValue]            # найденные универсальные слоты
    specific_slots: List[SlotValue]             # найденные специфичные слоты
    category: Category                          # категория обращения

# ==========================================
# КЛАССЫ ПОДСИСТЕМЫ ГЕНЕРАЦИИ ДАННЫХ
# ==========================================

@dataclass
class SlotAnnotation:
    """Разметка слотов одного текста в формате BIO."""
    tokens: List[str]
    labels: List[str]

    def __post_init__(self):
        if len(self.tokens) != len(self.labels):
            raise ValueError(
                f"Длина tokens ({len(self.tokens)}) "
                f"не совпадает с длиной labels ({len(self.labels)})"
            )

    def labeled_pairs(self) -> List[tuple]:
        return list(zip(self.tokens, self.labels))

    def slot_spans(self) -> List[dict]:
        spans = []
        current_slot = None
        current_tokens = []
        for token, label in zip(self.tokens, self.labels):
            if label.startswith("B-"):
                if current_slot:
                    spans.append({"slot": current_slot, "tokens": current_tokens})
                current_slot = label[2:]
                current_tokens = [token]
            elif label.startswith("I-") and current_slot:
                current_tokens.append(token)
            else:
                if current_slot:
                    spans.append({"slot": current_slot, "tokens": current_tokens})
                    current_slot = None
                    current_tokens = []
        if current_slot:
            spans.append({"slot": current_slot, "tokens": current_tokens})
        return spans


BioRecord = SlotAnnotation  # псевдоним для обратной совместимости


@dataclass
class DataRecord:
    """Единица обучающего датасета — тикет с разметкой слотов."""
    text: str
    class_name: str
    annotation: SlotAnnotation


@dataclass
class GenerationRequirements:
    """
    Полная спецификация параметров генерации данных для передачи в Use Case.
    Слоты берутся напрямую из Entity основного домена — единственный источник истины.
    """
    classes: List[str]
    slots: List[Entity]
    system_prompt: str
    tickets_per_batch: int = 5
    temperature: float = 0.85
    output_mode: str = "tickets"

__all__ = ['EntityCode', 'EntityValue', 'InstructionDescription', 'Category', 'Entity', 'TrainingMention', 'TrainingPhrase', 'EntityTrainingExample', 'SlotDescription', 'SlotValue', 'Frame', 'SlotDescriptionRecord', 'MessageNode', 'Ticket', 'ProcessedTicket', 'SlotAnnotation', 'DataRecord', 'GenerationRequirements', 'BioRecord']
