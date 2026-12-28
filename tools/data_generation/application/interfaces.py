# tools/data_generation/application/interfaces.py
from abc import ABC, abstractmethod
from typing import List, Dict
from framework_domain.entity_types import DataRecord, SlotDescriptionRecord, GenerationRequirements, Entity, SlotAnnotation

# BioRecord — псевдоним SlotAnnotation, определён в generation domain
BioRecord = SlotAnnotation


class ILLMClient(ABC):
    """Абстракция LLM"""
    @abstractmethod
    def complete(self, system_prompt: str, user_prompt: str, temperature: float) -> str:
        pass

class IPromptBuilder(ABC):
    """Строит промпт пользователя из требований"""
    @abstractmethod
    def build_tickets_prompt(self, n: int, requirements: GenerationRequirements) -> str:
        pass

    @abstractmethod
    def build_value_tickets_prompt(self, n: int, requirements, entity, ev) -> str:
        """Строит промпт для генерации тикетов на конкретное значение Entity."""
        pass

    @abstractmethod
    def build_synonyms_prompt(self, entity: Entity) -> str:
        pass

    @abstractmethod
    def build_descriptions_prompt(self, entity: Entity) -> str:
        """
        Строит промпт для генерации InstructionDescription одного слота.
        Результат совместим с Entity.description подсистемы классификации.
        """
        pass

    @abstractmethod
    def build_cross_encoder_prompt(self, entity: Entity, n_per_value: int) -> str:
        """
        Строит промпт для генерации пар (query, candidate, label) для CrossEncoder.
        Для каждого EntityValue генерирует позитивные (label=1) и негативные (label=0) примеры.
        """
        pass

class IDatasetRepository(ABC):
    """Чтение и запись датасета тикетов"""
    @abstractmethod
    def load(self) -> List[DataRecord]:
        pass
    @abstractmethod
    def save(self, records: List[DataRecord]) -> None:
        pass

class ISynonymsRepository(ABC):
    """Хранение и загрузка синонимов в формате {slot_name: {base_value: [synonyms]}}."""
    @abstractmethod
    def load(self) -> Dict[str, Dict[str, List[str]]]:
        pass
    @abstractmethod
    def save(self, synonyms: Dict[str, Dict[str, List[str]]]) -> None:
        pass

class IDescriptionsRepository(ABC):
    """Хранение и загрузка записей описаний слотов."""
    @abstractmethod
    def load(self) -> List[SlotDescriptionRecord]:
        pass
    @abstractmethod
    def save(self, records: List[SlotDescriptionRecord]) -> None:
        pass

class IRequirementsLoader(ABC):
    """Загружает GenerationRequirements из внешнего источника (JSON, БД и т.д.)"""
    @abstractmethod
    def load(self) -> GenerationRequirements:
        pass

class IBioTagger(ABC):
    """Интерфейс разметчика слотов в формате BIO."""
    @abstractmethod
    def tag(self, text: str, slots: dict) -> BioRecord:
        pass

class ICrossEncoderDatasetRepository(ABC):
    """Хранение и загрузка датасета пар для обучения CrossEncoder."""
    @abstractmethod
    def load(self) -> List[Dict]:
        """
        Возвращает список записей вида:
        {"query": str, "candidate": str, "entity_name": str, "label": int}
        label=1 — кандидат подходит, label=0 — не подходит.
        """
        pass

    @abstractmethod
    def save(self, records: List[Dict]) -> None:
        pass