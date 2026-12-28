# application/interfaces.py
from abc import ABC, abstractmethod
from typing import Tuple, List, Dict, Any, Optional
from framework_domain.entity_types import Frame, SlotValue, SlotDescription, ProcessedTicket

# ==========================================
# ИНТЕРФЕЙСЫ ДЛЯ ИНФЕРЕНСА
# ==========================================

class ITicketClassifier(ABC):
    """Интерфейс классификатора обращений"""
    @abstractmethod
    def classify(self, text: str) -> Tuple[Optional[str], float]:
        pass


class ProcessTextFromEntity(ABC):
    """
    Принимает текст и описание слота (сущность) и возвращает готовое значение.
    """
    @abstractmethod
    def __call__(self, text: str, frame: SlotDescription) -> List[SlotValue]:
        pass

class INerUniversalExtractor(ABC):
    """
    Для правой ветки: извлекает все слоты подряд без привязки к схеме (Фрейму).
    """
    @abstractmethod
    def extract_universal(self, text: str) -> List[SlotValue]:
        pass

class ISchemaRepository(ABC):
    @abstractmethod
    def get_schema(self) -> Dict[str, Frame]: pass

    @abstractmethod
    def get_frame(self, class_name: str) -> Optional[Frame]: pass

class ISlotExtractor(ABC):
    """
    Извлекает слоты из текста с привязкой к конкретной сущности.
    Единый интерфейс для GLiNER и BERT NER — замена прозрачна для use cases.
    """
    @abstractmethod
    def extract(self, text: str, slot: SlotDescription) -> List[SlotValue]:
        pass


# ==========================================
# ИНТЕРФЕЙС РЕПОЗИТОРИЯ ТИКЕТОВ (Elasticsearch)
# ==========================================

class ISlotPostprocessor(ABC):
    """Дополнительные правила предметной области после общего извлечения."""
    @abstractmethod
    def process(self, text: str, frame: Frame, slots: List[SlotValue]) -> List[SlotValue]:
        pass


class ITicketRepository(ABC):
    """
    Репозиторий для хранения и поиска обработанных тикетов.
    Реализуется через Elasticsearch (ElasticTicketRepository).
    """

    @abstractmethod
    def save(self, ticket: ProcessedTicket, pipeline_mode: str = "schema_driven") -> str:
        """Сохраняет обработанный тикет, возвращает ES-идентификатор."""
        pass

    @abstractmethod
    def search(
        self,
        query: str,
        class_name: Optional[str] = None,
        limit: int = 10,
    ) -> List[dict]:
        """Полнотекстовый поиск по тексту тикетов."""
        pass

    @abstractmethod
    def search_by_slot(
        self,
        entity_name: str,
        value: str,
        limit: int = 10,
    ) -> List[dict]:
        """Поиск тикетов по имени сущности и значению слота."""
        pass

    @abstractmethod
    def delete(self, doc_id: str) -> bool:
        """Удаляет тикет по id. Возвращает True если удалён, False если не найден."""
        pass

    @abstractmethod
    def find_similar(
        self,
        ticket: ProcessedTicket,
        exclude_id: Optional[str] = None,
        limit: int = 10,
        class_weight: float = 3.0,
        slot_weight: float = 2.0,
        text_weight: float = 1.0,
    ) -> List[dict]:
        """
        Многокритериальный поиск похожих тикетов.

        Критерии (складываются через bool.should, ES суммирует score):
          - класс (category_name)            — точное совпадение, вес class_weight
          - каждый слот (entity_name + text_value) — вес slot_weight
          - текст тикета                     — полнотекстовый,   вес text_weight

        exclude_id — исключить документ с этим _id (обычно сам тикет).
        Возвращает список документов с полями _id, _score, match_details.
        """
        pass

    @abstractmethod
    def get_stats(self) -> Dict[str, dict]:
        """Статистика по классам: {class_name: {count, avg_confidence}}."""
        pass

    @abstractmethod
    def get_total_count(self) -> int:
        """Общее количество тикетов в хранилище."""
        pass


# ==========================================
# ИНТЕРФЕЙС CROSS-ENCODER РАНКЕРА
# ==========================================

class ICrossEncoderRanker(ABC):
    """
    Stage 2 retrieval — ранжирует кандидатов EntityValue относительно текста запроса.

    Принимает текст тикета и список кандидатов из Stage 1 (search_entities),
    возвращает те же кандидаты отсортированные по релевантности с добавленным
    полем rank_score. Кандидаты ниже CROSS_ENCODER_THRESHOLD отфильтровываются.

    Архитектура входа (Cross-Encoder):
        [CLS] текст тикета [SEP] кандидат [SEP]
    """

    @abstractmethod
    def rank(self, text: str, candidates: List[dict]) -> List[dict]:
        """
        Ранжирует кандидатов по релевантности тексту.

        candidates — список словарей с полями entity_name, value, code,
                     display_text, similarity_score (результат search_entities).
        Возвращает отфильтрованный и отсортированный список с добавленным
        полем rank_score (float, выше = релевантнее).
        """
        pass

class IClassificationDatasetRepository(ABC):
    """Чтение датасета для классификатора"""
    @abstractmethod
    def load_data(self) -> Tuple[List[str], List[str]]:
        pass

class INerDatasetRepository(ABC):
    """Чтение датасета для NER"""
    @abstractmethod
    def load_data(self) -> List[Dict[str, Any]]:
        pass

class IModelTrainer(ABC):
    """Обучение классификатора"""
    @abstractmethod
    def train(self, texts: List[str], labels: List[str], output_dir: str):
        pass

class INerTrainer(ABC):
    """Обучение NER (как универсального, так и специфичного)"""
    @abstractmethod
    def train(self, dataset_records: List[Dict[str, Any]], output_dir: str):
        pass

# ==========================================
# ИНТЕРФЕЙС ВЕКТОРНОГО ХРАНИЛИЩА (ChromaDB)
# ==========================================
 
class IVectorRepository(ABC):
    """
    Репозиторий для семантического поиска тикетов на основе эмбеддингов.
    """
 
    @abstractmethod
    def add(self, ticket: ProcessedTicket, doc_id: str) -> None:
        """
        Кодирует текст тикета в вектор и сохраняет в базу.
        """
        pass
 
    @abstractmethod
    def search(self, text: str, limit: int = 10) -> List[dict]:
        """
        Семантический поиск по тексту запроса.
        """
        pass
 
    @abstractmethod
    def delete(self, doc_id: str) -> bool:
        """Удаляет вектор по doc_id. Возвращает True если удалён."""
        pass
 
    @abstractmethod
    def count(self) -> int:
        """Количество векторов в базе."""
        pass
 
    @abstractmethod
    def import_from_elastic(self, ticket_repo: "ITicketRepository") -> int:
        """
        Синхронизирует Chroma из ES — читает все тикеты и индексирует их.
        Возвращает количество добавленных векторов.
        """
        pass

    @abstractmethod
    def classify(self, text: str) -> Optional[Tuple[str, float]]:
        """
        kNN классификация текста по векторной базе тикетов.

        Находит KNN_NEIGHBORS ближайших тикетов, голосует по их category_name.
        Возвращает (category_name, confidence) где confidence = доля голосов
        победившего класса среди соседей.
        Возвращает None если база пустая.
        """
        pass

    @abstractmethod
    def index_entities(self, entities: List) -> int:
        """
        Индексирует все значения EntityValue из переданных сущностей.
        Возвращает количество проиндексированных значений.
        """
        pass

    @abstractmethod
    def search_entities(self, text: str, entity_name: Optional[str] = None) -> List[dict]:
        """
        Stage 1 retrieval — находит top-K кандидатов EntityValue для текста.

        entity_name — если передан, фильтрует по конкретной сущности.
        Возвращает список кандидатов с полями:
          entity_name, value, code, display_text, similarity_score.
        """
        pass

    @abstractmethod
    def count_entities(self) -> int:
        """Количество проиндексированных значений сущностей."""
        pass
