# infrastructure/vector_repository.py
import json
import logging
from typing import List, Optional, Tuple, TYPE_CHECKING

from application.interfaces import IVectorRepository
from framework_domain.entity_types import ProcessedTicket, Entity
from infrastructure.local_models import local_model
from infrastructure.storage_schema import (
    VECTOR_COLLECTION,
    VECTOR_MODEL_NAME,
    VECTOR_CHUNK_SIZE,
    KNN_NEIGHBORS,
    ENTITY_COLLECTION,
    ENTITY_RETRIEVAL_TOP_K,
)

if TYPE_CHECKING:
    from application.interfaces import ITicketRepository

logger = logging.getLogger(__name__)


class ChromaVectorRepository(IVectorRepository):
    """
    Векторное хранилище на основе ChromaDB и модели BAAI/bge-m3.

    Содержит две коллекции:
      - tickets  (VECTOR_COLLECTION)  — тикеты для kNN классификации
      - entities (ENTITY_COLLECTION)  — значения EntityValue для Stage 1 retrieval слотов

    Формат метаданных и параметры модели определены в infrastructure/storage_schema.py.
    """

    def __init__(self, persist_directory: str = "./chroma_db"):
        import chromadb
        from chromadb.config import Settings

        self._client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )
        # Коллекция тикетов — для kNN классификации
        self._collection = self._client.get_or_create_collection(
            name=VECTOR_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        # Коллекция сущностей — для Stage 1 retrieval слотов
        self._entity_collection = self._client.get_or_create_collection(
            name=ENTITY_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        self._model = None  # ленивая загрузка

    def _get_model(self):
        """Ленивая загрузка модели — не грузим при старте если хранилище не используется."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Загрузка модели {VECTOR_MODEL_NAME}...")
            self._model = SentenceTransformer(local_model(VECTOR_MODEL_NAME), local_files_only=True)
            logger.info("Модель загружена.")
        return self._model

    def _encode(self, text: str) -> List[float]:
        """Кодирует текст в вектор. Размер чанка берётся из доменной схемы."""
        model  = self._get_model()
        chunk  = text[:VECTOR_CHUNK_SIZE]
        vector = model.encode(chunk, normalize_embeddings=True)
        return vector.tolist()

    def _slots_to_json(self, ticket: ProcessedTicket) -> str:
        """Сериализует слоты в JSON-строку согласно схеме VECTOR_METADATA_FIELDS."""
        all_slots = ticket.universal_slots + ticket.specific_slots
        slots = [
            {
                "entity_name": sv.description.entity.name,
                "text_value":  sv.text_value,
                "raw_text":    sv.raw_text,
                "score":       round(float(sv.score), 4),
            }
            for sv in all_slots
        ]
        return json.dumps(slots, ensure_ascii=False)

    # ── Коллекция тикетов ─────────────────────────────────────────────────────

    def add(self, ticket: ProcessedTicket, doc_id: str) -> None:
        vector   = self._encode(ticket.ticket_text)
        metadata = {
            "doc_id":        doc_id,
            "category_name": ticket.category.name,
            "ticket_text":   ticket.ticket_text[:VECTOR_CHUNK_SIZE],
            "slots_json":    self._slots_to_json(ticket),
        }
        self._collection.upsert(
            ids=[doc_id],
            embeddings=[vector],
            metadatas=[metadata],
        )

    def search(self, text: str, limit: int = 10) -> List[dict]:
        total = self._collection.count()
        if total == 0:
            return []

        vector  = self._encode(text)
        results = self._collection.query(
            query_embeddings=[vector],
            n_results=min(limit, total),
            include=["metadatas", "distances"],
        )

        docs = []
        for meta, distance in zip(results["metadatas"][0], results["distances"][0]):
            similarity = round(1.0 - distance / 2.0, 4)
            slots      = json.loads(meta.get("slots_json", "[]"))
            docs.append({
                "doc_id":           meta["doc_id"],
                "ticket_text":      meta["ticket_text"],
                "category_name":    meta["category_name"],
                "slots":            slots,
                "similarity_score": similarity,
            })

        return docs

    def delete(self, doc_id: str) -> bool:
        existing = self._collection.get(ids=[doc_id])
        if not existing["ids"]:
            return False
        self._collection.delete(ids=[doc_id])
        return True

    def count(self) -> int:
        return self._collection.count()

    def classify(self, text: str) -> Optional[Tuple[str, float]]:
        """
        kNN классификация по векторной базе тикетов.

        Алгоритм:
          1. Кодируем текст в вектор через bge-m3
          2. Находим KNN_NEIGHBORS ближайших тикетов в Chroma
          3. Голосуем по их category_name — каждый сосед даёт один голос
          4. Возвращаем победивший класс и долю его голосов как confidence

        Возвращает None если база пустая.
        """
        if self._collection.count() == 0:
            return None

        vector  = self._encode(text)
        n       = min(KNN_NEIGHBORS, self._collection.count())
        results = self._collection.query(
            query_embeddings=[vector],
            n_results=n,
            include=["metadatas"],
        )

        votes: dict = {}
        for meta in results["metadatas"][0]:
            cat = meta.get("category_name", "")
            votes[cat] = votes.get(cat, 0) + 1

        winner     = max(votes, key=lambda c: votes[c])
        confidence = round(votes[winner] / n, 4)
        return winner, confidence

    def import_from_elastic(self, ticket_repo: "ITicketRepository") -> int:
        """
        Читает все тикеты из ES через scroll и индексирует их в Chroma.
        Использует upsert — повторный импорт безопасен, дублей не будет.
        """
        from framework_domain.entity_types import (
            Category, SlotValue, SlotDescription, Entity, ProcessedTicket as PT
        )

        imported = 0
        total    = ticket_repo.get_total_count()
        logger.info(f"Импорт {total} тикетов из ES в Chroma...")

        # ES scroll через внутренний метод репозитория
        es   = ticket_repo.es
        idx  = ticket_repo.INDEX
        PAGE = 100

        resp = es.search(
            index=idx,
            query={"match_all": {}},
            size=PAGE,
            scroll="2m",
        )
        scroll_id = resp["_scroll_id"]

        while True:
            hits = resp["hits"]["hits"]
            if not hits:
                break

            for hit in hits:
                doc = hit["_source"]
                doc["_id"] = hit["_id"]
                try:
                    cat   = Category(name=doc["category_name"])
                    slots = [
                        SlotValue(
                            text_value  = s["text_value"],
                            raw_text    = s["raw_text"],
                            description = SlotDescription(entity=Entity(name=s["entity_name"])),
                            score       = s["score"],
                        )
                        for s in doc.get("slots", [])
                    ]
                    ticket = PT(
                        ticket_text      = doc["ticket_text"],
                        class_confidence = doc.get("class_confidence", 1.0),
                        universal_slots  = [],
                        specific_slots   = slots,
                        category         = cat,
                    )
                    self.add(ticket, doc_id=doc["_id"])
                    imported += 1
                except Exception as e:
                    logger.warning(f"Пропущен тикет {doc.get('_id')}: {e}")

            resp = es.scroll(scroll_id=scroll_id, scroll="2m")

        try:
            es.clear_scroll(scroll_id=scroll_id)
        except Exception:
            pass

        logger.info(f"Импорт завершён: {imported} тикетов добавлено в Chroma.")
        return imported

    # ── Коллекция сущностей ───────────────────────────────────────────────────

    def index_entities(self, entities: List[Entity]) -> int:
        """
        Индексирует все значения EntityValue из переданных сущностей.

        Для каждого EntityValue строится display_text = value + synonyms,
        затем кодируется в вектор и сохраняется с метаданными.
        Уникальный id = entity.name + "::" + ev.entity_code.code (или ev.value если code пустой).

        Возвращает количество проиндексированных значений.
        """
        indexed = 0
        for entity in entities:
            for ev in entity.values:
                # display_text — то по чему строится эмбеддинг:
                # объединяем value и все синонимы через пробел
                display_text = " ".join([ev.value] + ev.synonyms)
                vector       = self._encode(display_text)
                record_id    = f"{entity.name}::{ev.entity_code.code or ev.value}"
                metadata     = {
                    "entity_name":  entity.name,
                    "value":        ev.value,
                    "code":         ev.entity_code.code,
                    "display_text": display_text,
                }
                self._entity_collection.upsert(
                    ids=[record_id],
                    embeddings=[vector],
                    metadatas=[metadata],
                )
                indexed += 1

        logger.info(f"Проиндексировано {indexed} значений сущностей.")
        return indexed

    def search_entities(self, text: str, entity_name: Optional[str] = None) -> List[dict]:
        """
        Stage 1 retrieval — находит top-K кандидатов EntityValue для текста.

        entity_name — если передан, фильтрует результаты по конкретной сущности.
        Возвращает список кандидатов отсортированных по убыванию similarity_score:
          entity_name, value, code, display_text, similarity_score.
        """
        total = self._entity_collection.count()
        if total == 0:
            return []

        vector = self._encode(text)
        where  = {"entity_name": entity_name} if entity_name else None

        results = self._entity_collection.query(
            query_embeddings=[vector],
            n_results=min(ENTITY_RETRIEVAL_TOP_K, total),
            include=["metadatas", "distances"],
            where=where,
        )

        candidates = []
        for meta, distance in zip(results["metadatas"][0], results["distances"][0]):
            similarity = round(1.0 - distance / 2.0, 4)
            candidates.append({
                "entity_name":      meta["entity_name"],
                "value":            meta["value"],
                "code":             meta["code"],
                "display_text":     meta["display_text"],
                "similarity_score": similarity,
            })

        return candidates

    def count_entities(self) -> int:
        """Количество проиндексированных значений сущностей."""
        return self._entity_collection.count()