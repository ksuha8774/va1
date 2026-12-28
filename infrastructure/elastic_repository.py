# infrastructure/elastic_repository.py
"""
Репозиторий для хранения обработанных тикетов в Elasticsearch.
Совместим с elasticsearch-py 8.x (без устаревшего параметра body=).
"""

from datetime import datetime
from typing import List, Optional, Dict

from elasticsearch import Elasticsearch, NotFoundError

from application.interfaces import ITicketRepository
from framework_domain.entity_types import ProcessedTicket
from infrastructure.elastic_config import INDEX_NAME, INDEX_SETTINGS, INDEX_MAPPINGS


class ElasticTicketRepository(ITicketRepository):

    INDEX = INDEX_NAME

    def __init__(self, host: str = "http://localhost:9200"):
        self.es = Elasticsearch(host)
        self._ensure_index()

    def _ensure_index(self) -> None:
        """Создаёт индекс с маппингом, если он ещё не существует."""
        if self.es.indices.exists(index=self.INDEX):
            return
        self.es.indices.create(
            index=self.INDEX,
            settings=INDEX_SETTINGS,
            mappings=INDEX_MAPPINGS,
        )
        print(f"[ES] Индекс '{self.INDEX}' создан")

    def save(self, ticket: ProcessedTicket, pipeline_mode: str = "schema_driven") -> str:
        slots = []
        for sv in ticket.universal_slots:
            slots.append({
                "entity_name": sv.description.entity.name,
                "text_value":  sv.text_value,
                "raw_text":    sv.raw_text,
                "score":       round(float(sv.score), 4),
                "slot_type":   "universal",
            })
        for sv in ticket.specific_slots:
            slots.append({
                "entity_name": sv.description.entity.name,
                "text_value":  sv.text_value,
                "raw_text":    sv.raw_text,
                "score":       round(float(sv.score), 4),
                "slot_type":   "specific",
            })

        result = self.es.index(
            index=self.INDEX,
            document={
                "ticket_text":      ticket.ticket_text,
                "category_name":    ticket.category.name,
                "class_confidence": round(float(ticket.class_confidence), 4),
                "pipeline_mode":    pipeline_mode,
                "slots":            slots,
                "created_at":       datetime.utcnow().isoformat(),
            },
        )
        doc_id: str = result["_id"]
        print(f"[ES] Тикет сохранён → id={doc_id}")
        return doc_id

    def search(
        self,
        query: str,
        class_name: Optional[str] = None,
        limit: int = 10,
    ) -> List[dict]:
        must: list = [{"match": {"ticket_text": query}}]
        if class_name:
            must.append({"term": {"category_name": class_name}})

        response = self.es.search(
            index=self.INDEX,
            query={"bool": {"must": must}},
            size=limit,
        )

        results = []
        for hit in response["hits"]["hits"]:
            doc = hit["_source"]
            doc["_id"]    = hit["_id"]
            doc["_score"] = round(hit["_score"], 3)
            results.append(doc)
        return results

    def search_by_slot(
        self,
        entity_name: str,
        value: str,
        limit: int = 10,
    ) -> List[dict]:
        response = self.es.search(
            index=self.INDEX,
            query={
                "nested": {
                    "path": "slots",
                    "query": {
                        "bool": {
                            "must": [
                                {"term":  {"slots.entity_name": entity_name}},
                                {"match": {"slots.text_value":  value}},
                            ]
                        }
                    },
                }
            },
            size=limit,
        )

        results = []
        for hit in response["hits"]["hits"]:
            doc = hit["_source"]
            doc["_id"] = hit["_id"]
            results.append(doc)
        return results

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
        Многокритериальный поиск похожих тикетов через bool.should.

        Каждый критерий добавляет score независимо — ES суммирует совпавшие.
        Итоговый score нормализуется на количество should-клозов, чтобы
        значение оставалось сопоставимым при разном числе слотов.

        Структура запроса:
          should:
            - term category_name          (boost = class_weight)
            - match ticket_text           (boost = text_weight)
            - nested slots: entity+value  (boost = slot_weight, по одному на слот)
          must_not:
            - ids: [exclude_id]           (исключаем сам тикет)
          minimum_should_match: 1         (хотя бы один критерий должен совпасть)
        """
        all_slots = ticket.universal_slots + ticket.specific_slots
        should: list = []

        # Критерий 1: совпадение класса
        should.append({
            "term": {
                "category_name": {
                    "value": ticket.category.name,
                    "boost": class_weight,
                }
            }
        })

        # Критерий 2: полнотекстовый по тексту тикета
        should.append({
            "match": {
                "ticket_text": {
                    "query": ticket.ticket_text,
                    "boost": text_weight,
                }
            }
        })

        # Критерий 3: по каждому слоту отдельно
        for sv in all_slots:
            should.append({
                "nested": {
                    "path": "slots",
                    "query": {
                        "bool": {
                            "must": [
                                {"term": {"slots.entity_name": sv.description.entity.name}},
                                {"match": {"slots.text_value": {
                                    "query": sv.text_value,
                                    "boost": slot_weight,
                                }}},
                            ]
                        }
                    },
                    "score_mode": "max",
                }
            })

        query: dict = {
            "bool": {
                "should": should,
                "minimum_should_match": 1,
            }
        }

        # Исключаем сам тикет
        if exclude_id:
            query["bool"]["must_not"] = [{"ids": {"values": [exclude_id]}}]

        response = self.es.search(
            index=self.INDEX,
            query=query,
            size=limit,
        )

        results = []
        total_clauses = len(should)
        for hit in response["hits"]["hits"]:
            doc = hit["_source"]
            doc["_id"]    = hit["_id"]
            doc["_score"] = round(hit["_score"], 3)

            # Поясняем что совпало: класс, текст, какие слоты
            match_details: dict = {}
            match_details["same_class"] = (
                doc.get("category_name") == ticket.category.name
            )
            matched_slots = []
            for sv in all_slots:
                for stored_slot in doc.get("slots", []):
                    if (stored_slot.get("entity_name") == sv.description.entity.name
                            and stored_slot.get("text_value", "").lower()
                                == sv.text_value.lower()):
                        matched_slots.append(sv.description.entity.name)
                        break
            match_details["matched_slots"] = matched_slots
            match_details["slot_match_ratio"] = (
                round(len(matched_slots) / len(all_slots), 2) if all_slots else 0.0
            )
            doc["match_details"] = match_details
            results.append(doc)

        return results

    def delete(self, doc_id: str) -> bool:
        try:
            self.es.delete(index=self.INDEX, id=doc_id)
            return True
        except NotFoundError:
            return False

    def get_by_id(self, doc_id: str) -> Optional[dict]:
        try:
            hit = self.es.get(index=self.INDEX, id=doc_id)
            doc = hit["_source"]
            doc["_id"] = hit["_id"]
            return doc
        except NotFoundError:
            return None

    def get_stats(self) -> Dict[str, dict]:
        response = self.es.search(
            index=self.INDEX,
            size=0,
            aggs={
                "by_class": {
                    "terms": {"field": "category_name", "size": 100},
                    "aggs": {
                        "avg_conf": {"avg": {"field": "class_confidence"}},
                    },
                }
            },
        )

        return {
            bucket["key"]: {
                "count":          bucket["doc_count"],
                "avg_confidence": round(bucket["avg_conf"]["value"] or 0.0, 3),
            }
            for bucket in response["aggregations"]["by_class"]["buckets"]
        }

    def get_total_count(self) -> int:
        return self.es.count(index=self.INDEX)["count"]