# infrastructure/json_ticket_repository.py
"""
JSON-хранилище тикетов — дублирует ElasticTicketRepository.

Хранит документы в файле tickets_history.json в корне проекта.
Структура каждого документа идентична тому что пишется в ES:
  {
    "_id":              "uuid",
    "ticket_text":      "...",
    "class_confidence": 0.95,
    "pipeline_mode":    "schema_driven",
    "category_name":    "...",
    "created_at":       "2026-05-08T12:00:00",
    "slots": [
      {"entity_name": "ACTION", "text_value": "провести",
       "raw_text": "провести", "score": 0.99, "slot_type": "specific"},
      ...
    ]
  }
"""

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict

from application.interfaces import ITicketRepository
from framework_domain.entity_types import ProcessedTicket


class JsonTicketRepository(ITicketRepository):

    def __init__(self, path: str = None):
        if path is None:
            # По умолчанию — рядом с проектом
            project_root = Path(__file__).parents[1]
            path = str(project_root / "tickets_history.json")
        self.path = Path(path)
        self._ensure_file()

    def _ensure_file(self) -> None:
        if not self.path.exists():
            self.path.write_text("[]", encoding="utf-8")

    def _load(self) -> List[dict]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []

    def _save_all(self, records: List[dict]) -> None:
        self.path.write_text(
            json.dumps(records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _build_document(self, ticket: ProcessedTicket, pipeline_mode: str) -> dict:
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
        return {
            "_id":              str(uuid.uuid4()),
            "ticket_text":      ticket.ticket_text,
            "category_name":    ticket.category.name,
            "class_confidence": round(float(ticket.class_confidence), 4),
            "pipeline_mode":    pipeline_mode,
            "slots":            slots,
            "created_at":       datetime.utcnow().isoformat(),
        }

    # ── Запись ────────────────────────────────────────────────────────────

    def save(self, ticket: ProcessedTicket, pipeline_mode: str = "schema_driven") -> str:
        doc = self._build_document(ticket, pipeline_mode)
        records = self._load()
        records.append(doc)
        self._save_all(records)
        return doc["_id"]

    # ── Поиск ─────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        class_name: Optional[str] = None,
        limit: int = 10,
    ) -> List[dict]:
        """Простой поиск по подстроке в ticket_text."""
        query_lower = query.lower()
        results = []
        for doc in reversed(self._load()):
            if query_lower not in doc.get("ticket_text", "").lower():
                continue
            if class_name and doc.get("category_name") != class_name:
                continue
            results.append(doc)
            if len(results) >= limit:
                break
        return results

    def search_by_slot(
        self,
        entity_name: str,
        value: str,
        limit: int = 10,
    ) -> List[dict]:
        """Поиск тикетов где слот entity_name содержит value."""
        value_lower = value.lower()
        results = []
        for doc in reversed(self._load()):
            for slot in doc.get("slots", []):
                if (slot.get("entity_name") == entity_name
                        and value_lower in slot.get("text_value", "").lower()):
                    results.append(doc)
                    break
            if len(results) >= limit:
                break
        return results

    def delete(self, doc_id: str) -> bool:
        records = self._load()
        new_records = [r for r in records if r.get("_id") != doc_id]
        if len(new_records) == len(records):
            return False
        self._save_all(new_records)
        return True

    def get_by_id(self, doc_id: str) -> Optional[dict]:
        for doc in self._load():
            if doc.get("_id") == doc_id:
                return doc
        return None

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
        Упрощённая реализация для JSON-хранилища.
        Фильтрует по классу, затем считает пересечение слотов.
        Не вычисляет взвешенный score — просто сортирует по количеству совпавших слотов.
        """
        all_slots = ticket.universal_slots + ticket.specific_slots
        slot_index = {
            sv.description.entity.name: sv.text_value.lower()
            for sv in all_slots
        }

        candidates = []
        for doc in reversed(self._load()):
            if exclude_id and doc.get("_id") == exclude_id:
                continue

            matched_slots = []
            for stored in doc.get("slots", []):
                name = stored.get("entity_name")
                val  = stored.get("text_value", "").lower()
                if name in slot_index and slot_index[name] == val:
                    matched_slots.append(name)

            same_class = doc.get("category_name") == ticket.category.name
            score = (
                (class_weight if same_class else 0.0)
                + slot_weight * len(matched_slots)
                + (text_weight if ticket.ticket_text[:30].lower()
                   in doc.get("ticket_text", "").lower() else 0.0)
            )
            if score == 0:
                continue

            doc["_score"] = round(score, 3)
            doc["match_details"] = {
                "same_class":        same_class,
                "matched_slots":     matched_slots,
                "slot_match_ratio":  round(len(matched_slots) / len(all_slots), 2)
                                     if all_slots else 0.0,
            }
            candidates.append(doc)

        candidates.sort(key=lambda d: d["_score"], reverse=True)
        return candidates[:limit]

    def get_stats(self) -> Dict[str, dict]:
        """Агрегация по классам — аналог ES terms + avg aggregation."""
        from collections import defaultdict
        buckets: Dict[str, List[float]] = defaultdict(list)
        for doc in self._load():
            cls = doc.get("category_name")
            if cls:
                buckets[cls].append(doc.get("class_confidence", 0.0))
        return {
            cls: {
                "count":          len(confs),
                "avg_confidence": round(sum(confs) / len(confs), 3) if confs else 0.0,
            }
            for cls, confs in buckets.items()
        }

    def get_total_count(self) -> int:
        return len(self._load())

    def export_from_elastic(self, elastic_repo) -> int:
        """
        Полностью перезаписывает JSON из Elasticsearch.
        Выгружает все документы постранично через from/size и сохраняет в файл.
        Возвращает количество экспортированных документов.
        """
        es    = elastic_repo.es
        index = elastic_repo.INDEX

        all_docs  = []
        page_size = 100
        offset    = 0

        while True:
            response = es.search(
                index=index,
                size=page_size,
                from_=offset,
                sort=[{"created_at": "asc"}],
            )
            hits = response["hits"]["hits"]
            if not hits:
                break
            for hit in hits:
                doc = hit["_source"]
                doc["_id"] = hit["_id"]
                all_docs.append(doc)
            offset += len(hits)
            if len(hits) < page_size:
                break

        self._save_all(all_docs)
        return len(all_docs)

    def import_to_elastic(self, elastic_repo) -> int:
        """
        Загружает все документы из JSON в Elasticsearch.
        Используется для восстановления ES из резервной копии.
        Возвращает количество импортированных документов.
        """
        records = self._load()
        count = 0
        for doc in records:
            doc_id = doc.pop("_id", None)
            try:
                elastic_repo.es.index(
                    index=elastic_repo.INDEX,
                    id=doc_id,
                    document=doc,
                )
                count += 1
            except Exception as e:
                print(f"[JSON→ES] Ошибка при импорте {doc_id}: {e}")
            finally:
                if doc_id:
                    doc["_id"] = doc_id  # возвращаем _id обратно
        return count