"""Перенос готовой BIO-разметки в информационную модель и экспорт для NER."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from framework_domain.bio_conversion import from_bio, from_spans, to_bio
from framework_domain.training_model import InformationModel
from infrastructure.data.information_model_repository import ner_records


def text_key(text):
    # Только пробелы: ни нечёткого сравнения, ни угадывания намерения по словам.
    return " ".join(text.split())


@dataclass
class BioSource:
    record: dict
    source: str
    scope: list | None


def discover_bio_files(root):
    generated = Path(root) / "tools" / "data_generation"
    paths = set(generated.glob("runs/*/dataset*.json")) | set(generated.glob("dataset*.json"))
    # Контрольные выборки намеренно не участвуют ни в импорте, ни в поиске категории.
    return sorted(path for path in paths if "holdout" not in path.name.casefold())


def category_of(row):
    value = row.get("class") or row.get("category") or row.get("class_name")
    return value.strip() if isinstance(value, str) and value.strip() else None


class ImportBioPhrasesUseCase:
    def __init__(self, frames, all_slots, category_aliases=None):
        self.frames = frames
        self.all_slots = all_slots
        self.aliases = category_aliases or {}

    def execute(self, paths, root, classification_paths=(), reviewed_paths=()):
        root = Path(root).resolve()
        model = InformationModel.from_schema(self.frames, self.all_slots)
        counters = Counter()
        manifests, sources, reviewed = [], [], []
        pending, assignments = {}, {}
        explicit_index, seed_index = defaultdict(set), defaultdict(set)
        original_categories = {f.category.name for f in model.frames if f.category}

        def canonical(name):
            seen = set()
            while name in self.aliases:
                if name in seen:
                    raise ValueError("Циклические псевдонимы категорий")
                seen.add(name)
                name = self.aliases[name]
            return name

        def read(path):
            path = Path(path).resolve()
            if "holdout" in path.name.casefold():
                raise ValueError(f"Контрольная выборка не может стать обучающей: {path.name}")
            raw = path.read_bytes()
            rows = json.loads(raw.decode("utf-8-sig"))
            if not isinstance(rows, list):
                raise ValueError(f"Ожидался список записей: {path}")
            try:
                name = path.relative_to(root).as_posix()
            except ValueError:
                name = path.as_posix()
            manifests.append({"path": name, "sha256": hashlib.sha256(raw).hexdigest(), "records": len(rows)})
            return name, rows

        def queue(source, reason, candidates=(), error=None):
            content = {"record": source.record, "reason": reason, "scope": source.scope,
                       "category_candidates": sorted(candidates)}
            identity = hashlib.sha256(json.dumps(content, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:24]
            if identity not in pending:
                pending[identity] = {"id": identity, **content, "sources": []}
                if error:
                    pending[identity]["error"] = str(error)
            if source.source not in pending[identity]["sources"]:
                pending[identity]["sources"].append(source.source)
            counters["rows_pending"] += 1

        canonical_frames = {}
        for frame in model.frames:
            if not frame.category:
                continue
            name = canonical(frame.category.name)
            frame.category.name = name
            if name in canonical_frames:
                target = canonical_frames[name]
                target.category.phrases.extend(frame.category.phrases)
                names = {slot.entity.name for slot in target.slots}
                target.slots.extend(slot for slot in frame.slots if slot.entity.name not in names)
            else:
                canonical_frames[name] = frame
        model.frames = list(canonical_frames.values())
        for frame in model.frames:
            if frame.category:
                for text in frame.category.phrases:
                    seed_index[text_key(text)].add(canonical(frame.category.name))
        for path in classification_paths:
            if not Path(path).exists():
                continue
            _, rows = read(path)
            for row in rows:
                category = category_of(row)
                if category and isinstance(row.get("text"), str):
                    category = canonical(category)
                    seed_index[text_key(row["text"])].add(category)
                    model.ensure_frame(category).category.phrases.append(row["text"])
        for path in reviewed_paths:
            if not Path(path).exists():
                continue
            name, rows = read(path)
            for index, row in enumerate(rows):
                if not row.get("reviewed"):
                    continue
                category = category_of(row)
                if category is None:
                    raise ValueError("Проверенный пример не содержит категорию")
                phrase = from_spans(row["text"], row["spans"], model.entities, model.entities,
                                    source=f"{name}#{index}")
                reviewed.append((canonical(category), phrase))

        for path in sorted(set(Path(p).resolve() for p in paths)):
            name, rows = read(path)
            suffix = path.stem.removeprefix("dataset_")
            if path.stem == "dataset_universal":
                # Старые universal-файлы тоже содержат частичные слои и метки
                # DOCUMENT_TARGET из-за прежнего разбора имени по '_'.
                scope = None
            elif path.stem.startswith("dataset_") and suffix in model.entities:
                scope = [suffix]
            elif path.stem in {"dataset", "dataset_classifier"}:
                scope = None
            else:
                # В старых каталогах встречаются файлы несуществующих сущностей.
                scope = None
            for index, row in enumerate(rows):
                if not isinstance(row, dict) or not {"text", "tokens", "labels"}.issubset(row):
                    continue
                counters["bio_rows"] += 1
                declared = row.get("annotated_entities", scope)
                source = BioSource(row, f"{name}#{index}", declared)
                sources.append(source)
                category = category_of(row)
                if category:
                    explicit_index[text_key(row["text"])].add(canonical(category))

        verified_index = defaultdict(set)
        for category, phrase in reviewed:
            verified_index[text_key(phrase.text)].add(category)
        if any(len(categories) > 1 for categories in verified_index.values()):
            raise ValueError("Одна проверенная фраза содержит разные категории")
        category_index = {}
        for key in set(explicit_index) | set(seed_index):
            category_index[key] = explicit_index[key] | seed_index[key]
        category_index.update(verified_index)
        # Строковые примеры с конфликтом тоже не должны попасть в классификатор.
        for frame in model.frames:
            if frame.category:
                frame.category.phrases[:] = list(dict.fromkeys(
                    text for text in frame.category.phrases if len(category_index.get(text_key(text), set())) == 1
                    and canonical(frame.category.name) in category_index[text_key(text)]))

        blocked, grouped, superseded_sources = set(), {}, set()
        for source in sources:
            row = source.record
            key = text_key(row["text"])
            if key in verified_index:
                counters["superseded_by_review"] += 1
                superseded_sources.add(source.source)
                continue
            candidates = category_index.get(key, set())
            try:
                phrase = from_bio(row, model.entities, source.scope, source.source)
            except (ValueError, KeyError, TypeError) as exc:
                queue(source, "invalid_bio", candidates, exc)
                continue
            if len(candidates) != 1:
                queue(source, "category_conflict" if candidates else "missing_category", candidates)
                continue
            category = next(iter(candidates))
            phrase.category_origin = "explicit" if category_of(row) else "exact_text"
            group_key = (category, phrase.text, tuple(phrase.tokens))
            if group_key in blocked:
                queue(source, "annotation_conflict", [category])
                continue
            if group_key not in grouped:
                grouped[group_key] = (phrase, [source])
                continue
            existing, previous_sources = grouped[group_key]
            intersection = set(existing.annotated_entities) & set(phrase.annotated_entities)

            def projection(item, entity):
                return sorted((m.start, m.end, m.entity_code.code) for m in item.mentions if m.entity.name == entity)

            if any(projection(existing, entity) != projection(phrase, entity) for entity in intersection):
                conflict = True
            else:
                seen = {(m.entity.name, m.start, m.end, m.entity_code.code) for m in existing.mentions}
                merged = list(existing.mentions) + [m for m in phrase.mentions
                    if (m.entity.name, m.start, m.end, m.entity_code.code) not in seen]
                old_mentions, old_scope = existing.mentions, existing.annotated_entities
                existing.mentions = merged
                existing.annotated_entities = sorted(set(old_scope) | set(phrase.annotated_entities))
                try:
                    to_bio(existing)
                    conflict = False
                except ValueError:
                    conflict = True
                    existing.mentions, existing.annotated_entities = old_mentions, old_scope
            if conflict:
                for item in [*previous_sources, source]:
                    queue(item, "annotation_conflict", [category])
                del grouped[group_key]
                blocked.add(group_key)
            else:
                existing.sources = sorted(set(existing.sources) | set(phrase.sources))
                if phrase.category_origin == "explicit":
                    existing.category_origin = "explicit"
                previous_sources.append(source)
                counters["merged_duplicate_rows"] += 1

        for (category, _, _), (phrase, _) in grouped.items():
            model.ensure_frame(category).category.training_phrases.append(phrase)
            assignments[phrase.category_origin] = assignments.get(phrase.category_origin, 0) + 1
        for category, phrase in reviewed:
            model.ensure_frame(category).category.training_phrases.append(phrase)
            assignments["reviewed"] = assignments.get("reviewed", 0) + 1
        model.pending = sorted(pending.values(), key=lambda row: (row["reason"] != "missing_category", row["id"]))
        model.rebuild_indexes()
        accepted_sources = {source for frame in model.frames for phrase in frame.training_phrases
                            for source in phrase.sources}
        pending_sources = {source for item in model.pending for source in item["sources"]}
        source_ids = {source.source for source in sources}
        if (source_ids - accepted_sources - pending_sources - superseded_sources
                or accepted_sources & pending_sources or superseded_sources & pending_sources):
            raise RuntimeError("Не все исходные BIO-записи учтены однозначно")
        report = {"statistics": model.statistics(), "counts": dict(counters), "assignments": assignments,
                  "pending_reasons": dict(Counter(row["reason"] for row in model.pending)),
                  "new_categories": sorted({f.category.name for f in model.frames if f.category} - original_categories),
                  "sources": manifests, "category_aliases": self.aliases,
                  "accounted_bio_rows": len(source_ids),
                  "policy": "explicit_or_unique_exact_text; otherwise_manual_review; holdout_excluded"}
        model.metadata = {"created_at": datetime.now(timezone.utc).isoformat(), "migration": report}
        return model, report


class ExportInformationModelBioUseCase:
    def execute(self, model, output_dir, use_codes=True, include_negatives=True):
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        counts = {}

        def write(name, rows):
            rows = list(rows)
            (output / name).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
            counts[name] = len(rows)

        write("dataset.json", ner_records(model, use_codes=use_codes, include_negatives=include_negatives))
        # Только фразы с известной разметкой каждой сущности; неизвестное не считаем O.
        for entity in sorted(model.entities):
            write(f"dataset_{entity}.json", ner_records(model, entity, use_codes, include_negatives))
        seen = set()
        classification = []
        for frame in model.frames:
            if frame.category:
                for text in frame.category.phrases:
                    key = (text, frame.category.name)
                    if key not in seen:
                        classification.append({"text": text, "class": frame.category.name})
                        seen.add(key)
        write("dataset_classifier.json", classification)
        write("needs_review.json", model.pending)
        (output / "export_summary.json").write_text(json.dumps(counts, ensure_ascii=False, indent=2), encoding="utf-8")
        return counts
