"""Подготовка данных и проверка независимого тестового набора «Документов»."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import json
import re

from rapidfuzz.distance import DamerauLevenshtein

from application.prepare_classification import PrepareFrameClassificationUseCase
from framework_domain.bio_conversion import from_spans, to_bio
from framework_domain.training_model import InformationModel
from infrastructure.data.information_model_repository import get_model_repository, ner_records
from infrastructure.ml.cross_encoder_trainer import split_pairs
from infrastructure.name_normalization import get_morph
from infrastructure.schema_loader import read_schema_details
from scripts.generate_frame_bio import generate as generate_bio
from scripts.generate_frame_classification import generate as generate_classification
from scripts.prepare_joint_cross_encoder import slot_candidate
from tools.data_generation.domain.frame_bio import FrameBioAnnotator, type_conflicts
from tools.data_generation.infrastructure.json_cross_encoder_repository import JsonCrossEncoderRepository

from .rules import COMBINED_PARAMETERS


ROOT = Path(__file__).resolve().parents[2]
SCHEMA = Path(__file__).with_name("schema.py")
NER_ENTITIES = tuple(read_schema_details(SCHEMA, sort_ner=False)[2]["ner_entities"])
REVIEWED_ANNOTATIONS = SCHEMA.with_name("reviewed_annotations.json")
GOLD = Path(__file__).with_name("test_gold.jsonl")
DOCUMENT_TYPE = "DOCUMENT_TYPE"
SUITES = {"new_values": 7, "new_wording": 6, "both": 7}
phrase_key = PrepareFrameClassificationUseCase.phrase_key


def schema_frames():
    frames, _, _ = read_schema_details(SCHEMA)
    return {frame.category.name: frame for frame in frames}


def reviewed_frames():
    """Load research annotations alongside the schema, outside automatic BIO."""
    frames = schema_frames()
    archive = get_model_repository(REVIEWED_ANNOTATIONS).load()
    annotations = {frame.category.name: frame.training_phrases for frame in archive.frames}
    if annotations.keys() != frames.keys():
        raise ValueError("Проверенные аннотации относятся к другому набору фреймов")
    for code, frame in frames.items():
        reviewed = annotations[code]
        if [phrase.text for phrase in reviewed] != frame.category.phrases:
            raise ValueError(f"{code}: фразы схемы расходятся с проверенными аннотациями")
        frame.category.training_phrases = list(reviewed)
    return frames


def slot_names(frame):
    return {slot.entity.name for slot in frame.slots}


def mentions(phrase):
    return [{"entity": item.entity.name, "start": item.start, "end": item.end,
             "raw_text": phrase.text[item.start:item.end]} for item in phrase.mentions]


def training_values(frames):
    catalog = {entity: set() for entity in NER_ENTITIES}
    for frame in frames.values():
        for phrase in frame.training_phrases:
            for span in mentions(phrase):
                if span["entity"] in catalog:
                    catalog[span["entity"]].add(span["raw_text"])
    return catalog


def template_key(text, spans):
    chunks, cursor = [], 0
    for span in sorted(spans, key=lambda item: item["start"]):
        chunks.extend((text[cursor:span["start"]], " " + span["entity"] + " "))
        cursor = span["end"]
    chunks.append(text[cursor:])
    return " ".join(re.findall(r"\w+", "".join(chunks).casefold().replace("ё", "е")))


def load_gold():
    return [json.loads(line) for line in GOLD.read_text(encoding="utf-8").splitlines() if line.strip()]


def validate_corpora(frames, gold):
    if len(frames) != 6 or set(frames) != {f"Д{i}" for i in range(1, 7)}:
        raise ValueError("Ожидались фреймы Д1–Д6")
    entities = {slot.entity.name: slot.entity for frame in frames.values() for slot in frame.slots}
    if set(entities) != {DOCUMENT_TYPE, *NER_ENTITIES}:
        raise ValueError("Ожидались ровно шесть утверждённых сущностей")
    forms = {value.value: {word.casefold() for word in (value.value, *value.synonyms)}
             for value in entities[DOCUMENT_TYPE].values}
    if set(forms) != {"платёжное поручение", "договор", "заявка"}:
        raise ValueError("Неверный словарь типов документов")
    if any(entities[name].values for name in NER_ENTITIES):
        raise ValueError("Числовые слоты должны оставаться открытыми")
    training_texts = set()
    training_templates = defaultdict(set)
    training_counts = {}
    for code, frame in frames.items():
        tasks = slot_names(frame)
        training_counts[code] = len(frame.category.phrases)
        if frame.category.phrases != [phrase.text for phrase in frame.training_phrases] or training_counts[code] != 60:
            raise ValueError(f"{code}: нужны 60 фраз с проверенными границами")
        for phrase in frame.training_phrases:
            key = phrase_key(phrase.text)
            span_list = mentions(phrase)
            names = {span["entity"] for span in span_list}
            if key in training_texts or set(phrase.annotated_entities) != set(entities):
                raise ValueError(f"Повтор или неполный эталон: {phrase.text}")
            training_texts.add(key)
            training_templates[code].add(template_key(phrase.text, span_list))
            _validate_scope(code, names, len(span_list), tasks)
            document = next(span["raw_text"].casefold() for span in span_list if span["entity"] == DOCUMENT_TYPE)
            if sum(document in aliases for aliases in forms.values()) != 1:
                raise ValueError(f"{code}: неоднозначный или неизвестный тип {document!r}")

    catalog = training_values(frames)
    gold_keys, test_ids = set(), set()
    suites, counts = Counter(), Counter()
    for row in gold:
        code, text, spans = row["frame"], row["text"], row["spans"]
        if row["id"] in test_ids or phrase_key(text) in gold_keys or phrase_key(text) in training_texts:
            raise ValueError(f"Повтор фразы, ID или пересечение выборок: {row['id']}")
        test_ids.add(row["id"])
        gold_keys.add(phrase_key(text))
        suites[code, row["suite"]] += 1
        counts[code] += 1
        _validate_scope(code, {span["entity"] for span in spans}, len(spans), slot_names(frames[code]))
        # Эталон построен по явно выделенным фрагментам. Проверяем координаты
        # и границы через конвертатор, без использования предметных regex.
        phrase = from_spans(text, spans, entities, entities)
        to_bio(phrase, category=code, use_codes=False)
        known = []
        for span in spans:
            name, value, raw = span["entity"], span["value"], span["raw_text"]
            if not 0 <= span["start"] < span["end"] <= len(text) or raw != text[span["start"]:span["end"]]:
                raise ValueError(f"Некорректные координаты в {row['id']}")
            if name == DOCUMENT_TYPE:
                if raw.casefold() not in forms.get(value, set()):
                    raise ValueError(f"Некорректная канонизация в {row['id']}")
            else:
                if value != raw:
                    raise ValueError(f"Открытое значение должно совпадать с исходным в {row['id']}")
                known.append(raw in catalog[name])
        expected_known = row["suite"] == "new_wording"
        expected_template = row["suite"] == "new_values"
        if (any(item != expected_known for item in known)
                or (template_key(text, spans) in training_templates[code]) != expected_template):
            raise ValueError(f"Нарушено условие категории {row['suite']} для {row['id']}")

    expected = Counter({(code, suite): count for code in frames for suite, count in SUITES.items()})
    if suites != expected:
        raise ValueError("На каждый фрейм нужно 7 новых значений, 6 новых формулировок и 7 примеров с обоими факторами")
    return {"training": training_counts, "test": dict(counts),
            "test_suites": {suite: sum(suites[code, suite] for code in frames) for suite in SUITES},
            "shared_phrases": len(training_texts & gold_keys),
            "training_templates": {code: len(keys) for code, keys in training_templates.items()},
            "training_value_counts": {name: len(values) for name, values in catalog.items()}}


def _validate_scope(code, names, count, allowed):
    required = (len(names & COMBINED_PARAMETERS) >= 2 if code == "Д6" else names == allowed)
    if not required or DOCUMENT_TYPE not in names or not names <= allowed or len(names) != count:
        raise ValueError(f"{code}: ошибочный набор упоминаний {sorted(names)}")


def value_pairs(frames):
    """Готовые пары из обучающего корпуса, включая близких конкурентов."""
    catalog = training_values(frames)
    pairs = []
    for code, frame in frames.items():
        targets = sorted(slot_names(frame) & catalog.keys())
        for phrase in frame.training_phrases:
            annotated = {span["entity"]: span["raw_text"] for span in mentions(phrase)}
            for name in targets:
                expected = annotated.get(name)
                if name not in phrase.annotated_entities:
                    continue
                if expected is None:
                    negatives = sorted(catalog[name], key=lambda value: (
                        value not in phrase.text,
                        -DamerauLevenshtein.normalized_similarity(value.casefold(), phrase.text.casefold()),
                        value,
                    ))[:4]
                else:
                    negatives = sorted(catalog[name] - {expected}, key=lambda value: (
                        -DamerauLevenshtein.normalized_similarity(value.casefold(), expected.casefold()), value,
                    ))[:4]
                if name == "DOCUMENT_NUMBER" and expected == "10":
                    hard_cases = {"20", "100", "01", "0010"}
                    if not hard_cases <= catalog[name]:
                        raise ValueError("Сложные кандидаты для номера 10 должны встречаться в обучении")
                    negatives = sorted(hard_cases)
                candidates = dict.fromkeys([expected, *negatives, None])
                for candidate in candidates:
                    pairs.append({"query": phrase.text, "candidate": slot_candidate(name, candidate),
                                  "candidate_type": "slot", "category": code, "entity_name": name,
                                  "candidate_value": candidate, "label": int(candidate == expected),
                                  "group_id": phrase_key(phrase.text)})
    return pairs


def automatic_audit(frames):
    """Показывает автоматические пропуски и конфликты до ручной разметки."""
    annotator = FrameBioAnnotator(get_morph())
    issues, statuses = [], Counter()
    for code, frame in frames.items():
        for phrase in frame.training_phrases:
            _, results, _ = annotator.annotate(phrase.text, frame)
            type_conflicts(frame, results)
            gold = defaultdict(set)
            for item in phrase.mentions:
                gold[item.entity.name].add((item.start, item.end))
            for name in sorted(slot_names(frame) & set(NER_ENTITIES)):
                result = results[name]
                statuses[result["status"]] += 1
                found = {(item["start"], item["end"]) for item in result["matches"]}
                if found != gold[name] or result["status"] in {"AMBIGUOUS", "UNKNOWN"}:
                    issues.append({"frame": code, "text": phrase.text, "entity": name,
                                   "status": result["status"], "reasons": result["reasons"],
                                   "missing": sorted(gold[name] - found), "extra": sorted(found - gold[name])})
    return {"statuses_before_review": dict(statuses), "records": issues}


def write_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def prepare(output):
    frames = reviewed_frames()
    gold = load_gold()
    stats = validate_corpora(frames, gold)
    pairs = value_pairs(frames)
    if {phrase_key(row["query"]) for row in pairs} & {phrase_key(row["text"]) for row in gold}:
        raise ValueError("Тестовые фразы попали в пары для обучения")
    train, validation, training_groups, validation_groups = split_pairs(pairs)
    output.mkdir(parents=True, exist_ok=False)
    generate_classification("classifier", output / "bert", SCHEMA)
    stats["intent_pairs"] = generate_classification("cross_encoder", output / "intent_cross_encoder", SCHEMA)["records"]
    standard = generate_bio(output / "web_bio", schema_path=SCHEMA)
    stats["web_bio"] = {key: standard[key] for key in ("dictionary_checked", "needs_review", "per_entity")}
    write_json(output / "automatic_audit.json", automatic_audit(frames))

    reviewed = InformationModel.from_schema(frames.values())
    (output / "reviewed_bio").mkdir()
    stats["reviewed_bio"] = {}
    for name in NER_ENTITIES:
        rows = list(ner_records(reviewed, name, use_codes=False))
        positives = sum(any(tag != "O" for tag in row["labels"]) for row in rows)
        stats["reviewed_bio"][name] = {"positive": positives, "negative": len(rows) - positives}
        write_json(output / "reviewed_bio" / f"dataset_{name}.json", rows)

    pair_stats = {}
    for name in NER_ENTITIES:
        labels = Counter(row["label"] for row in pairs if row["entity_name"] == name)
        pair_stats[name] = {"positive": labels[1], "negative": labels[0]}
    stats["value_pairs"] = {"total": len(pairs), "train": len(train), "validation": len(validation),
                            "train_groups": len(training_groups), "validation_groups": len(validation_groups),
                            "by_entity": pair_stats}
    JsonCrossEncoderRepository(str(output / "slot_pairs.json")).save(pairs)
    write_json(output / "slot_validation_split.json", {"validation_queries": validation_groups})
    write_json(output / "summary.json", stats)
    return stats


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Новый каталог подготовленных данных")
    args = parser.parse_args()
    print(json.dumps(prepare(args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
