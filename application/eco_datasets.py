"""Проверка фреймов ЭкоАссистента; прежний формат сохранён для совместимости."""
import hashlib
import json
from pathlib import Path
import re
from domains.ecoassistant.pilot_schema import ECO_CATEGORIES, ECO_ENTITIES, create_eco_model
from framework_domain.bio_conversion import TOKEN_PATTERN, from_spans
from infrastructure.data.information_model_repository import JsonInformationModelRepository, ner_records

MAX_RECORDS = 50000
MAX_FILE_BYTES = 20 * 1024 * 1024


def validate_records(records):
    if not isinstance(records, list) or not 1 <= len(records) <= MAX_RECORDS:
        raise ValueError(f"Ожидался JSON-массив из 1–{MAX_RECORDS} записей. Скачайте образец формата")
    unique, seen, duplicates = [], {}, 0
    for index, row in enumerate(records, 1):
        prefix = f"Запись {index}: "
        if not isinstance(row, dict) or set(row) != {"text", "category", "entities"}:
            raise ValueError(prefix + "нужны ровно поля text, category, entities; BIO-поля tokens/labels здесь не используются")
        text, category, entities = row["text"], row["category"], row["entities"]
        if not isinstance(text, str) or not text.strip() or len(text) > 6000:
            raise ValueError(prefix + "text должен содержать от 1 до 6000 символов")
        if not isinstance(category, str) or category not in ECO_CATEGORIES:
            raise ValueError(prefix + "допустимы только категории ЭкоАссистента: О1, О3, О5, О12")
        if not isinstance(entities, dict) or not set(entities).issubset(ECO_ENTITIES):
            raise ValueError(prefix + "entities содержит неизвестную сущность; разрешены " + ", ".join(sorted(ECO_ENTITIES)))
        clean_entities = {}
        for entity, values in entities.items():
            if not isinstance(values, list) or len(values) > 50:
                raise ValueError(prefix + f"{entity} должен быть списком значений, например [\"Иркутском\"]")
            for value in values:
                if not isinstance(value, str) or not value.strip() or value != value.strip() or len(value) > 1000:
                    raise ValueError(prefix + f"значения {entity} должны быть непустыми строками без крайних пробелов")
                if re.search(re.escape(value), text, re.IGNORECASE) is None:
                    raise ValueError(prefix + f"значение {entity} «{value}» не найдено в тексте. Укажите форму из исходной фразы")
            clean_entities[entity] = list(dict.fromkeys(values))
        cleaned = {"text": text, "category": category, "entities": clean_entities}
        signature = json.dumps(cleaned, ensure_ascii=False, sort_keys=True)
        if text in seen:
            if seen[text] != signature:
                raise ValueError(prefix + "эта фраза уже есть с другой категорией или другими значениями сущностей")
            duplicates += 1
            continue
        seen[text] = signature
        unique.append(cleaned)
    return unique, duplicates


def literal_spans(row):
    """Точные значения → границы слов. Никакого нечёткого распознавания мест."""
    offsets = [(match.start(), match.end()) for match in TOKEN_PATTERN.finditer(row["text"])]
    starts, ends = {start for start, _ in offsets}, {end for _, end in offsets}
    candidates = []
    for entity, values in row["entities"].items():
        for value in values:
            matches = [match for match in re.finditer(re.escape(value), row["text"], re.IGNORECASE)
                       if match.start() in starts and match.end() in ends]
            if not matches:
                raise ValueError(f"{entity}: «{value}» не совпадает с границами слов. Укажите сущность целиком")
            candidates.extend({"entity": entity, "start": match.start(), "end": match.end()} for match in matches)
    selected = []
    for span in sorted(candidates, key=lambda item: (-(item["end"] - item["start"]), item["start"], item["entity"])):
        overlaps = [other for other in selected if span["start"] < other["end"] and span["end"] > other["start"]]
        if overlaps:
            if all(span["entity"] == other["entity"] and other["start"] <= span["start"]
                   and span["end"] <= other["end"] for other in overlaps):
                continue  # Повтор или вложенный вариант того же названия.
            raise ValueError("Значения разных сущностей или перекрывающиеся фрагменты пересекаются")
        selected.append(span)
    return sorted(selected, key=lambda item: item["start"])


def generate_eco_bio(input_path, output_dir):
    """Прежний конвертер для совместимости с сохранёнными text/category/entities."""
    input_path, output_dir = Path(input_path), Path(output_dir)
    raw = input_path.read_bytes()
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError("JSON-файл превышает 20 МБ")
    records, duplicates = validate_records(json.loads(raw.decode("utf-8-sig")))
    model = create_eco_model()
    for index, row in enumerate(records, 1):
        try:
            phrase = from_spans(row["text"], literal_spans(row), model.entities, model.entities,
                                source=f"source.json#{index}", category_origin="explicit")
        except (ValueError, KeyError) as exc:
            raise ValueError(f"Запись {index}: {exc}") from exc
        model.get_frame(row["category"]).category.training_phrases.append(phrase)
    # Строковые демонстрационные фразы схемы не становятся частью загруженной выборки.
    for frame in model.frames:
        frame.category.phrases = []
    model.metadata = {"project": "ecoassistant", "input_sha256": hashlib.sha256(raw).hexdigest(),
                      "format": "text/category/entities", "records": len(records)}
    output_dir.mkdir(parents=True, exist_ok=True)
    JsonInformationModelRepository(output_dir / "information_model.json").save(model)
    datasets = {"dataset.json": list(ner_records(model, use_codes=False)),
                "dataset_classifier.json": [{"text": row["text"], "class": row["category"]} for row in records]}
    datasets.update({f"dataset_{entity}.json": list(ner_records(model, entity, use_codes=False))
                     for entity in sorted(ECO_ENTITIES)})
    counts = {name: len(rows) for name, rows in datasets.items()}
    for filename, rows in datasets.items():
        (output_dir / filename).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "export_summary.json").write_text(json.dumps(counts, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {"project": "ecoassistant", "records": len(records), "duplicates": duplicates,
                "input_sha256": hashlib.sha256(raw).hexdigest(), "counts": counts,
                "categories": list(ECO_CATEGORIES), "entities": sorted(ECO_ENTITIES)}
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


FRAME_FORMAT = "category/phrases/slots-v1"


def validate_frames(frames):
    """Фреймы содержат обычные строки фраз и один список слотов на категорию."""
    if not isinstance(frames, list) or not 1 <= len(frames) <= len(ECO_CATEGORIES):
        raise ValueError("Нужен JSON-массив фреймов category / phrases / slots. Скачайте образец")
    result, categories, seen_phrases = [], set(), {}
    duplicates = 0
    total = 0
    for index, frame in enumerate(frames, 1):
        prefix = f"Фрейм {index}: "
        if not isinstance(frame, dict) or set(frame) != {"category", "phrases", "slots"}:
            raise ValueError(prefix + "нужны ровно category, phrases и slots; entities внутри фраз не используются")
        category, phrases, slots = frame["category"], frame["phrases"], frame["slots"]
        if not isinstance(category, str) or category not in ECO_CATEGORIES:
            raise ValueError(prefix + "категория должна быть одной из О1, О3, О5, О12 (кириллическая О)")
        if category in categories:
            raise ValueError(prefix + f"категория {category} повторяется; соберите её фразы в одном фрейме")
        if not isinstance(slots, list) or not slots or any(not isinstance(name, str) or name not in ECO_ENTITIES for name in slots):
            raise ValueError(prefix + "slots должен быть непустым списком известных экологических сущностей")
        if len(slots) != len(set(slots)):
            raise ValueError(prefix + "имена слотов не должны повторяться")
        if not isinstance(phrases, list) or not phrases:
            raise ValueError(prefix + "phrases должен быть непустым списком строк")
        cleaned, local = [], set()
        for phrase_index, phrase in enumerate(phrases, 1):
            if not isinstance(phrase, str) or not phrase.strip() or len(phrase) > 6000:
                raise ValueError(prefix + f"фраза {phrase_index} должна быть обычной строкой от 1 до 6000 символов")
            phrase = phrase.strip()
            if phrase in seen_phrases and seen_phrases[phrase] != category:
                raise ValueError(prefix + f"одна фраза отнесена к разным категориям: {seen_phrases[phrase]} и {category}")
            if phrase in local:
                duplicates += 1
                continue
            seen_phrases[phrase] = category
            local.add(phrase)
            cleaned.append(phrase)
            total += 1
            if total > MAX_RECORDS:
                raise ValueError(f"В одном наборе допускается не больше {MAX_RECORDS} фраз")
        categories.add(category)
        result.append({"category":category, "phrases":cleaned, "slots":list(slots)})
    return result, duplicates
