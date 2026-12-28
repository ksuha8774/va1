"""Преобразует ручную разметку фреймов и слотов в пары для train_cross_encoder.py.

В строке размечены все слоты фрейма. [] означает отсутствие значения, а
пропущенный ключ считается незавершённой разметкой. Значения соответствуют
выходу ассистента: сюда могут входить фиксированная модальность и тип вида.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from application.prepare_classification import PrepareFrameClassificationUseCase
from infrastructure.schema_source import read_schema_details
from tools.data_generation.infrastructure.json_cross_encoder_repository import JsonCrossEncoderRepository


def frame_candidate(frame):
    return f"Фрейм {frame.category.name}: {frame.category.description.strip()}"


def slot_candidate(slot, value):
    description = "значение отсутствует" if value is None else f"значение {value}"
    return f"Слот {slot}: {description}"


def prepare_pairs(annotations, frames, max_negative_values=8, typo_variants=None, *, allow_partial_slots=False):
    if not isinstance(annotations, list) or not annotations:
        raise ValueError("Нужен непустой список размеченных фраз")
    if max_negative_values < 1:
        raise ValueError("Нужен хотя бы один отрицательный кандидат на слот")

    frames = {frame.category.name: frame for frame in frames}
    catalogs = {
        name: {slot.entity.name: {value.value for value in slot.entity.values} for slot in frame.slots}
        for name, frame in frames.items()
    }
    phrase_key = PrepareFrameClassificationUseCase.phrase_key
    seen, examples, observed = set(), [], defaultdict(set)
    for number, row in enumerate(annotations, 1):
        if not isinstance(row, dict) or not isinstance(row.get("text"), str) or not row["text"].strip():
            raise ValueError(f"Пример {number}: нужен текст фразы")
        query = row["text"].strip()
        group = phrase_key(query)
        name = row.get("frame")
        if not isinstance(name, str) or name not in frames:
            raise ValueError(f"Пример {number}: неизвестный фрейм {name!r}")
        if group in seen:
            raise ValueError(f"Пример {number}: повторяющаяся фраза {query!r}")
        seen.add(group)
        slots = row.get("slots")
        catalog = catalogs[name]
        if not isinstance(slots, dict) or not slots.keys() <= catalog.keys():
            raise ValueError(f"Пример {number}: есть неизвестные слоты для {name}")
        if not allow_partial_slots and slots.keys() != catalog.keys():
            raise ValueError(f"Пример {number}: укажите все слоты {name}, отсутствие значения задайте как []")
        for slot, values in slots.items():
            if (not isinstance(values, list) or any(not isinstance(value, str) or value not in catalog[slot] for value in values)
                    or len(set(values)) != len(values)):
                raise ValueError(f"Пример {number}: {slot} должен содержать уникальные словарные значения")
            rules = frames[name].slot_rules.get(slot, {})
            if rules.get("single") and len(values) > 1:
                raise ValueError(f"Пример {number}: у {slot} допускается только одно значение")
            fixed = rules.get("fixed_value")
            if fixed is not None and values != [fixed]:
                raise ValueError(f"Пример {number}: у {slot} задано фиксированное значение {fixed!r}")
            observed[slot].update(values)
        examples.append((query, group, name, slots))

    if typo_variants is not None:
        if not isinstance(typo_variants, list):
            raise ValueError("Нужен список вариантов с опечатками")
        originals = {query: (group, name, slots) for query, group, name, slots in examples}
        for number, variant in enumerate(typo_variants, 1):
            fields = ("source_text", "mention", "typo_mention", "object_name")
            if not isinstance(variant, dict) or any(
                not isinstance(variant.get(key), str) or not variant[key].strip() for key in fields
            ):
                raise ValueError(f"Опечатка {number}: заполните текст, фрагменты и название вида")
            source = variant["source_text"]
            if source not in originals:
                raise ValueError(f"Опечатка {number}: исходной фразы нет в разметке")
            group, name, slots = originals[source]
            if slots.get("OBJECT_NAME") != [variant["object_name"]]:
                raise ValueError(f"Опечатка {number}: название вида расходится с исходной разметкой")
            mention = variant["mention"]
            hits = list(re.finditer(rf"(?<!\w){re.escape(mention)}(?!\w)", source))
            if len(hits) != 1 or phrase_key(mention) == phrase_key(variant["typo_mention"]):
                raise ValueError(f"Опечатка {number}: нужен один однозначный изменённый фрагмент")
            start, end = hits[0].span()
            query = source[:start] + variant["typo_mention"] + source[end:]
            key = phrase_key(query)
            if key in seen:
                raise ValueError(f"Опечатка {number}: повторяющаяся фраза {query!r}")
            seen.add(key)
            examples.append((query, group, name, slots))

    pairs = []
    for query, group, name, slots in examples:
        base = {"query": query, "category": name, "group_id": group}
        for candidate_name, frame in frames.items():
            pairs.append({**base, "candidate": frame_candidate(frame), "candidate_type": "frame",
                          "candidate_category": candidate_name, "label": int(name == candidate_name)})

        for slot, values in slots.items():
            positive = set(values)
            negatives = catalogs[name][slot] - positive
            # Сначала конкурирующие значения из пилота, затем воспроизводимая
            # выборка из остального словаря. OBJECT_NAME содержит >1500 имён.
            rng = random.Random(f"{group}:{slot}")
            known = sorted(negatives & observed[slot])
            other = sorted(negatives - observed[slot])
            sampled = rng.sample(known, min(len(known), max_negative_values))
            remaining = max_negative_values - len(sampled)
            sampled += rng.sample(other, min(len(other), remaining))
            slot_base = {**base, "candidate_type": "slot", "entity_name": slot}
            for value in sorted(positive) + sampled:
                pairs.append({**slot_base, "candidate": slot_candidate(slot, value),
                              "candidate_value": value, "label": int(value in positive)})
            pairs.append({**slot_base, "candidate": slot_candidate(slot, None),
                          "candidate_value": None, "label": int(not positive)})
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/ecoassistant_joint_pilot.json")
    parser.add_argument("--extra-input", type=Path, help="Дополнительные размеченные фразы")
    parser.add_argument("--schema", type=Path, default=ROOT / "domains/ecoassistant/schema.py")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-negative-values", type=int, default=8)
    parser.add_argument("--typo-variants", type=Path, help="Проверенные замены в размеченных фразах")
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Выберите новый выходной файл")
        annotations = json.loads(args.input.read_text(encoding="utf-8-sig"))
        if args.extra_input:
            extra = json.loads(args.extra_input.read_text(encoding="utf-8-sig"))
            if not isinstance(annotations, list) or not isinstance(extra, list):
                raise ValueError("Оба файла разметки должны содержать списки фраз")
            annotations += extra
        frames, _, _ = read_schema_details(args.schema)
        variants = json.loads(args.typo_variants.read_text(encoding="utf-8-sig")) if args.typo_variants else None
        pairs = prepare_pairs(annotations, frames, args.max_negative_values, typo_variants=variants)
        JsonCrossEncoderRepository(path=str(args.output.resolve())).save(pairs)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    counts = Counter(row["candidate_type"] for row in pairs)
    print(f"Фраз: {len(annotations)} исходных, {len(variants or [])} вариантов с опечатками. "
          f"Пар: {len(pairs)} (фреймы: {counts['frame']}, слоты: {counts['slot']}).")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
