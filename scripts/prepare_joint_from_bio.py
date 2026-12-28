"""Собирает пары для фреймов и подтверждённых значений из отчёта BIO."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from application.prepare_classification import PrepareFrameClassificationUseCase
from infrastructure.object_catalog import get_object_type
from infrastructure.schema_source import read_schema_details
from scripts.prepare_joint_cross_encoder import prepare_pairs
from tools.data_generation.infrastructure.json_cross_encoder_repository import JsonCrossEncoderRepository


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def slot_values(frame, report):
    if "entity_results" in report:
        uncertain = {name for name, result in report["entity_results"].items()
                     if result["status"] == "AMBIGUOUS"}
    else:
        uncertain = {entry["entity"] for key in ("outside_frame_rules", "context_conflicts")
                     for entry in report[key]}
        uncertain.update(entity for key in ("ambiguities", "overlaps")
                         for entry in report[key] for entity in entry["entities"])
    matches = defaultdict(list)
    for match in report["matches"]:
        matches[match["entity"]].append(match)

    values = {}
    for slot in frame.slots:
        name = slot.entity.name
        fixed = frame.slot_rules.get(name, {}).get("fixed_value")
        if fixed is not None:
            values[name] = [fixed]
        elif name not in uncertain and matches[name]:
            candidates = {value for match in matches[name] for value in match["values"]}
            if len(candidates) == 1:
                values[name] = sorted(candidates)

    if values.get("OBJECT_NAME") and "OBJECT_TYPE" not in uncertain:
        kind = get_object_type(values["OBJECT_NAME"][0])
        inferred = kind if kind in {"флора", "фауна"} else None
        if inferred and values.get("OBJECT_TYPE", [inferred]) == [inferred]:
            values["OBJECT_TYPE"] = [inferred]
    return values


def collect_annotations(frames, reports):
    by_example = {(row["category"], row["text"]): row for row in reports}
    annotations = []
    for frame in frames:
        name = frame.category.name
        for text in frame.category.phrases:
            report = by_example.pop((name, text), None)
            if (report is None or report["conflicting_categories"]
                    or ("entity_results" not in report and report["reference_mismatches"])):
                raise ValueError(f"Отчёт BIO не согласован со схемой: {name} / {text}")
            slots = slot_values(frame, report)
            annotations.append({"text": text, "frame": name, "slots": slots})
    if by_example or len(annotations) != len(reports):
        raise ValueError("Список фраз в отчёте BIO не совпадает со схемой")
    return annotations


def select_frame_negatives(pairs, validation_groups, limit):
    choices = defaultdict(list)
    for row in pairs:
        if row["candidate_type"] == "frame" and row["label"] == 0 and row["group_id"] not in validation_groups:
            choices[row["group_id"]].append(row)

    keep = set()
    for group, candidates in choices.items():
        rng = random.Random(group)
        same_family = [row for row in candidates if row["candidate_category"][0] == row["category"][0]]
        same_count = min(len(same_family), limit // 2)
        same = rng.sample(same_family, same_count)
        chosen_codes = {row["candidate_category"] for row in same}
        rest = [row for row in candidates if row["candidate_category"] not in chosen_codes]
        for row in same + rng.sample(rest, min(len(rest), limit - same_count)):
            keep.add((group, row["candidate_category"]))

    return [row for row in pairs if row["candidate_type"] != "frame" or row["label"] == 1
            or row["group_id"] in validation_groups or (row["group_id"], row["candidate_category"]) in keep]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schema", type=Path, default=ROOT / "domains/ecoassistant/schema.py")
    parser.add_argument("--bio", type=Path, required=True, help="Папка с manifest.json и annotation_report.json")
    parser.add_argument("--validation-split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frame-negatives", type=int, default=5, choices=range(1, 22))
    parser.add_argument("--slot-negatives", type=int, default=3, choices=range(1, 22))
    args = parser.parse_args()

    manifest = read_json(args.bio / "manifest.json")
    frames, schema, _ = read_schema_details(args.schema)
    dictionary = args.schema.with_name("entities.py")
    if (manifest["schema_sha256"] != sha256(schema).hexdigest()
            or manifest["dictionary_sha256"] != sha256(dictionary.read_bytes()).hexdigest()):
        raise ValueError("Сначала сформируйте BIO для текущих schema.py и entities.py")

    split = read_json(args.validation_split)
    heldout = set(split["validation_queries"])
    report = read_json(args.bio / "annotation_report.json")
    annotations = collect_annotations(frames, report["records"])
    phrase_key = PrepareFrameClassificationUseCase.phrase_key
    by_group = {phrase_key(row["text"]): row for row in annotations}
    if not heldout or not heldout < by_group.keys():
        raise ValueError("Проверочные группы не совпадают с фразами схемы")
    for is_validation in (False, True):
        partition = [row for group, row in by_group.items() if (group in heldout) == is_validation]
        if {row["frame"] for row in partition if row["slots"]} != {frame.category.name for frame in frames}:
            raise ValueError("Нужны примеры слотов для каждого фрейма в обеих частях")

    pairs = prepare_pairs(annotations, frames, args.slot_negatives, allow_partial_slots=True)
    pairs = select_frame_negatives(pairs, heldout, args.frame_negatives)
    counts = Counter((row["candidate_type"], row["group_id"] in heldout) for row in pairs)
    summary = {
        "frames": len(frames),
        "phrases": len(annotations),
        "phrases_with_confirmed_slots": sum(bool(row["slots"]) for row in annotations),
        "slots_by_name": dict(Counter(slot for row in annotations for slot in row["slots"])),
        "summary_by_frame": {
            frame.category.name: dict(Counter(slot for row in annotations if row["frame"] == frame.category.name
                                             for slot in row["slots"]))
            for frame in frames
        },
        "train_pairs": {name: counts[name, False] for name in ("frame", "slot")},
        "validation_pairs": {name: counts[name, True] for name in ("frame", "slot")},
    }
    args.output.mkdir(parents=True, exist_ok=False)
    JsonCrossEncoderRepository(str(args.output / "pairs.json")).save(pairs)
    for name, value in (("annotations", annotations), ("summary", summary)):
        (args.output / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
