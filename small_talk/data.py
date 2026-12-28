"""Load and prepare the shared Small Talk Cross-Encoder corpus."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from application.prepare_classification import PrepareFrameClassificationUseCase
from framework_domain.entity_types import Category, Frame
from infrastructure.schema_repository import InMemorySchemaRepository
from tools.data_generation.infrastructure.json_cross_encoder_repository import JsonCrossEncoderRepository

SPLITS = ("train", "validation", "test")
HARD_NEIGHBORS = {
    "GREETING": ("FAREWELL", "WELLBEING"),
    "FAREWELL": ("GREETING", "GRATITUDE"),
    "GRATITUDE": ("COMPLIMENT", "FAREWELL"),
    "IDENTITY": ("CREATOR", "CAPABILITIES"),
    "CAPABILITIES": ("GENERAL_HELP", "IDENTITY"),
    "CREATOR": ("IDENTITY", "CAPABILITIES"),
    "WELLBEING": ("GREETING", "COMPLIMENT"),
    "GENERAL_HELP": ("CAPABILITIES", "COMPLAINT"),
    "COMPLIMENT": ("GRATITUDE", "COMPLAINT"),
    "COMPLAINT": ("COMPLIMENT", "GENERAL_HELP"),
}
ARTIFACTS = {
    "schema.py", "negatives.py", "manifest.json", "queries.json", "validation_split.json",
    "cross_encoder_dataset.json", "train_pairs.json", "validation_pairs.json", "test_pairs.json",
}


def _read(path):
    content = path.read_bytes()
    namespace = {"__file__": str(path), "__name__": "small_talk_source"}
    exec(compile(content, str(path), "exec"), namespace)
    return namespace, content


def load_schema(source):
    namespace, content = _read(Path(source))
    frames = namespace["CLASS_SCHEMA"]
    groups = namespace["PHRASE_GROUPS"]
    labels = namespace["LABELS"]
    if len(frames) != len(HARD_NEIGHBORS) or {f.category.name for f in frames} != set(HARD_NEIGHBORS):
        raise ValueError("Нужны десять категорий общей схемы Small Talk")
    for frame in frames:
        name = frame.category.name
        if (frame.slots or name not in labels or not frame.category.description.strip()
                or len(groups[name]) != 10 or any(len(group) != 6 for group in groups[name])
                or [phrase for group in groups[name] for phrase in group] != frame.category.phrases):
            raise ValueError(f"У категории {name} нужны описание, 10 групп по 6 фраз и пустые слоты")
    return frames, groups, labels, content


def load_negatives(source):
    namespace, content = _read(Path(source))
    return namespace["NEGATIVE_GROUPS"], content


def fingerprint():
    digest = sha256()
    for name in ("small_talk/__init__.py", "small_talk/data.py", "application/prepare_classification.py",
                 "tools/data_generation/infrastructure/json_cross_encoder_repository.py"):
        digest.update(name.encode("utf-8") + b"\0" + (ROOT / name).read_bytes() + b"\0")
    return digest.hexdigest()


def phrase_key(text):
    return " ".join(re.findall(r"\w+", text.casefold().replace("ё", "е")))


def corpus(groups, negatives):
    rows, seen, group_ids = [], set(), set()

    def add_group(group_id, split, category, kind, phrases):
        if group_id in group_ids or split not in SPLITS or not phrases:
            raise ValueError(f"Некорректная или повторяющаяся группа {group_id}")
        group_ids.add(group_id)
        for text in phrases:
            key = phrase_key(text)
            if not key or key in seen:
                raise ValueError(f"Повтор или противоречие в фразе Small Talk: {text!r}")
            seen.add(key)
            rows.append({"query": text, "category": category, "kind": kind,
                         "group_id": group_id, "split": split})

    for name, blocks in groups.items():
        for i, block in enumerate(blocks):
            split = "train" if i < 8 else "validation" if i == 8 else "test"
            add_group(f"{name}:{i + 1}", split, name, "small_talk", block)
    for name, split, kind, text in negatives:
        if kind not in {"domain", "mixed", "boundary", "unseen"}:
            raise ValueError(f"Неизвестный вид отрицательных фраз: {kind}")
        add_group(f"domain:{name}", split, None, kind, [line.strip() for line in text.splitlines() if line.strip()])
    return rows


def pairs_for(split, frames, queries, hard_negative_intents):
    by_query = {row["query"]: row for row in queries}
    positives = defaultdict(list)
    for row in queries:
        if row["category"] is not None:
            positives[row["category"]].append(row["query"])
    subset = [Frame(slots=[], category=Category(frame.category.name, positives[frame.category.name],
                frame.category.description)) for frame in frames]
    source = PrepareFrameClassificationUseCase(InMemorySchemaRepository(subset)).execute("cross_encoder")
    descriptions = {frame.category.name: frame.category.description.strip() for frame in frames}
    names = list(descriptions)
    allowed = {}
    if split == "train":
        for index, query in enumerate(queries):
            category = query["category"]
            if category:
                hard = HARD_NEIGHBORS[category][index % 2]
                other = [name for name in names if name not in {category, *HARD_NEIGHBORS[category]}]
                allowed[query["query"]] = {category, hard, other[index % len(other)]}
            else:
                pool = hard_negative_intents.get(query["group_id"].split(":", 1)[1], ())
                hard = {pool[(index + offset) % len(pool)] for offset in (0, 1)} if pool else set()
                other = [name for name in names if name not in hard]
                allowed[query["query"]] = hard | {other[(index + offset) % len(other)]
                                                  for offset in range(3 - len(hard))}
    for row in source:
        query = by_query[row["query"]]
        if split != "train" or row["candidate_category"] in allowed[row["query"]]:
            yield row | {"group_id": query["group_id"]}
    for query in queries:
        if query["category"] is not None:
            continue
        for name, description in descriptions.items():
            if split != "train" or name in allowed[query["query"]]:
                yield {"query": query["query"], "candidate": description, "category": "DOMAIN",
                       "candidate_category": name, "label": 0, "group_id": query["group_id"]}


def _write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare(source, negative_source, output):
    frames, groups, labels, schema_bytes = load_schema(source)
    negative_namespace, negative_bytes = _read(Path(negative_source))
    negatives = negative_namespace["NEGATIVE_GROUPS"]
    hard_negative_intents = negative_namespace.get("HARD_NEGATIVE_INTENTS", {})
    if any(set(pool) - HARD_NEIGHBORS.keys() for pool in hard_negative_intents.values()):
        raise ValueError("Неизвестные категории в настройке трудных отрицательных пар")
    queries = corpus(groups, negatives)
    paired, stats, split_groups = {}, {}, {}
    for split in SPLITS:
        selected = [row for row in queries if row["split"] == split]
        if not any(row["category"] is None for row in selected):
            raise ValueError(f"В выборке {split} нужны предметные отрицательные запросы")
        pairs = list(pairs_for(split, frames, selected, hard_negative_intents))
        paired[split] = pairs
        split_groups[f"{split}_queries"] = sorted({row["group_id"] for row in selected})
        positive_pairs = sum(row["label"] for row in pairs)
        stats[split] = {"phrases": len(selected), "small_talk": positive_pairs,
                        "domain": sum(row["category"] is None for row in selected),
                        "positives": positive_pairs, "negatives": len(pairs) - positive_pairs,
                        "pairs": len(pairs)}
    training = paired["train"] + paired["validation"]
    manifest = {
        "kind": "cross_encoder", "scope": "small_talk", "frames": len(frames),
        "phrases": len(queries), "records": len(training), "dictionary_checked": len(training),
        "needs_review": 0, "filename": "cross_encoder_dataset.json", "training_started": False,
        "input_sha256": sha256(schema_bytes).hexdigest(), "negative_sha256": sha256(negative_bytes).hexdigest(),
        "pipeline_sha256": fingerprint(), "pair_order": ["query", "candidate"], "splits": stats,
        "categories": dict(Counter(row["category"] for row in queries if row["category"])),
        "category_labels": labels,
        "category_descriptions": {frame.category.name: frame.category.description.strip() for frame in frames},
        "positives": sum(section["positives"] for section in stats.values()),
        "negatives": sum(section["negatives"] for section in stats.values()),
        "grouped_by": "group_id", "test_excluded_from_training": True,
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for split, pairs in paired.items():
        JsonCrossEncoderRepository(str(output / f"{split}_pairs.json")).save(pairs)
    JsonCrossEncoderRepository(str(output / "cross_encoder_dataset.json")).save(training)
    _write(output / "validation_split.json", split_groups)
    _write(output / "queries.json", queries)
    _write(output / "manifest.json", manifest)
    (output / "schema.py").write_bytes(schema_bytes)
    (output / "negatives.py").write_bytes(negative_bytes)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schema", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(prepare(args.schema, args.schema.with_name("negatives.py"), args.output),
                         ensure_ascii=False, indent=2))
    except (ValueError, OSError, KeyError, SyntaxError) as exc:
        parser.exit(1, f"Ошибка: {exc}\n")
