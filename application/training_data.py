"""Validate training records and split related examples before creating artifacts."""
from collections import Counter, defaultdict, deque
from math import ceil
from random import Random
from unicodedata import normalize

from application.prepare_classification import PrepareFrameClassificationUseCase
from framework_domain.bio_conversion import token_offsets


def training_phrase_key(text):
    return PrepareFrameClassificationUseCase.phrase_key(normalize("NFKC", text))


def classification_rows(payload):
    if not isinstance(payload, list) or not payload:
        raise ValueError("Для классификатора нужен непустой список записей")
    rows = []
    for index, row in enumerate(payload, 1):
        if not isinstance(row, dict):
            raise ValueError(f"Запись {index}: нужна запись с текстом и классом")
        text = row.get("text", row.get("Текстовое описание проблемы"))
        label = row.get("class", row.get("category", row.get("Класс")))
        if not isinstance(text, str) or not text.strip() or not isinstance(label, str) or not label.strip():
            raise ValueError(f"Запись {index}: нужны непустые текст и класс")
        rows.append({**row, "text": text, "class": label})
    return rows


def bio_types(labels):
    if not labels or any(not isinstance(label, str) for label in labels):
        raise ValueError("Нужен список BIO-меток")
    names = {label[2:] for label in labels if label.startswith("B-") and len(label) > 2}
    expected = {"O", *(f"{prefix}-{name}" for name in names for prefix in ("B", "I"))}
    if not names or set(labels) != expected or len(labels) != len(expected):
        raise ValueError("Карта BIO должна содержать O и по одной паре B-/I- для каждой сущности")
    return names


def validate_bio_records(records, labels, *, categories=None, entities=None):
    if not isinstance(records, list) or not records:
        raise ValueError("Для NER нужен непустой список BIO-записей")
    known = set(labels)
    for index, row in enumerate(records, 1):
        if not isinstance(row, dict):
            raise ValueError(f"Запись {index}: нужен объект с tokens и labels")
        tokens, tags = row.get("tokens"), row.get("labels")
        if not isinstance(tokens, list) or not tokens or any(
            not isinstance(token, str) or not token.strip() for token in tokens
        ):
            raise ValueError(f"Запись {index}: нужен непустой список токенов")
        if not isinstance(tags, list) or len(tokens) != len(tags):
            raise ValueError(f"Запись {index}: количество токенов и BIO-меток не совпадает")
        if "text" in row:
            try:
                token_offsets(row["text"], tokens)
            except ValueError as exc:
                raise ValueError(f"Запись {index}: {exc}") from exc
        category = row.get("class", row.get("category"))
        if categories is not None and category is not None and (
            not isinstance(category, str) or category not in categories
        ):
            raise ValueError(f"Запись {index}: категория {category!r} отсутствует в активной схеме")
        scope = row.get("annotated_entities")
        if entities is not None and scope is not None and (
            not isinstance(scope, list) or any(not isinstance(name, str) for name in scope)
            or not entities <= set(scope)
        ):
            raise ValueError(f"Запись {index}: разметка выбранной сущности не подтверждена")
        previous = "O"
        for position, tag in enumerate(tags, 1):
            if not isinstance(tag, str) or tag not in known:
                raise ValueError(f"Запись {index}, токен {position}: недопустимая BIO-метка {tag!r}")
            if tag.startswith("I-") and previous not in {f"B-{tag[2:]}", tag}:
                raise ValueError(f"Запись {index}, токен {position}: {tag} без начала сущности")
            previous = tag


def related_groups(rows, text_of):
    """Keep normalized duplicates and explicitly related variants together."""
    parents, sources = {}, {}

    def root(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    keys = []
    for index, row in enumerate(rows, 1):
        key = training_phrase_key(text_of(row))
        parents.setdefault(key, key)
        keys.append(key)
        if "group_id" in row:
            group = row["group_id"]
            if not isinstance(group, str) or not group.strip():
                raise ValueError(f"Запись {index}: group_id должен быть непустой строкой")
            first, second = sorted((root(key), root(sources.setdefault(group, key))))
            parents[second] = first
    return [root(key) for key in keys]


def validation_groups(group_labels, *, seed=42, require_all=True):
    """Reserve positive groups in both partitions, then fill a roughly 20% holdout."""
    if len(group_labels) < 2:
        raise ValueError("Для обучения и проверки нужны хотя бы две независимые группы фраз")
    by_label = defaultdict(set)
    keys = sorted(group_labels)
    Random(seed).shuffle(keys)
    rank = {key: index for index, key in enumerate(keys)}
    for key, labels in group_labels.items():
        for label in labels:
            by_label[label].add(key)
    rare = {label for label, groups in by_label.items() if len(groups) < 2}
    if require_all and rare:
        raise ValueError(
            "Нужны положительные примеры как минимум в двух независимых группах для: "
            + ", ".join(sorted(rare))
        )
    targets = by_label.keys() - rare
    rejected = set()

    def keeps_training(key, heldout):
        return all(by_label[label] - heldout - {key} for label in group_labels[key])

    def cover(heldout, missing):
        if not missing:
            return heldout
        if heldout in rejected:
            return None
        options = {
            label: [key for key in by_label[label] - heldout if keeps_training(key, heldout)]
            for label in missing
        }
        label = min(options, key=lambda item: (len(options[item]), item))
        for key in sorted(options[label], key=lambda item: (-len(group_labels[item] & missing), rank[item])):
            found = cover(heldout | {key}, missing - group_labels[key])
            if found is not None:
                return found
        rejected.add(heldout)
        return None

    heldout = cover(frozenset(), targets)
    if heldout is None:
        raise ValueError("Связанные примеры нельзя разделить с покрытием меток в обеих выборках")
    heldout = set(heldout)
    limit = min(len(keys) - 1, max(len(heldout), ceil(0.2 * len(keys))))
    remaining = Counter({label: len(groups - heldout) for label, groups in by_label.items()})
    signatures = {key: tuple(sorted(group_labels[key])) for key in keys}
    sizes = Counter(signatures.values())
    counts = Counter(signatures[key] for key in heldout)
    candidates = defaultdict(deque)
    for key in keys:
        if key not in heldout:
            candidates[signatures[key]].append(key)
    while len(heldout) < limit and candidates:
        signature = max(candidates, key=lambda group: (sizes[group] * limit / len(keys) - counts[group],
                                                       -rank[candidates[group][0]]))
        if any(remaining[label] == 1 for label in signature):
            del candidates[signature]
            continue
        heldout.add(candidates[signature].popleft())
        counts[signature] += 1
        remaining.subtract(signature)
        if not candidates[signature]:
            del candidates[signature]
    if not heldout or len(heldout) == len(keys):
        raise ValueError("Не удалось сформировать непустые обучающую и валидационную выборки")
    return heldout


def _partition(rows, keys, group_labels, *, require_all):
    heldout = validation_groups(group_labels, require_all=require_all)
    indices = ([i for i, key in enumerate(keys) if key not in heldout],
               [i for i, key in enumerate(keys) if key in heldout])
    return (
        [rows[i] for i in indices[0]],
        [rows[i] for i in indices[1]],
        {"seed": 42, "grouped_by": "normalized_phrase_or_group_id",
         "train_indices": indices[0], "validation_indices": indices[1],
         "train_queries": sorted(set(keys) - heldout), "validation_queries": sorted(heldout)},
    )


def split_classification(rows, *, categories=None, model_labels=None):
    rows = classification_rows(rows)
    labels = {row["class"] for row in rows}
    if categories is not None and (unknown := labels - set(categories)):
        raise ValueError("Категории отсутствуют в активной схеме: " + ", ".join(sorted(unknown)))
    if model_labels is not None and (unknown := labels - set(model_labels)):
        raise ValueError("Категории отсутствуют в исходных весах: " + ", ".join(sorted(unknown)))
    if len(labels if model_labels is None else model_labels) < 2:
        raise ValueError("Для BERT-классификатора нужны как минимум две выходные категории")
    keys = related_groups(rows, lambda row: row["text"])
    groups, phrases = defaultdict(set), {}
    for key, row in zip(keys, rows):
        phrase, label = training_phrase_key(row["text"]), row["class"]
        if phrases.setdefault(phrase, label) != label:
            raise ValueError(f"Одинаковая нормализованная фраза имеет разные категории: {row['text']!r}")
        groups[key].add(label)
    return _partition(rows, keys, groups, require_all=True)


def split_ner(rows, labels, *, categories=None, entities=None):
    bio_types(labels)
    validate_bio_records(rows, labels, categories=categories, entities=entities)
    keys = related_groups(rows, lambda row: row.get("text", " ".join(row["tokens"])))
    groups = defaultdict(set)
    positives = Counter()
    for key, row in zip(keys, rows):
        observed_in_row = {tag[2:] for tag in row["labels"] if tag.startswith("B-")}
        groups[key].update(f"positive:{name}" for name in observed_in_row)
        if not observed_in_row:
            groups[key].add("background")
    for names in groups.values():
        positives.update(name for name in names if name.startswith("positive:"))
    observed = set(positives)
    if not observed:
        raise ValueError("В BIO-наборе нет положительных примеров сущностей")
    if len(observed) == 1 and next(iter(positives.values())) < 2:
        name, = observed
        raise ValueError(f"Для {name.removeprefix('positive:')} нужны положительные примеры в двух независимых группах")
    train, validation, split = _partition(rows, keys, groups, require_all=False)
    if not any(key.startswith("B-") for row in validation for key in row["labels"]):
        raise ValueError("Нельзя выделить положительный пример в validation, сохранив метки в train")
    return train, validation, split
