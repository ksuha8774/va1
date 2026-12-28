"""Export the model's existing phrase annotations as GLiNER training records."""
from collections import defaultdict

from application.prepare_classification import PrepareFrameClassificationUseCase
from framework_domain.entity_types import EntityCode, TrainingMention, TrainingPhrase
from tools.data_generation.domain.frame_bio import ACCEPTED, MATCHED


phrase_key = PrepareFrameClassificationUseCase.phrase_key


def accepted_phrase(text, tokens, entities, results):
    """Keep accepted independent layers with their original character bounds."""
    scope, mentions = [], []
    for name, entity in entities.items():
        result = results.get(name)
        if result is None or result["status"] not in ACCEPTED:
            continue
        matches = result["matches"]
        if bool(matches) != (result["status"] == MATCHED):
            raise ValueError(f"Inconsistent annotation status for {name}: {text!r}")
        scope.append(name)
        for match in matches:
            start, end = match["start"], match["end"]
            if not 0 <= start < end <= len(text) or match["text"] != text[start:end]:
                raise ValueError(f"Annotation does not match the source text for {name}: {text!r}")
            codes = match["codes"]
            mentions.append(TrainingMention(entity, start, end, EntityCode(codes[0] if len(codes) == 1 else "")))
    return TrainingPhrase(text, tokens, mentions, scope)


def span_example(phrase, splitter, *, max_len, max_types):
    words = list(splitter(phrase.text))
    if not words or len(words) > max_len:
        return None, {}, "empty_or_too_long"
    starts = {start: index for index, (_, start, _) in enumerate(words)}
    ends = {end: index for index, (_, _, end) in enumerate(words)}
    mentions = defaultdict(list)
    for mention in phrase.mentions:
        mentions[mention.entity.name].append(mention)

    spans, negatives, excluded = set(), [], {}
    for name in phrase.annotated_entities:
        layer = mentions[name]
        if any(mention.start not in starts or mention.end not in ends
               or starts[mention.start] > ends[mention.end] for mention in layer):
            excluded[name] = "span_not_aligned_to_gliner_tokens"
            continue
        if layer:
            spans.update((starts[mention.start], ends[mention.end], name) for mention in layer)
        else:
            negatives.append(name)
    if len(phrase.annotated_entities) - len(excluded) > max_types:
        return None, excluded, "too_many_active_types"
    if not spans and not negatives:
        return None, excluded, "no_active_types"
    return {"tokenized_text": [word for word, _, _ in words],
            "ner": [list(span) for span in sorted(spans)], "negatives": negatives}, excluded, None


def intent_labels(frames, mode):
    if mode not in {"description", "name"}:
        raise ValueError(f"Unknown GLiNER intent label mode: {mode}")
    categories = {frame.category.name: getattr(frame.category, mode) for frame in frames}
    if (not categories or any(not isinstance(label, str) or not label.strip() for label in categories.values())
            or len({phrase_key(label) for label in categories.values()}) != len(categories)):
        raise ValueError(f"Для GLiNER нужны непустые уникальные Category.{mode}")
    return categories


def intent_examples(frames, splitter, holdout_keys, *, max_len, max_types, label_mode="description"):
    categories = intent_labels(frames, label_mode)
    if len(categories) > max_types:
        raise ValueError("The number of intent labels exceeds GLiNER max_types")

    groups = {}
    for frame in frames:
        for text in frame.category.phrases:
            key = phrase_key(text)
            if key not in groups:
                groups[key] = (text, set())
            groups[key][1].add(frame.category.name)

    dataset, audit = [], []
    for key, (text, names) in groups.items():
        record = {"text": text, "categories": sorted(names)}
        audit.append(record)
        if key in holdout_keys:
            record["excluded"] = "independent_test"
            continue
        if len(names) != 1:
            record["excluded"] = "conflicting_categories"
            continue
        tokens = [word for word, _, _ in splitter(text)]
        if not tokens or len(tokens) > max_len:
            record["excluded"] = "empty_or_too_long"
            continue
        name = next(iter(names))
        record["dataset_index"] = len(dataset)
        dataset.append({"tokenized_text": tokens, "ner": [[0, len(tokens) - 1, categories[name]]],
                        "negatives": [label for other, label in categories.items() if other != name]})
    return dataset, audit
