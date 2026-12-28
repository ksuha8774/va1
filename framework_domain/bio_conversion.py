"""Строгое обратимое преобразование BIO ↔ фраза информационной модели."""
import re
from framework_domain.entity_types import EntityCode, TrainingMention, TrainingPhrase

TOKEN_PATTERN = re.compile(r"\w+(?:[-‐‑–]\w+)*|[^\w\s]", re.UNICODE)


def token_offsets(text, tokens):
    """Выравнивает исходные токены без изменения пунктуации и пробелов."""
    if not isinstance(text, str) or not text.strip() or not isinstance(tokens, list) or not tokens:
        raise ValueError("Нужны непустой текст и список токенов")
    offsets, position = [], 0
    for token in tokens:
        if not isinstance(token, str) or not token or token.isspace():
            raise ValueError("Токены должны быть непустыми строками")
        start = text.find(token, position)
        if start < 0 or text[position:start].strip():
            raise ValueError(f"Токен {token!r} не соответствует исходному тексту")
        position = start + len(token)
        offsets.append((start, position))
    if text[position:].strip():
        raise ValueError("Токены не покрывают конец исходного текста")
    return offsets


def resolve_label(label, entities):
    # ORDER_MAIN_MAIN → ORDER_MAIN + MAIN, а не ORDER + MAIN_MAIN.
    for name in sorted(entities, key=lambda value: (-len(value), value)):
        if label == name:
            return entities[name], ""
        if label.startswith(name + "_"):
            code = label[len(name) + 1:]
            if not code:
                raise ValueError("Код значения после '_' не может быть пустым")
            return entities[name], code
    raise ValueError(f"Неизвестная сущность в BIO-метке: {label}")


def from_bio(record, entities, annotated_entities=None, source="", category_origin="explicit"):
    tokens, labels = record["tokens"], record["labels"]
    offsets = token_offsets(record["text"], tokens)
    if not isinstance(labels, list) or len(tokens) != len(labels):
        raise ValueError("Количество токенов и BIO-меток не совпадает")
    mentions, current = [], None
    observed = set()
    for index, label in enumerate(labels):
        if label == "O":
            current = None
            continue
        if not isinstance(label, str) or not label.startswith(("B-", "I-")) or len(label) < 3:
            raise ValueError(f"Недопустимая BIO-метка: {label!r}")
        entity, code = resolve_label(label[2:], entities)
        observed.add(entity.name)
        if label.startswith("B-"):
            current = TrainingMention(entity, *offsets[index], EntityCode(code))
            mentions.append(current)
        elif current is None or current.entity.name != entity.name or current.entity_code.code != code:
            raise ValueError(f"Метка {label} без соответствующей B-метки на токене {index}")
        else:
            current.end = offsets[index][1]
    scope = set(annotated_entities if annotated_entities is not None else observed)
    if not scope.issubset(entities) or not observed.issubset(scope):
        raise ValueError("Метки выходят за пределы указанных размеченных сущностей")
    return TrainingPhrase(record["text"], list(tokens), mentions, sorted(scope),
                          [source] if source else [], category_origin)


def from_spans(text, spans, entities, annotated_entities, source="", category_origin="reviewed"):
    matches = list(TOKEN_PATTERN.finditer(text))
    phrase = TrainingPhrase(text, [match.group() for match in matches],
                            [TrainingMention(entities[span["entity"]], span["start"], span["end"],
                                             EntityCode(span.get("code", ""))) for span in spans],
                            sorted(annotated_entities), [source] if source else [], category_origin)
    to_bio(phrase)  # Проверяем границы и отсутствие пересечений при вводе.
    return phrase


def to_bio(phrase, category=None, entity=None, use_codes=True):
    offsets = token_offsets(phrase.text, phrase.tokens)
    scope = set(phrase.annotated_entities)
    if entity is not None and entity not in scope:
        raise ValueError(f"Разметка сущности {entity} в этой фразе неизвестна")
    labels = ["O"] * len(offsets)
    for mention in sorted(phrase.mentions, key=lambda item: (item.start, item.end, item.entity.name)):
        if mention.entity.name not in scope:
            raise ValueError("Фрагмент не входит в область известной разметки")
        if entity is not None and mention.entity.name != entity:
            continue
        indices = [index for index, (start, end) in enumerate(offsets)
                   if mention.start <= start and end <= mention.end]
        if (not indices or offsets[indices[0]][0] != mention.start
                or offsets[indices[-1]][1] != mention.end):
            raise ValueError("Границы сущности должны совпадать с границами токенов")
        if any(labels[index] != "O" for index in indices):
            raise ValueError("Пересекающиеся сущности нельзя представить одним BIO-слоем")
        label = mention.label if use_codes else mention.entity.name
        for position, index in enumerate(indices):
            labels[index] = ("B-" if position == 0 else "I-") + label
    result = {"text": phrase.text, "tokens": list(phrase.tokens), "labels": labels}
    if category is not None:
        result["class"] = category
    return result


def reviewed_entity_bio(phrase, entity, category=None, use_codes=True):
    """Return a layer only when the phrase explicitly records its review."""
    if entity not in phrase.annotated_entities:
        return None
    row = to_bio(phrase, category, entity, use_codes)
    row["annotated_entities"] = [entity]
    return row
