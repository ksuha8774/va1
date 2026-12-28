# infrastructure/bio_tagger.py
"""
BIO-разметчик токенов по словарю EntityValue.
Используется в AnnotateTicketsUseCase.
"""
import re
from typing import List

from framework_domain.entity_types import SlotDescription


def simple_tokenize(text: str) -> List[str]:
    """Токенизация по пробелам с отделением знаков препинания."""
    tokens = []
    for part in text.split():
        match = re.match(r'^(.*?)([,.!?;:)]+)$', part)
        if match and match.group(1):
            tokens.append(match.group(1))
            tokens.append(match.group(2))
        else:
            tokens.append(part)
    return [t for t in tokens if t]


def find_span(tokens: List[str], phrase: str) -> List[int]:
    """
    Ищет phrase в списке токенов.
    Сначала точное совпадение, затем нечёткое через rapidfuzz (>= 85%).
    Возвращает список индексов или пустой список.
    """
    phrase_tokens = phrase.lower().split()
    n = len(phrase_tokens)
    if n == 0:
        return []

    for start in range(len(tokens) - n + 1):
        window = [t.lower().strip('.,!?;:') for t in tokens[start:start + n]]
        if window == phrase_tokens:
            return list(range(start, start + n))
        try:
            from rapidfuzz import fuzz
            if fuzz.ratio(' '.join(window), ' '.join(phrase_tokens)) >= 85:
                return list(range(start, start + n))
        except ImportError:
            pass
    return []


def bio_tag(
    tokens: List[str],
    all_slots: List[SlotDescription],
    active_entity_names: List[str],
) -> List[str]:
    """
    Строит BIO-разметку токенов по словарю EntityValue.

    Для каждой активной сущности перебирает все значения и синонимы,
    ищет совпадение в токенах и проставляет B-/I- метки.
    """
    labels = ['O'] * len(tokens)

    for sd in all_slots:
        entity = sd.entity
        if entity.name not in active_entity_names:
            continue

        for ev in entity.values:
            variants   = [ev.value] + ev.synonyms
            code       = ev.entity_code.code if ev.entity_code.code else ""
            bio_b = f"B-{entity.name}" + (f"_{code}" if code else "")
            bio_i = f"I-{entity.name}" + (f"_{code}" if code else "")

            for variant in variants:
                if not variant.strip():
                    continue
                indices = find_span(tokens, variant)
                if indices and all(labels[i] == 'O' for i in indices):
                    labels[indices[0]] = bio_b
                    for i in indices[1:]:
                        labels[i] = bio_i

    return labels
