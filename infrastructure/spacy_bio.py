"""Общий NLP-слой BIO: контекстная морфология и предложения по словарям Frame.

Векторы показывают близость слов, а не доказывают синонимию. Поэтому новые
смысловые связи остаются предложениями для проверки и не меняют BIO-метки.
"""
from functools import lru_cache
import os


DEFAULT_MODEL = "ru_core_news_lg"
SEMANTIC_THRESHOLD = 0.60
MAX_SEMANTIC_WORDS = 4


def nlp_settings():
    backend = os.environ.get("BIO_NLP_BACKEND", "spacy")
    if backend not in {"spacy", "pymorphy3"}:
        raise ValueError("BIO_NLP_BACKEND: допустимы spacy и pymorphy3")
    return {"backend": backend, "model": os.environ.get("BIO_SPACY_MODEL", DEFAULT_MODEL),
            "semantic_threshold": SEMANTIC_THRESHOLD, "semantic_max_words": MAX_SEMANTIC_WORDS}


@lru_cache(maxsize=2)
def load_spacy(model, require_vectors=True):
    try:
        import spacy
        nlp = spacy.load(model, exclude=["parser", "ner"])
    except (ImportError, OSError) as exc:
        raise ValueError(
            f"Для BIO нужен spaCy и модель {model}. Установите зависимости: "
            "python -m pip install -r requirements.txt. "
            "Для прежнего режима задайте BIO_NLP_BACKEND=pymorphy3."
        ) from exc
    if not {"morphologizer", "lemmatizer"}.issubset(nlp.pipe_names):
        raise ValueError(f"Модель {model} должна содержать morphologizer и lemmatizer")
    if require_vectors and not nlp.vocab.vectors_length:
        raise ValueError(f"Модель {model} не содержит векторов для смысловых предложений; используйте {DEFAULT_MODEL}")
    return nlp


def get_bio_context():
    settings = nlp_settings()
    return SpacyBioContext(load_spacy(settings["model"])) if settings["backend"] == "spacy" else None


def frame_nlp_settings():
    settings = nlp_settings()
    settings["semantic_diagnostics"] = (settings["backend"] == "spacy"
                                        and os.environ.get("BIO_SEMANTIC_DIAGNOSTICS") == "1")
    return settings


def frame_nlp():
    settings = frame_nlp_settings()
    settings["requested_backend"] = settings["backend"]
    if settings["backend"] != "spacy":
        return settings, None
    try:
        model = load_spacy(settings["model"], require_vectors=False)
    except ValueError as exc:
        settings.update(backend="pymorphy3", semantic_diagnostics=False, fallback_reason=str(exc))
        return settings, None
    if settings["semantic_diagnostics"] and not model.vocab.vectors_length:
        settings.update(semantic_diagnostics=False, diagnostics_unavailable="Модель spaCy не содержит векторов")
    return settings, SpacyBioContext(model)


class SpacyBioContext:
    # Сопоставление UD и используемых разметчиком семейств OpenCorpora.
    POS_FAMILIES = {"NOUN": {"NOUN"}, "PROPN": {"NOUN", "ADJF"},
                    "ADJ": {"ADJF", "PRTF"}, "ADV": {"ADVB"}, "NUM": {"NUMR"}}
    CONTENT_POS = {"NOUN", "PROPN", "ADJ", "VERB", "ADV"}

    def __init__(self, nlp):
        self.nlp = nlp
        self._catalogues = {}
        self._phrase_vectors = {}

    def analyze(self, text, token_matches, morphology):
        """Разбираем исходную фразу целиком; BIO-токены и их границы не меняем."""
        doc = self.nlp(text)
        has_context = sum(token.is_alpha for token in doc) > 1
        by_span = {(token.idx, token.idx + len(token.text)): token for token in doc}
        keys = []
        for match in token_matches:
            original = morphology.keys(match.group(), include_predicates=True)
            token = by_span.get((match.start(), match.end()))
            a, b = match.span()
            in_compound = (a > 0 and text[a - 1] in "-‐‑–") or (b < len(text) and text[b] in "-‐‑–")
            # При разной токенизации и неизвестных редких названиях сохраняем
            # словарный разбор, вместо того чтобы терять часть названия.
            if not has_context or in_compound or token is None or not any(p.is_known for p in morphology.plausible(match.group())):
                keys.append(original)
                continue
            families = self.POS_FAMILIES.get(token.pos_, {"VERB"} if token.pos_ == "VERB" else set())
            if token.pos_ == "VERB" and "Part" in token.morph.get("VerbForm"):
                families = {"PRTF"}
            converb = "Conv" in token.morph.get("VerbForm")
            if converb:
                families = {"VERB", "ADVB"}
            compatible = frozenset(key for key in original if key[1] in families or key[1] in {"LITERAL", "COMPOUND"})
            lemma = morphology.normalize(token.lemma_)
            preferred = frozenset(key for key in compatible if key[0] == lemma)
            if converb:
                preferred = preferred | frozenset(key for key in compatible if key[1] == "ADVB")
            # Новостная модель иногда даёт невозможную для известного слова
            # часть речи (например, NOUN для «Расскажи»). Такой прогноз не
            # должен отменять словарь; снимаем неоднозначность, только если
            # предсказанная часть речи поддерживается словарным разбором.
            keys.append((preferred or compatible or original) | frozenset(key for key in original if key[1] == "COMPOUND"))
        return doc, keys

    def _vector(self, words):
        import numpy as np
        vectors = []
        for word in words:
            lexeme = self.nlp.vocab[word.casefold()]
            if not lexeme.has_vector:
                return None
            vectors.append(lexeme.vector)
        if not vectors:
            return None
        vector = np.mean(vectors, axis=0)
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm else None

    def _phrase_vector(self, text):
        if text not in self._phrase_vectors:
            from infrastructure.name_normalization import get_morph
            words = []
            for token in self.nlp.make_doc(text):
                if not token.is_stop and token.is_alpha:
                    word = token.text.casefold()
                    lemma = get_morph().parse(word)[0].normal_form
                    # Значение каталога уже задаёт нужное написание. Первый
                    # изолированный разбор неоднозначного слова может быть иным
                    # («стопа» -> «стоп»), поэтому сначала берём исходное слово.
                    words.append(word if self.nlp.vocab[word].has_vector else lemma)
            self._phrase_vectors[text] = self._vector(words)
        return self._phrase_vectors[text]

    def _catalogue(self, frame):
        import numpy as np
        # Все сущности берём только из выбранного Frame, включая fixed_value.
        signature = tuple((slot.entity.name, id(slot.entity)) for slot in frame.slots)
        fixed_values = tuple((slot.entity.name, getattr(frame, "slot_rules", {}).get(
            slot.entity.name, {}).get("fixed_value")) for slot in frame.slots)
        cache_key = signature, fixed_values
        if cache_key not in self._catalogues:
            rows, vectors = [], []
            for slot in frame.slots:
                fixed = dict(fixed_values)[slot.entity.name]
                for value in slot.entity.values:
                    if fixed is not None and value.value != fixed:
                        continue
                    for alias in dict.fromkeys([value.value, *value.synonyms]):
                        vector = self._phrase_vector(alias)
                        if vector is not None:
                            rows.append({"entity": slot.entity.name, "value": value.value,
                                         "code": value.entity_code.code, "alias": alias,
                                         "word_count": sum(t.is_alpha for t in self.nlp.make_doc(alias))})
                            vectors.append(vector)
            matrix = np.stack(vectors) if vectors else None
            self._catalogues[cache_key] = rows, matrix
        return self._catalogues[cache_key]

    def suggest(self, text, doc, frame, token_matches, labels, reserved):
        """Кандидаты новых синонимов для неизвестных содержательных фрагментов."""
        import numpy as np
        rows, matrix = self._catalogue(frame)
        if matrix is None:
            return []
        spans = {(m.start(), m.end()): i for i, m in enumerate(token_matches)}
        suggestions = []
        for start, first in enumerate(doc):
            if not first.is_alpha or first.is_stop or first.pos_ not in self.CONTENT_POS:
                continue
            for end in range(start + 1, min(len(doc), start + MAX_SEMANTIC_WORDS) + 1):
                tokens = list(doc[start:end])
                if any(not t.is_alpha or t.is_stop or t.pos_ not in self.CONTENT_POS for t in tokens):
                    break
                a, b = first.idx, tokens[-1].idx + len(tokens[-1].text)
                if (a, a + len(first.text)) not in spans or (tokens[-1].idx, b) not in spans:
                    continue
                left, right = spans[(a, a + len(first.text))], spans[(tokens[-1].idx, b)] + 1
                if any(label != "O" for label in labels[left:right]) or any(left < y and right > x for x, y in reserved):
                    continue
                vector = self._vector([t.lemma_ if self.nlp.vocab[t.lemma_.casefold()].has_vector else t.text for t in tokens])
                if vector is None:
                    continue
                scores = matrix @ vector
                alternatives, seen = [], set()
                for index in np.argsort(-scores, kind="stable"):
                    score = float(scores[index])
                    if score < SEMANTIC_THRESHOLD:
                        break
                    row = rows[index]
                    # Близость одного общего слова не переносит условия
                    # целой фразы: «боль» не означает «боль больше нет».
                    if row["word_count"] != len(tokens):
                        continue
                    identity = row["entity"], row["value"]
                    if identity in seen:
                        continue
                    seen.add(identity)
                    alternatives.append({key: value for key, value in row.items() if key != "word_count"} | {"similarity": round(score, 4)})
                    if len(alternatives) == 3:
                        break
                if alternatives:
                    suggestions.append({"text": text[a:b], "start": a, "end": b,
                                        "method": "spacy_vectors", "requires_review": True,
                                        "alternatives": alternatives})
        return suggestions
