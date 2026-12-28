"""Independent, weak BIO annotation of the entities declared by a Frame."""
from collections import defaultdict
from dataclasses import dataclass
import re

from framework_domain.bio_conversion import TOKEN_PATTERN, to_bio
from framework_domain.entity_types import EntityCode, TrainingMention, TrainingPhrase
from tools.data_generation.domain.morphology import Morphology


MATCHED, ABSENT, AMBIGUOUS, UNKNOWN = "MATCHED", "ABSENT", "AMBIGUOUS", "UNKNOWN"
ACCEPTED = {MATCHED, ABSENT}
METHOD_RANK = {"exact": 3, "synonym": 3, "value_regex": 2, "morphology": 1, "entity_regex": 0}
HYPHENS = str.maketrans("‐‑–", "---")
POS_FAMILY = {"ADJS": "ADJF", "PRTS": "PRTF", "INFN": "VERB", "GRND": "VERB"}


class FrameMorphology(Morphology):
    """Use grammatical readings of all parts of speech, including actions."""

    @staticmethod
    def normalize(text):
        return Morphology.normalize(text).translate(HYPHENS)

    def keys(self, text, include_predicates=False):
        return self._keys(text, lexical=False)

    def lexical_keys(self, text):
        return self._keys(text, lexical=True)

    def proper_name_keys(self, text):
        if not text[:1].isupper():
            return frozenset()
        readings = self.parses(text)
        if not readings or not readings[0].tag.grammemes & {"Name", "Surn", "Patr", "Geox"}:
            return frozenset()
        return self.lexical_keys(text)

    def _keys(self, text, lexical):
        word = self.normalize(text)
        cache_key = word, lexical
        if cache_key not in self._key_cache:
            if not any(char.isalpha() for char in word):
                keys = {(word, "LITERAL")}
            else:
                readings = self.plausible(word) if lexical else self.parses(word)
                if lexical and readings:
                    known = [parse for parse in readings if parse.is_known]
                    if known:
                        # Keep tied dictionary readings (e.g. adjective and
                        # participle). Predicted rare words have no such anchor.
                        best = known[0].score
                        families = {POS_FAMILY.get(str(p.tag.POS), str(p.tag.POS)) for p in known if p.score == best}
                        readings = [p for p in known if POS_FAMILY.get(str(p.tag.POS), str(p.tag.POS)) in families]
                keys = {(self.normalize(p.normal_form), POS_FAMILY.get(str(p.tag.POS), str(p.tag.POS)))
                        for p in readings if p.tag.POS}
                parts = word.split("-")
                if len(parts) > 1 and all(parts):
                    lemmas = [next((p.normal_form for p in self.parses(part)), part) for part in parts]
                    keys.add((self.normalize("-".join(lemmas)), "COMPOUND"))
            self._key_cache[cache_key] = frozenset(keys)
        return self._key_cache[cache_key]


@dataclass(frozen=True)
class Candidate:
    start: int
    end: int
    value: str
    code: str
    method: str
    priority: int


def _tokens(text):
    return tuple(match.group() for match in TOKEN_PATTERN.finditer(text))


def _compile(pattern, entity, value=None):
    try:
        return re.compile(pattern, re.IGNORECASE)
    except (re.error, TypeError, ValueError) as exc:
        location = entity if value is None else f"{entity}, значение {value!r}"
        raise ValueError(f"Некорректное регулярное выражение ({location}): {pattern!r}: {exc}") from exc


def _overlap(a, b):
    return a[0] < b[1] and b[0] < a[1]


def _strength(candidates):
    return max((-item.priority, METHOD_RANK[item.method]) for item in candidates)


def _dominates(a, b, groups):
    left, right = groups[a], groups[b]
    contains = a[0] <= b[0] and b[1] <= a[1]
    same_values = {(item.value, item.code) for item in left} == {(item.value, item.code) for item in right}
    if same_values and (contains or (b[0] <= a[0] and a[1] <= b[1])):
        # A complete mention of the same value wins over its shorter alias.
        return contains
    return _strength(left) > _strength(right) or (_strength(left) == _strength(right) and contains)


def _report_span(text, token_matches, entity, bounds, candidates):
    start, end = token_matches[bounds[0]].start(), token_matches[bounds[1] - 1].end()
    best = max(candidates, key=lambda item: METHOD_RANK[item.method])
    return {
        "entity": entity, "start": start, "end": end, "text": text[start:end],
        "values": sorted({item.value for item in candidates}),
        "codes": sorted({item.code for item in candidates}),
        "method": best.method,
        "candidates": [{"canonical_value": item.value if item.method != "entity_regex" else None,
                        "entity_code": item.code, "match_method": item.method, "priority": item.priority}
                       for item in candidates],
    }


class FrameBioAnnotator:
    def __init__(self, morph_analyzer, context=None, semantic_diagnostics=False):
        self.morphology = FrameMorphology(morph_analyzer)
        self.context = context
        self.semantic_diagnostics = semantic_diagnostics
        self._indices = {}
        self._frames = {}

    def _index(self, entity):
        exact, morphological, regexes = defaultdict(list), defaultdict(list), []
        for value in entity.values:
            code = value.entity_code.code
            canonical = _tokens(value.value)
            canonical_keys = tuple(map(self.morphology.lexical_keys, canonical))
            for alias in dict.fromkeys([value.value, *value.synonyms]):
                words = _tokens(alias)
                if not words:
                    continue
                normalized = tuple(map(self.morphology.normalize, words))
                signature = tuple(map(self.morphology.lexical_keys, words))
                prefix = len(words) - len(canonical)
                if (prefix > 0 and canonical_keys
                        and all(any(pos == "PREP" for _, pos in keys) for keys in signature[:prefix])
                        and all(a & b for a, b in zip(signature[prefix:], canonical_keys))):
                    # An alias that wraps the canonical name in prepositions
                    # supplies context; those words are outside the mention.
                    words, normalized, signature = words[prefix:], normalized[prefix:], signature[prefix:]
                exact_keys = signature
                # For grammatical variants of a canonical word, keep its
                # family when the variant has that reading (including homonyms).
                if len(words) == len(canonical):
                    aligned = []
                    for word, base_keys, preferred in zip(words, canonical_keys, signature):
                        actual = self.morphology.keys(word)
                        families = {pos for _, pos in base_keys}
                        aligned.append((actual & base_keys) or frozenset(
                            key for key in preferred if key[1] in families) or preferred)
                    signature = tuple(aligned)
                method = "exact" if alias == value.value else "synonym"
                exact[normalized[0]].append((normalized, exact_keys, value.value, code, method, value.priority))
                if all(signature):
                    for key in sorted(signature[0]):
                        morphological[key].append((signature, value.value, code, value.priority))
            for pattern in value.patterns:
                regexes.append((_compile(pattern, entity.name, value.value), value.value, code, value.priority))
        regexes.extend((_compile(pattern, entity.name), None, "", 1) for pattern in entity.regex)
        return exact, morphological, regexes

    def _slot_entities(self, frame):
        key = id(frame)
        if key not in self._frames:
            entities = {slot.entity.name: slot.entity for slot in frame.slots}
            self._frames[key] = frame, entities
            for entity in entities.values():
                if id(entity) not in self._indices:
                    self._indices[id(entity)] = self._index(entity)
        return self._frames[key][1]

    def validate(self, frames):
        for frame in frames:
            self._slot_entities(frame)

    def _find(self, entity, text, spans, words, base_keys, context_keys):
        exact, morphological, regexes = self._indices[id(entity)]
        candidates, context_conflicts, invalid_boundaries = set(), [], []
        for start, word in enumerate(words):
            for pattern, signature, value, code, method, priority in exact.get(word, ()):
                end = start + len(pattern)
                if words[start:end] != pattern:
                    continue
                if (len(pattern) == 1 and signature[0] & base_keys[start]
                        and not signature[0] & context_keys[start]):
                    a, b = spans[start].span()
                    context_conflicts.append({"entity": entity.name, "start": a, "end": b,
                                              "text": text[a:b], "value": value})
                    continue
                candidates.add(Candidate(start, end, value, code, method, priority))
            for key in base_keys[start] | context_keys[start]:
                for signature, value, code, priority in morphological.get(key, ()):
                    # A complete multiword dictionary construction is evidence
                    # even when a tagger disagrees on the POS of one component.
                    actual = base_keys if len(signature) > 1 else context_keys
                    end = start + len(signature)
                    if end <= len(words) and all(a & b for a, b in zip(signature, actual[start:end])):
                        candidates.add(Candidate(start, end, value, code, "morphology", priority))
        if regexes:
            starts = {m.start(): i for i, m in enumerate(spans)}
            ends = {m.end(): i + 1 for i, m in enumerate(spans)}
            for regex, value, code, priority in regexes:
                for match in regex.finditer(text):
                    a, b = match.span()
                    if a == b:
                        continue
                    if a not in starts or b not in ends:
                        invalid_boundaries.append({"entity": entity.name, "start": a, "end": b,
                                                   "text": match.group(), "pattern": regex.pattern})
                        continue
                    method = "entity_regex" if value is None else "value_regex"
                    candidates.add(Candidate(starts[a], ends[b], match.group() if value is None else value,
                                             code, method, priority))
        return candidates, context_conflicts, invalid_boundaries

    def _resolve(self, entity, rules, text, spans, candidates, context_conflicts, invalid_boundaries):
        groups, blocked = defaultdict(list), []
        fixed, allowed = rules.get("fixed_value"), rules.get("allowed_values")
        for hit in sorted(candidates, key=lambda c: (c.start, c.end, c.priority, -METHOD_RANK[c.method],
                                                     c.method, c.value, c.code)):
            bounds = hit.start, hit.end
            if (fixed is not None and hit.value != fixed) or (allowed is not None and hit.value not in allowed):
                blocked.append(_report_span(text, spans, entity.name, bounds, [hit]))
            else:
                groups[bounds].append(hit)
        for bounds, hits in groups.items():
            # Prefer a known dictionary value over the raw generic regexp
            # when both describe the exact same tokens.
            named = [hit for hit in hits if hit.method != "entity_regex"]
            hits = named or hits
            groups[bounds] = [hit for hit in hits if (-hit.priority, METHOD_RANK[hit.method]) == _strength(hits)]

        surviving, disputed = [], set()
        pending = list(groups)
        while pending:
            strongest = [bounds for bounds in pending if not any(
                _overlap(bounds, other) and _dominates(other, bounds, groups)
                for other in pending if other != bounds)]
            if not strongest:
                # Opposing evidence can produce a cycle; none of its spans
                # can be safely selected by ordering them arbitrarily.
                disputed.update(pending)
                break
            survivors = [bounds for bounds in strongest if not any(
                bounds != other and _overlap(bounds, other) for other in strongest)]
            surviving.extend(survivors)
            disputed.update(set(strongest) - set(survivors))
            pending = [bounds for bounds in pending if not any(_overlap(bounds, other) for other in strongest)]
        matches = [_report_span(text, spans, entity.name, bounds, groups[bounds])
                   for bounds in sorted(surviving)]
        alternatives = [_report_span(text, spans, entity.name, bounds, groups[bounds])
                        for bounds in sorted(disputed)]
        normalization = [row for row in matches if len({(item["canonical_value"], item["entity_code"])
                         for item in row["candidates"]}) > 1]
        reasons = []
        if disputed:
            reasons.append("boundary_conflict")
        if rules.get("single") and matches and not set.intersection(*(set(row["values"]) for row in matches)):
            reasons.append("single_value_conflict")
        blocked = [row for row in blocked if not any(hit["start"] <= row["start"] and row["end"] <= hit["end"]
                                                    for hit in matches)]
        if blocked:
            reasons.append("outside_frame_rules")
        invalid_boundaries = [row for row in invalid_boundaries
                              if not any(hit["start"] <= row["start"] and row["end"] <= hit["end"] for hit in matches)]
        if invalid_boundaries:
            reasons.append("invalid_token_boundaries")
        if reasons:
            state = AMBIGUOUS
        elif matches:
            state = MATCHED
        elif rules.get("closed_dictionary") is True:
            state = ABSENT
        else:
            state = UNKNOWN
            reasons.append("no_evidence")
        return {
            "status": state, "source": "dictionary", "matches": matches, "reasons": reasons,
            "boundary_conflicts": alternatives, "normalization_ambiguities": normalization,
            "outside_frame_rules": blocked, "context_conflicts": context_conflicts,
            "invalid_boundaries": invalid_boundaries, "type_conflicts": [], "reference_mismatches": [],
        }

    def annotate(self, text, frame):
        spans = list(TOKEN_PATTERN.finditer(text))
        tokens = [span.group() for span in spans]
        words = tuple(map(self.morphology.normalize, tokens))
        base_keys = [self.morphology.keys(word) for word in tokens]
        doc, context_keys = self.context.analyze(text, spans, self.morphology) if self.context else (None, base_keys)
        if self.context:
            context_keys = [keys | self.morphology.proper_name_keys(token)
                            for token, keys in zip(tokens, context_keys)]
        results = {}
        for name, entity in self._slot_entities(frame).items():
            found = self._find(entity, text, spans, words, base_keys, context_keys)
            results[name] = self._resolve(entity, frame.slot_rules.get(name, {}), text, spans, *found)
        suggestions = []
        if self.semantic_diagnostics and self.context:
            ranges = {(row["start"], row["end"]) for result in results.values() for row in result["matches"]}
            occupied = ["I" if any(a <= span.start() and span.end() <= b for a, b in ranges) else "O" for span in spans]
            suggestions = self.context.suggest(text, doc, frame, spans, occupied, [])
        return tokens, results, suggestions


def type_conflicts(frame, results):
    """Independent layers can overlap unless the frame declares mutual exclusion."""
    for index, (name, result) in enumerate(results.items()):
        declared = frame.slot_rules.get(name, {}).get("exclusive_with", ())
        for other, other_result in list(results.items())[index + 1:]:
            if other not in declared and name not in frame.slot_rules.get(other, {}).get("exclusive_with", ()):
                continue
            for left in result["matches"]:
                for right in other_result["matches"]:
                    if not _overlap((left["start"], left["end"]), (right["start"], right["end"])):
                        continue
                    conflict = {"entities": [name, other], "text": f"{left['text']} / {right['text']}"}
                    for item, counterpart in ((result, other_result), (other_result, result)):
                        if item["source"] == "reviewed" and counterpart["source"] != "reviewed":
                            continue
                        item["status"] = AMBIGUOUS
                        item["type_conflicts"].append(conflict)
                        if "exclusive_entity_overlap" not in item["reasons"]:
                            item["reasons"].append("exclusive_entity_overlap")


def bio_row(text, category, tokens, entities, results, names):
    mentions = []
    for name in names:
        for match in results[name]["matches"]:
            codes = match["codes"]
            mentions.append(TrainingMention(entities[name], match["start"], match["end"],
                                            EntityCode(codes[0] if len(codes) == 1 else "")))
    phrase = TrainingPhrase(text, tokens, mentions, list(names))
    return to_bio(phrase, category, use_codes=False)
