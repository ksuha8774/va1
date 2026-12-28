# tools/data_generation/domain/bio_tagger.py
import re
from typing import List, Dict, Optional
from tools.data_generation.domain.entities import BioRecord


class BioTagger:
    """
    Разметчик слотов в формате BIO (Beginning-Inside-Outside).
    Принимает текст и словарь {slot_name: value}.

    Если передан entity_index ({slot_name: Entity}), использует EntityValue.code
    для составных меток вида B-DOCUMENT_SF, B-DOCUMENT_NAKL и т.д.
    Если code не задан или entity_index не передан — использует просто B-SLOT_NAME.
    """

    def __init__(self, entity_index: Optional[Dict] = None, use_codes: bool = True, morph_analyzer=None, context_tagger=None):
        """
        entity_index: {entity_name: Entity} — для определения кода значения.
        use_codes: если True — формирует метки B-DOCUMENT_SF (per-entity режим).
                   если False — формирует метки B-DOCUMENT (universal режим).
        """
        self.entity_index = entity_index or {}
        self.use_codes = use_codes
        self.context_tagger = context_tagger
        if context_tagger is not None and morph_analyzer is None:
            raise ValueError("Контекстная BIO-разметка требует morph_analyzer")
        self.morphology = None
        if morph_analyzer is not None:
            from tools.data_generation.domain.morphology import Morphology
            self.morphology = Morphology(morph_analyzer)

    def _resolve_label(self, slot_name: str, slot_value: str) -> str:
        """
        Определяет BIO-метку для слота и его значения.
        Если use_codes=True и EntityValue имеет код — возвращает SLOT_NAME_CODE.
        Если use_codes=False — возвращает просто SLOT_NAME (universal режим).
        """
        if not self.use_codes:
            return slot_name

        entity = self.entity_index.get(slot_name)
        if not entity:
            return slot_name

        slot_value_lower = slot_value.lower()
        for ev in entity.values:
            candidates = [ev.value] + ev.synonyms
            if any(c.lower() == slot_value_lower for c in candidates):
                if ev.entity_code.code:
                    return f"{slot_name}_{ev.entity_code.code}"
                break

        return slot_name

    def tag(self, text: str, slots: dict) -> BioRecord:
        tokens = self._tokenize(text)
        labels = ["O"] * len(tokens)

        # Собираем все варианты поиска: (label, [варианты текста])
        # Длинные варианты первыми чтобы избежать перекрытий
        search_tasks = []
        for slot_name, slot_value in slots.items():
            label = self._resolve_label(slot_name, str(slot_value))
            entity = self.entity_index.get(slot_name)

            # Все варианты для поиска: значение + синонимы EntityValue
            variants = [str(slot_value)]
            if entity:
                for ev in entity.values:
                    candidates = [ev.value] + ev.synonyms
                    if any(c.lower() == str(slot_value).lower() for c in candidates):
                        # Нашли нужный EntityValue — добавляем все его синонимы
                        variants = candidates
                        break

            # Сортируем варианты по длине (длинные первыми)
            variants_sorted = sorted(set(v.lower() for v in variants), key=lambda x: -len(x))
            search_tasks.append((label, variants_sorted))

        # Сортируем задачи по длине самого длинного варианта
        search_tasks.sort(key=lambda t: -max(len(v) for v in t[1]))

        for label, variants in search_tasks:
            for variant in variants:
                sv_tokens = self._tokenize(variant)
                n = len(sv_tokens)
                if n == 0:
                    continue
                for i in range(len(tokens) - n + 1):
                    if (
                        [t.lower() for t in tokens[i:i + n]] == sv_tokens
                        and all(labels[i + j] == "O" for j in range(n))
                    ):
                        labels[i] = f"B-{label}"
                        for j in range(1, n):
                            labels[i + j] = f"I-{label}"
                        # Не прерываем — ищем все вхождения в тексте

        return BioRecord(tokens=tokens, labels=labels)

    def tag_frame(self, text, frame):
        """Размечает фразу по словарям слотов Frame и необязательной морфологии.

        Возвращает существующий BioRecord и сведения для проверки результата.
        Исходный tag(text, slots) сохраняет прежний контракт и поведение.
        """
        if self.use_codes:
            raise ValueError("Для фреймов используйте use_codes=False: метки относятся к сущностям")
        token_matches = list(re.finditer(r"\w+|[^\w\s]", text, flags=re.UNICODE))
        tokens = [match.group() for match in token_matches]
        normalize = lambda value: value.casefold().replace("ё", "е")
        normalized = [normalize(token) for token in tokens]
        morph_tokens = [self.morphology.keys(token) for token in tokens] if self.morphology else []
        doc = None
        if self.context_tagger is not None:
            doc, morph_tokens = self.context_tagger.analyze(text, token_matches, self.morphology)
        cache = getattr(self, "_frame_dictionary_index", {})
        self._frame_dictionary_index = cache
        candidates = {}
        blocked = []
        context_conflicts = []
        for slot in frame.slots:
            entity = slot.entity
            cache_key = (entity.name, id(entity))
            if cache_key not in cache:
                by_first = {}
                morph_index = {}
                for value in entity.values:
                    canonical = self._tokenize(value.value)
                    for variant in [value.value, *value.synonyms]:
                        parts = tuple(normalize(token) for token in self._tokenize(variant))
                        if (self.morphology and entity.name in {"OBJECT_NAME", "LOCATION"}
                                and not self.morphology.valid_name_parts(parts)):
                            continue
                        if parts:
                            by_first.setdefault(parts[0], []).append((parts, value.value, value.entity_code.code))
                            if self.morphology:
                                pattern = self.morphology.pattern(parts, canonical, entity.name,
                                                                  include_predicates=self.context_tagger is not None)
                                if pattern:
                                    for key in pattern[0]:
                                        morph_index.setdefault(key, set()).add((pattern, value.value, value.entity_code.code))
                cache[cache_key] = by_first, morph_index
            fixed = getattr(frame, "slot_rules", {}).get(entity.name, {}).get("fixed_value")
            for start, token in enumerate(normalized):
                exact_index, morph_index = cache[cache_key]
                hits = []
                for parts, value, code in exact_index.get(token, ()):
                    end = start + len(parts)
                    if tuple(normalized[start:end]) != parts:
                        continue
                    # Явный синоним тоже может оказаться омонимом в предложении:
                    # существительное «пила» и глагол «она пила воду».
                    if self.context_tagger is not None and len(parts) == 1:
                        expected = tuple(self.morphology.keys(part) or self.morphology.keys(part, include_predicates=True) for part in parts)
                        if all(expected) and not all(wanted & actual for wanted, actual in zip(expected, morph_tokens[start:end])):
                            a, b = token_matches[start].start(), token_matches[end - 1].end()
                            context_conflicts.append({"entity":entity.name,"text":text[a:b],
                                                      "start":a,"end":b,"value":value})
                            continue
                    hits.append((end, value, code, "exact"))
                if self.morphology:
                    patterns = {pattern for key in morph_tokens[start] for pattern in morph_index.get(key, ())}
                    for pattern, value, code in sorted(patterns, key=lambda row: (-len(row[0]), row[1], row[2])):
                        end = start + len(pattern)
                        if end <= len(tokens) and all(expected & actual
                            for expected, actual in zip(pattern, morph_tokens[start:end])):
                            hits.append((end, value, code, "morphology"))
                for end, value, code, method in hits:
                    key = (start, end, entity.name)
                    record = candidates.setdefault(key, {"start_token":start, "end_token":end,
                        "entity":entity.name, "values":set(), "codes":set(), "methods":set()})
                    if method == "morphology" and "exact" in record["methods"]:
                        continue
                    record["values"].add(value)
                    record["codes"].add(code)
                    record["methods"].add(method)
                    if fixed is not None and value != fixed:
                        blocked.append((key, value))
        # Ограничение модальности задаёт Frame, а не эвристика по названию категории.
        for key, value in blocked:
            record = candidates.get(key)
            if record:
                record["values"].discard(value)
        candidates = {key:value for key,value in candidates.items() if value["values"]}
        intervals = {}
        for record in candidates.values():
            intervals.setdefault((record["start_token"], record["end_token"]), []).append(record)
        selected, ambiguous, overlaps, reserved = [], [], [], []
        for (start, end), records in sorted(intervals.items(), key=lambda item: (-(item[0][1]-item[0][0]), item[0][0])):
            if any("exact" in row["methods"] for row in records):
                records = [row for row in records if "exact" in row["methods"]]
            previous = [row for row in selected if start < row["end_token"] and end > row["start_token"]]
            if previous:
                if not any(row["start_token"] <= start and end <= row["end_token"] for row in previous):
                    overlaps.append({"text":" ".join(tokens[start:end]), "entities":sorted({row["entity"] for row in [*previous,*records]})})
                continue
            if any(start < b and end > a for a,b in reserved):
                continue
            if len({row["entity"] for row in records}) > 1:
                ambiguous.append({"text":" ".join(tokens[start:end]), "entities":sorted({row["entity"] for row in records})})
                reserved.append((start,end))
                continue
            selected.append(records[0])
        labels = ["O"] * len(tokens)
        matches = []
        for row in sorted(selected, key=lambda row: row["start_token"]):
            start,end = row["start_token"],row["end_token"]
            labels[start] = "B-" + row["entity"]
            for index in range(start+1,end):
                labels[index] = "I-" + row["entity"]
            a,b = token_matches[start].start(),token_matches[end-1].end()
            matches.append({"entity":row["entity"],"text":text[a:b],"start":a,"end":b,
                            "values":sorted(row["values"]),"codes":sorted(row["codes"]),
                            "method":"exact" if "exact" in row["methods"] else "morphology"})
        excluded = []
        context_conflicts = [conflict for conflict in context_conflicts if not any(
            match["entity"] == conflict["entity"] and match["start"] <= conflict["start"]
            and conflict["end"] <= match["end"] for match in matches)]
        context_conflicts = list({(row["entity"], row["start"], row["end"], row["value"]): row
                                  for row in context_conflicts}.values())
        for (start,end,entity),value in blocked:
            if not any(row["entity"] == entity and row["start_token"] <= start and end <= row["end_token"] for row in selected):
                excluded.append({"entity":entity,"text":" ".join(tokens[start:end]),"value":value})
        stopwords = {
            "что","кто","какой","какая","какое","какие","каких","и","или","а","но","ли",
            "есть","можно","можешь","можете","мне","ты","вы","пожалуйста","про","о","об","обо",
            "в","во","на","у","к","ко","с","со","по","из","около","возле","рядом","от","до","для",
            "встречается","встречаются","обитает","обитают","растет","растут","живет","живут",
            "хочу","увидеть","встретить","найти","известно","все","всё","такое","это","эти","этот","эта",
            "дай","дайте","покажи","покажите","найди","найдите","расскажи","расскажите",
        }
        unmatched = [{"text":token,"start":match.start(),"end":match.end()}
                     for token,match,label in zip(tokens,token_matches,labels)
                     if label == "O" and any(ch.isalpha() for ch in token) and normalize(token) not in stopwords
                     and not (self.morphology and self.morphology.request_word(token))]
        semantic_suggestions = []
        if self.context_tagger is not None:
            semantic_suggestions = self.context_tagger.suggest(
                text, doc, frame, token_matches, labels, reserved)
        return BioRecord(tokens=tokens, labels=labels), {
            "matches":matches,"ambiguities":ambiguous,"overlaps":overlaps,
            "outside_frame_rules":excluded,"unmatched_words":unmatched,
            "context_conflicts":context_conflicts,
            "semantic_suggestions":semantic_suggestions,
            "needs_review":bool(ambiguous or overlaps or excluded or unmatched or semantic_suggestions or context_conflicts),
        }

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
