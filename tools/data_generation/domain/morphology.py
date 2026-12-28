"""Морфология для словарного BIO: лемма вместе с частью речи, без изменения текста."""
class Morphology:
    NOMINAL = {"NOUN", "ADJF", "ADJS", "PRTF", "PRTS", "NUMR", "ADVB"}
    FUNCTIONAL = {"PREP", "CONJ", "PRCL", "NPRO", "ADVB", "PRED", "INTJ", "VERB", "INFN"}
    REQUEST_LEMMAS = {
        "информация", "сведение", "описание", "особенность", "интересный", "нужный",
        "подробный", "подробно", "подробнее", "местный", "место", "вид",
    }

    def __init__(self, analyzer):
        self.analyzer = analyzer
        self._parse_cache = {}
        self._key_cache = {}

    @staticmethod
    def normalize(text):
        return text.casefold().replace("ё", "е")

    def parses(self, text):
        word = self.normalize(text)
        if word not in self._parse_cache:
            self._parse_cache[word] = tuple(self.analyzer.parse(word))
        return self._parse_cache[word]

    def plausible(self, text):
        parses = self.parses(text)
        best = max((parse.score for parse in parses), default=0.0)
        # Не принимаем крайне маловероятный разбор только ради совпадения:
        # «они стали» не превращается в упоминание «стали» как металла.
        return tuple(parse for parse in parses if parse.score >= best * 0.1)

    def keys(self, text, include_predicates=False):
        word = self.normalize(text)
        cache_key = word, include_predicates
        if cache_key not in self._key_cache:
            if not any(char.isalpha() for char in word):
                keys = {(word, "LITERAL")}
            else:
                keys = set()
                parses = self.parses(word) if include_predicates else self.plausible(word)
                for parse in parses:
                    pos = parse.tag.POS
                    predicate = include_predicates and parse.is_known and pos in {"VERB", "INFN", "GRND"}
                    if pos not in self.NOMINAL and not predicate:
                        continue
                    family = {"ADJS":"ADJF", "PRTS":"PRTF", "INFN":"VERB", "GRND":"VERB"}.get(pos, str(pos))
                    keys.add((self.normalize(parse.normal_form), family))
            self._key_cache[cache_key] = frozenset(keys)
        return self._key_cache[cache_key]

    def pattern(self, parts, canonical_parts, entity_name, include_predicates=False):
        # Словарное «пила» сохраняет предметный разбор; глагольный словарь
        # («купить») получает семейство VERB. Контекст запроса выбирается отдельно.
        result = [self.keys(part) or self.keys(part, include_predicates=include_predicates) for part in parts]
        if entity_name == "LOCATION" and len(parts) == len(canonical_parts):
            for index, canonical in enumerate(canonical_parts):
                canonical_keys = self.keys(canonical)
                if any(pos == "NOUN" for _, pos in canonical_keys) and not any(
                    pos == "ADJF" for _, pos in canonical_keys
                ):
                    # Буквальное «Байкальском» допустимо как синоним города.
                    # Его прилагательное «байкальский» не расширяется до
                    # «байкальская нерпа»: здесь разрешаем только NOUN.
                    result[index] = frozenset(key for key in result[index] if key[1] == "NOUN")
        return tuple(result) if all(result) else None

    def valid_name_parts(self, parts):
        # Каталог может содержать фрагмент предложения вроде
        # «о байкальской нерпе». Предлог не является частью названия.
        return not (len(parts) > 1 and any(parse.is_known and parse.tag.POS == "PREP"
                    for parse in self.plausible(parts[0])))

    def request_word(self, text):
        word = self.normalize(text)
        parses = self.plausible(word)
        if not parses:
            return False
        if any(parse.is_known and self.normalize(parse.normal_form) in self.REQUEST_LEMMAS
               for parse in parses):
            return True
        # Неизвестные ботанические слова не прячем как глаголы из-за
        # приблизительного морфологического предсказания библиотеки.
        return all(parse.is_known and parse.tag.POS in self.FUNCTIONAL for parse in parses)
