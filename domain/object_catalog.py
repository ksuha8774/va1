"""Catalogue of species, attractions and services of the ecological domain."""
import csv
from functools import lru_cache
from pathlib import Path

from infrastructure.name_normalization import WORD_PATTERN, normalize_name


DOMAIN_ROOT = Path(__file__).resolve().parent
CATALOG_PATH = DOMAIN_ROOT / "object_names.csv"
BIOLOGICAL_TYPES = frozenset({"флора", "фауна"})


class SpeciesCatalog:
    def __init__(self, path, entity):
        self.path = path
        self.entity = entity
        self._phrase_indexes = {}

    @property
    def names(self):
        if not hasattr(self, "_names"):
            with self.path.open(encoding="utf-8-sig", newline="") as file:
                self._names = {normalize_name(name): row["object_type"].strip()
                               for row in csv.DictReader(file)
                               for name in (row["object_name"].strip(), row["alternate_name"].strip())
                               if name}
        return self._names

    @property
    def aliases(self):
        if not hasattr(self, "_aliases"):
            aliases = {}
            for value in self.entity.values:
                kind = self.names.get(normalize_name(value.value))
                if kind:
                    for alias in (value.value, *value.synonyms):
                        aliases.setdefault(normalize_name(alias), set()).add(kind)
            self._aliases = {alias: next(iter(types)) for alias, types in aliases.items() if len(types) == 1}
        return self._aliases

    def get_object_type(self, name):
        if not name:
            return None
        normalized = normalize_name(name)
        return self.names.get(normalized) or self.aliases.get(normalized)

    def _phrase_index(self, biological_only):
        if biological_only not in self._phrase_indexes:
            names = {name for name, kind in self.names.items()
                     if not biological_only or kind in BIOLOGICAL_TYPES}
            for item in self.entity.values:
                kind = self.get_object_type(item.value)
                if kind and (not biological_only or kind in BIOLOGICAL_TYPES):
                    names.update(normalize_name(alias) for alias in (item.value, *item.synonyms))
            index = {}
            for name in names:
                words = tuple(name.split())
                if words:
                    index.setdefault(words[0], set()).add(words)
            self._phrase_indexes[biological_only] = {
                first: sorted(phrases, key=len, reverse=True) for first, phrases in index.items()}
        return self._phrase_indexes[biological_only]

    def find_object_spans(self, text, *, biological_only=False):
        tokens = list(WORD_PATTERN.finditer(text))
        words = [normalize_name(token.group()) for token in tokens]
        index = self._phrase_index(biological_only)
        result, position = [], 0
        while position < len(tokens):
            for phrase in index.get(words[position], ()):
                end = position + len(phrase)
                if tuple(words[position:end]) != phrase:
                    continue
                if any(text[tokens[i].end():tokens[i + 1].start()].strip()
                       for i in range(position, end - 1)):
                    continue
                result.append((tokens[position].start(), tokens[end - 1].end()))
                position = end
                break
            else:
                position += 1
        return result

    def find_longest_object_prefix(self, text):
        text = text.strip()
        for word in reversed(list(WORD_PATTERN.finditer(text))):
            candidate = text[:word.end()]
            if self.get_object_type(candidate):
                return candidate
        return None


def legacy_ecology():
    """Explicit compatibility entry point for older ecological experiments."""
    schema = DOMAIN_ROOT / "schema.py"
    files = (schema, schema.with_name("entities.py"), CATALOG_PATH)
    return _legacy_ecology(tuple((p.stat().st_mtime_ns, p.stat().st_size) for p in files))


@lru_cache(maxsize=1)
def _legacy_ecology(version):
    from infrastructure.schema_loader import read_schema_details
    frames, _, _ = read_schema_details(DOMAIN_ROOT / "schema.py")
    entities = {slot.entity.name: slot.entity for frame in frames for slot in frame.slots}
    return SpeciesCatalog(CATALOG_PATH, entities["OBJECT_NAME"]), entities["LOCATION"]


def get_object_type(object_name):
    return legacy_ecology()[0].get_object_type(object_name)


def find_object_spans(text):
    return legacy_ecology()[0].find_object_spans(text)


def find_longest_object_prefix(text):
    return legacy_ecology()[0].find_longest_object_prefix(text)
