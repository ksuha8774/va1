"""The panel has exactly one local information model."""
import ast
import hashlib
import json
from pathlib import Path
import re

from infrastructure.domain_profiles import DomainProfile, DomainRegistry
from framework_domain import entity_types


def rewrite_entity_types_import(source, *, legacy=False):
    """Translate the wildcard import used by shipped kits without changing other bytes."""
    old, new = (b"framework_domain", b"domain") if legacy else (b"domain", b"framework_domain")
    pattern = re.compile(rb"(?m)^from " + old + rb"(?=\.entity_types import \*[ \t]*(?:#[^\r\n]*)?\r?$)")
    if not pattern.search(source):
        return source
    lines = source.splitlines(keepends=True)
    origin = old.decode() + ".entity_types"
    for node in ast.parse(source).body:
        if isinstance(node, ast.ImportFrom) and not node.level and node.module == origin:
            lines[node.lineno - 1] = pattern.sub(b"from " + new, lines[node.lineno - 1])
    return b"".join(lines)


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def active_profile(root, requested=None):
    root = Path(root).resolve()
    folder = root / "domain"
    schema, entities = folder / "schema.py", folder / "entities.py"
    if any(not path.is_file() or path.resolve().parent != folder for path in (schema, entities)):
        raise ValueError("Активная модель должна содержать domain/schema.py и domain/entities.py")
    identifier = DomainRegistry._domain_id(schema, default=None)
    if identifier is None:
        digest = hashlib.sha256(schema.read_bytes() + b"\0" + entities.read_bytes()).hexdigest()
        identifier = "local-" + digest[:24]
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,49}", identifier):
        raise ValueError("Недопустимый DOMAIN_ID активной модели")
    if requested is not None and requested != identifier:
        raise ValueError("Запрос относится к другой информационной модели")
    return ActiveDomainProfile(root, identifier, schema)


class ActiveDomainProfile(DomainProfile):
    def verified_origin(self):
        """Recognize only the deployed bytes of a prepared, verified kit."""
        folder = self.schema.parent
        try:
            stamp = json.loads((folder / "activation.json").read_text(encoding="utf-8"))
            files = stamp["files"]
            if (stamp["domain_id"] != self.id or not {"schema.py", "entities.py"} <= files.keys()
                    or stamp["shared_types_sha256"] != _digest(Path(entity_types.__file__))):
                return {}
            for name, digest in files.items():
                path = (folder / name).resolve(strict=True)
                if not path.is_relative_to(folder) or _digest(path) != digest:
                    return {}
            origin = stamp["origin"]
            if not all(re.fullmatch(r"[a-f0-9]{64}", origin.get(key, ""))
                       for key in ("source_sha256", "dictionary_sha256")):
                return {}
            return origin
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return {}

    def matches_source(self, source, dictionary=None):
        if super().matches_source(source, dictionary):
            return True
        if dictionary is not None and source == self.source_hash():
            active = self.schema.with_name("entities.py").read_bytes()
            legacy = rewrite_entity_types_import(active, legacy=True)
            if active != legacy and hashlib.sha256(legacy).hexdigest() == dictionary:
                return True
        origin = self.verified_origin()
        return bool(origin and source == origin["source_sha256"]
                    and (dictionary is None or dictionary == origin["dictionary_sha256"]))
