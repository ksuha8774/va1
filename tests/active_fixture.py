"""Install a local fixture as the active model instead of selecting it via HTTP."""
from pathlib import Path

from scripts.activate_domain import CORE_FILES, activate


def install(root, source, identifier):
    root, source = Path(root), Path(source)
    target = root / "domain"
    target.mkdir(exist_ok=True)
    if not (source / "entities.py").exists():
        (source / "entities.py").write_text("from framework_domain.entity_types import *\n", encoding="utf-8")
    if (source / "activation.json").is_file():
        activate(source, target)
    else:
        extras = [file.relative_to(source).as_posix() for file in source.rglob("*")
                  if file.is_file() and "__pycache__" not in file.parts and file.name not in CORE_FILES
                  and file.suffix in {".json", ".jsonl", ".py", ".csv"}]
        activate(source, target, extras)
        with (target / "schema.py").open("a", encoding="utf-8") as file:
            file.write(f"\nDOMAIN_ID = {identifier!r}\n")
    return target
