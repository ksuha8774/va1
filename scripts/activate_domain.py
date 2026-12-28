"""Install a local information-model kit while the web server is stopped."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from framework_domain import entity_types
from infrastructure.active_domain import rewrite_entity_types_import

CORE_FILES = {"__init__.py", "entity_types.py", "bio_conversion.py", "training_model.py",
              "storage_schema.py", "eco_schema.py", "activation.json"}


def managed_path(folder, name):
    part = Path(name)
    if (part.is_absolute() or ".." in part.parts or not part.parts or part.parts[0].casefold() in CORE_FILES
            or part.suffix not in {".py", ".json", ".jsonl", ".csv", ".txt"}):
        raise ValueError(f"Недопустимый путь комплекта: {name}")
    path = (folder / part).resolve()
    if not path.is_relative_to(folder):
        raise ValueError(f"Путь за пределами комплекта: {name}")
    return path


def activate(kit, active, include=()):
    kit, active = Path(kit).resolve(), Path(active).resolve()
    if kit == active:
        raise ValueError("Укажите отдельный каталог комплекта")
    manifest = kit / "activation.json"
    stamp = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
    expected = stamp.get("files", {})
    names = tuple(dict.fromkeys((*expected, "schema.py", "entities.py", *include)))
    content = {name: managed_path(kit, name).read_bytes() for name in names}
    checksums = {name: hashlib.sha256(raw).hexdigest() for name, raw in content.items()}
    if expected and (checksums != expected or stamp.get("shared_types_sha256") != hashlib.sha256(
            Path(entity_types.__file__).read_bytes()).hexdigest()):
        raise ValueError("Комплект или общие классы расходятся с проверенным снимком")
    dictionary = rewrite_entity_types_import(content["entities.py"])
    content["entities.py"] = dictionary
    checksums["entities.py"] = hashlib.sha256(dictionary).hexdigest()
    for name in ("schema.py", "entities.py"):
        compile(content[name], name, "exec")
    deployed = active / "activation.json"
    if deployed.resolve().parent != active:
        raise ValueError("Активный манифест должен находиться внутри domain/")
    previous = json.loads(deployed.read_text(encoding="utf-8")) if deployed.is_file() else {}
    targets = {name: managed_path(active, name) for name in {*previous.get("files", {}), *names}}
    old = {path: path.read_bytes() if path.is_file() else None for path in (*targets.values(), deployed)}
    try:
        for name, path in targets.items():
            if name in content:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content[name])
            else:
                path.unlink(missing_ok=True)
        deployed.write_text(json.dumps({**stamp, "files": checksums}, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    except Exception:
        for path, raw in old.items():
            if raw is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(raw)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("--include", action="append", default=[], help="Optional sibling asset of an unpackaged model")
    args = parser.parse_args()
    activate(args.kit, ROOT / "domain", args.include)
    print(f"Активная модель установлена из {args.kit}")


if __name__ == "__main__":
    main()
