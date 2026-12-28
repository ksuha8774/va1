"""Read model metadata without importing the ML runtime or loading weights."""
import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from infrastructure.domain_profiles import PAIR_TRAINING_TASKS, SLOT_RANKING_TASK


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def has_model_weights(path):
    """Distinguish a loadable model directory from preserved run metadata."""
    path = Path(path)
    return any(file.is_file() for pattern in ("*.safetensors", "pytorch_model*.bin")
               for file in path.glob(pattern))


def classifier_labels(model_dir, config, label_map_path=None):
    model_dir = Path(model_dir)
    paths = ([Path(label_map_path)] if label_map_path else [])
    paths.extend((model_dir / "label_map.json", model_dir / "labels.json"))
    saved = next((read_json(path) for path in paths if path.is_file()), config.get("id2label"))
    if isinstance(saved, dict):
        saved = saved.get("id2label", saved)
    if isinstance(saved, list):
        labels = dict(enumerate(saved))
    elif isinstance(saved, dict):
        labels = {int(index): label for index, label in saved.items()}
    else:
        raise ValueError("отсутствует карта категорий")
    config_labels = config.get("id2label")
    size = config.get("num_labels") or (len(config_labels) if config_labels else len(labels))
    if (set(labels) != set(range(size)) or any(not isinstance(label, str) or not label for label in labels.values())
            or len(set(labels.values())) != len(labels)):
        raise ValueError("карта категорий не соответствует выходам модели")
    return labels


def compatible_model(task, path, categories, *, domain_id=None):
    config = read_json(path / "config.json")
    if not isinstance(config, dict):
        raise ValueError("некорректный config.json")
    if task == "classifier":
        missing = categories.keys() - set(classifier_labels(path, config).values())
        if missing:
            raise ValueError("в весах нет категорий: " + ", ".join(sorted(missing)))
    elif task in PAIR_TRAINING_TASKS:
        if config.get("num_labels", len(config.get("id2label") or {})) != 1:
            raise ValueError("Cross-Encoder должен иметь один выход релевантности")
        for file, key in ((path.parent / "run.json", "task"),
                          (path.parent / "source/manifest.json", "kind")):
            if file.is_file():
                metadata = read_json(file)
                if not isinstance(metadata, dict):
                    raise ValueError(f"Некорректные метаданные {file.name}")
                owner = metadata.get("domain_id")
                if owner is not None and domain_id is not None and owner != domain_id:
                    raise ValueError(f"Веса принадлежат области «{owner}», ожидалась «{domain_id}»")
                purpose = metadata.get(key)
                if purpose is not None and purpose != task:
                    raise ValueError(f"Веса относятся к задаче «{purpose}», ожидалась «{task}»")
        if task != SLOT_RANKING_TASK:
            descriptions = [category.strip() for category in categories.values()]
            if not all(descriptions) or len(set(descriptions)) != len(descriptions):
                raise ValueError("для Cross-Encoder нужны непустые уникальные описания фреймов")
    else:
        labels = config.get("id2label") or {}
        if not isinstance(labels, dict) or set(labels) != {str(i) for i in range(len(labels))}:
            raise ValueError("некорректная карта BIO-меток")
        tags = set(labels.values())
        names = {tag[2:] for tag in tags if isinstance(tag, str) and tag.startswith("B-")}
        expected = {"O", *(f"{prefix}-{name}" for name in names for prefix in ("B", "I"))}
        if (not names or tags != expected or len(tags) != len(labels)
                or not all(name == task or name.startswith(task + "_") for name in names)):
            raise ValueError(f"карта модели должна содержать O, B-{task}, I-{task}")
    if not has_model_weights(path):
        raise ValueError("в каталоге нет файлов весов")


@lru_cache(maxsize=32)
def _checked_weights(path, size, mtime):
    from safetensors import safe_open
    with safe_open(str(path), framework="numpy") as weights:
        if not weights.keys():
            raise ValueError("Файл весов GLiNER пуст")
    digest = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(4 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gliner_weights_digest(path):
    weights = path / "model.safetensors"
    stat = weights.stat()
    try:
        return _checked_weights(weights, stat.st_size, stat.st_mtime_ns)
    except Exception as exc:
        raise ValueError(f"Некорректные веса GLiNER: {exc}") from exc


def gliner_checkpoint(task, path, run):
    from infrastructure.gliner_runtime import GLINER_TASKS, MODEL_ID, MODEL_REVISION
    from scripts.generate_gliner_data import GLINER_ARTIFACT_VERSIONS
    from scripts.train_gliner import ORIGINAL_WEIGHTS_SHA256

    if (run.get("mode") != GLINER_TASKS[task] or run.get("model_id") != MODEL_ID
            or run.get("revision") != MODEL_REVISION or run.get("gliner") not in GLINER_ARTIFACT_VERSIONS
            or run.get("base_weights_sha256") != ORIGINAL_WEIGHTS_SHA256):
        raise ValueError("GLiNER-чекпойнт относится к другой задаче, модели или ревизии")
    config = read_json(path / "gliner_config.json")
    if (not isinstance(config, dict) or config.get("model_name") != "microsoft/deberta-v3-large"
            or config.get("span_mode") != "token_level" or config.get("words_splitter_type") != "whitespace"
            or not isinstance(config.get("encoder_config"), dict)):
        raise ValueError("gliner_config.json не соответствует исходной архитектуре GLiNER v0.5")
    config_hash = sha256((path / "gliner_config.json").read_bytes()).hexdigest()
    if run.get("config_sha256", config_hash) != config_hash:
        raise ValueError("Контрольная сумма конфигурации GLiNER не совпадает")
    for filename in ("tokenizer.json", "tokenizer_config.json"):
        if not (path / filename).is_file() or not (path / filename).stat().st_size:
            raise ValueError(f"В GLiNER-чекпойнте отсутствует {filename}")
    key, default, names = (
        ("intent_label_mode", "description", {"name", "description"}) if GLINER_TASKS[task] == "intents"
        else ("slot_label_mode", "instructions", {"entity_name", "instructions"})
    )
    mode = config.get(key, default)
    if mode not in names or run.get(key, default) != mode:
        raise ValueError("Режим меток GLiNER не совпадает с метаданными запуска")
    digest = gliner_weights_digest(path)
    if run.get("weights_sha256", digest) != digest:
        raise ValueError("Контрольная сумма весов GLiNER не совпадает")
    return mode, digest


def model_revision(path):
    metadata = {"config.json", "gliner_config.json", "label_map.json", "labels.json", "config_sentence_transformers.json",
                "tokenizer.json", "tokenizer_config.json", "vocab.txt", "special_tokens_map.json"}
    stamps = []
    for file in sorted(path.iterdir()):
        if file.is_file() and (file.name in metadata or file.suffix in {".safetensors", ".bin", ".model"}):
            stat = file.stat()
            digest = (sha256(file.read_bytes()).digest()
                      if file.name in {"config.json", "gliner_config.json", "labels.json", "label_map.json",
                                       "config_sentence_transformers.json"} else None)
            stamps.append((file.name, stat.st_mtime_ns, stat.st_size, digest))
    run = path.parent / "run.json"
    manifest = path.parent / "source/manifest.json"
    return str(path), tuple(stamps), tuple(file.read_bytes() if file.is_file() else b"" for file in (run, manifest))
