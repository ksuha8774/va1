"""Версия подготовки BIO: код разметчика и установленная морфология."""
import hashlib
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path


ANNOTATION_METHOD = "frame_independent_entity_bio_v3"
PIPELINE_FILES = (
    "scripts/generate_frame_bio.py",
    "infrastructure/schema_source.py",
    "infrastructure/schema_loader.py",
    "framework_domain/entity_types.py",
    "framework_domain/bio_conversion.py",
    "tools/data_generation/domain/frame_bio.py",
    "tools/data_generation/domain/morphology.py",
    "infrastructure/name_normalization.py",
    "infrastructure/spacy_bio.py",
    "infrastructure/bio_provenance.py",
)


def morphology_versions(settings=None):
    from infrastructure.spacy_bio import frame_nlp_settings
    settings = settings if settings is not None else frame_nlp_settings()
    names = ["pymorphy3", "pymorphy3-dicts-ru"]
    if settings["backend"] == "spacy":
        names += ["spacy", settings["model"]]
    versions = {}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def pipeline_fingerprint(root=None):
    from infrastructure.spacy_bio import frame_nlp_settings
    import json
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for name in PIPELINE_FILES:
        digest.update(name.encode("utf-8") + b"\0")
        digest.update((root / name).read_bytes())
        digest.update(b"\0")
    settings = frame_nlp_settings()
    for name, release in sorted(morphology_versions(settings).items()):
        digest.update(f"{name}={release}\n".encode("utf-8"))
    digest.update(json.dumps(settings, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def classification_fingerprint(root=None):
    """Классификация зависит от схемы и генератора, а не от словарной BIO-разметки."""
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for name in ("scripts/generate_frame_classification.py", "application/prepare_classification.py",
                 "infrastructure/schema_source.py", "infrastructure/schema_loader.py",
                 "framework_domain/entity_types.py",
                 "tools/data_generation/infrastructure/json_cross_encoder_repository.py"):
        digest.update(name.encode("utf-8") + b"\0" + (root/name).read_bytes() + b"\0")
    fingerprint = digest.hexdigest()
    # The shipped v1 included this BIO module's bytes. Preserve its hash for
    # exactly the unchanged classification inputs of that release.
    if fingerprint == "1b4cc25c93dadc14c3278dd28ad5d860eb0a47e22e62cafeca1998506b387335":
        return "5937c266f9b9276e12d7d4069c3845a30bb4bae5d84e74005f9450b594e9d9dc"
    return fingerprint
