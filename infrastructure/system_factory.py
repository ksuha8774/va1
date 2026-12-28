"""Assemble the existing query scenario from a schema and explicit dependencies."""
from importlib import import_module
from pathlib import Path

from application.use_cases import AnalyzeTicketSchemaDrivenUseCase
from infrastructure.schema_repository import InMemorySchemaRepository


def create_schema(cfg):
    # Compatibility for callers of the original single-schema CLI.
    return InMemorySchemaRepository(category_names=cfg.ACTIVE_CATEGORIES or None)


def schema_slots(schema):
    return list({slot.entity.name: slot for frame in schema.get_schema().values()
                 for slot in frame.slots}.values())


def configured_symbol(reference):
    module, name = reference.split(":")
    return getattr(import_module(module), name)


def domain_slot_rules(frames, settings, files):
    from infrastructure.extractors import ExtractionPolicy
    policies, processor = {}, None
    if settings.get("slot_rules_factory"):
        build = configured_symbol(settings["slot_rules_factory"])
        policies, processor = build(frames, files)
    for name, options in settings.get("extraction_policies", {}).items():
        try:
            policies[name] = ExtractionPolicy(**options)
        except TypeError as exc:
            raise ValueError(f"Некорректная политика извлечения {name}: {exc}") from exc
    return policies, processor


def resolve_classifier_dir(cfg):
    path = getattr(cfg, "CLASSIFIER_DIR", None)
    if path is None or not (Path(path) / "config.json").is_file():
        raise FileNotFoundError("Веса BERT-классификатора не найдены")
    return Path(path)


def create_slot_extractor(cfg, backend=None):
    from infrastructure.ml.transformers_adapters import PerEntityBertExtractor
    from infrastructure.extractors import SmartEntityExtractor

    if backend is None:
        backend = PerEntityBertExtractor(getattr(cfg, "MODELS_DIR", None),
                                         model_dirs=getattr(cfg, "NER_MODEL_DIRS", None))
    return SmartEntityExtractor(backend, policies=getattr(cfg, "EXTRACTION_POLICIES", None))


def cross_encoder_descriptions(model_dir, schema):
    """Use training-time candidates for the selected published checkpoint."""
    current = {name: frame.category.description for name, frame in schema.get_schema().items()}
    snapshot = Path(model_dir).parent / "source" / "schema.py"
    if not snapshot.is_file():
        return current
    from infrastructure.schema_source import read_schema

    frames, _ = read_schema(snapshot)
    saved = {frame.category.name: frame.category.description.strip() for frame in frames}
    return {name: saved.get(name, description) for name, description in current.items()}


def create_schema_analysis(cfg, schema, classifier_kind="bert", extractor=None):
    from infrastructure.ml.transformers_adapters import HuggingFaceClassifier

    if classifier_kind == "bert":
        classifier = HuggingFaceClassifier(str(resolve_classifier_dir(cfg)),
                                           getattr(cfg, "LABEL_MAP_PATH", None),
                                           allowed_labels=list(schema.get_schema()))
    elif classifier_kind == "cross_encoder":
        from infrastructure.ml.cross_encoder_classifier import CrossEncoderClassifier
        classifier = CrossEncoderClassifier(str(cfg.FRAME_CLASSIFIER_DIR),
                                            cross_encoder_descriptions(cfg.FRAME_CLASSIFIER_DIR, schema))
    else:
        raise ValueError(f"Неизвестный классификатор: {classifier_kind}")

    processor = getattr(cfg, "SLOT_POSTPROCESSOR", getattr(schema, "postprocessor", None))
    if extractor is None:
        extractor = create_slot_extractor(cfg)
    return AnalyzeTicketSchemaDrivenUseCase(classifier, extractor, schema, processor)
