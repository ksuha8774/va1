"""Use the trainer's validation rules before persisting a web training run."""
from pathlib import Path

from application.training_data import split_classification, split_ner
from infrastructure.data.json_repositories import JsonNerRepository
from infrastructure.domain_profiles import PAIR_TRAINING_TASKS
from infrastructure.ml.cross_encoder_trainer import split_pairs
from infrastructure.model_metadata import classifier_labels, read_json


def saved_classifier_labels(base_model):
    source = Path(base_model)
    if not any((source / name).is_file() for name in ("label_map.json", "labels.json")):
        return None
    config = source / "config.json"
    return classifier_labels(source, read_json(config) if config.is_file() else {})


def ner_head_labels(entity, base_model):
    labels = ["O", f"B-{entity}", f"I-{entity}"]
    config = Path(base_model) / "config.json"
    if not config.is_file():
        return labels
    metadata = read_json(config)
    saved = metadata.get("id2label") if isinstance(metadata, dict) else None
    if (not isinstance(saved, dict) or set(saved) != {"0", "1", "2"}
            or any(not isinstance(value, str) for value in saved.values()) or set(saved.values()) != set(labels)):
        raise ValueError(f"Метки исходных весов должны соответствовать O, B-{entity}, I-{entity}")
    return [saved[str(index)] for index in range(len(labels))]


def validate_training_rows(rows, task, base_model, *, categories=None, validation_groups=None, negative_category=None):
    if task == "classifier":
        saved = saved_classifier_labels(base_model)
        split_classification(rows, categories=categories, model_labels=saved.values() if saved else None)
    elif task in PAIR_TRAINING_TASKS:
        split_pairs(rows, validation_groups, categories=categories, negative_category=negative_category)
    else:
        # Explicit per-entity files must not silently project other types to O.
        records = JsonNerRepository("", entity=task, strict_entity=True).parse_rows(rows)
        split_ner(records, ner_head_labels(task, base_model), categories=categories, entities={task})
