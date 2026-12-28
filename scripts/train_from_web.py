"""Общий CLI для обучения из веб-интерфейса, также запускается из консоли."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--dataset")
    inputs.add_argument("--information-model", help="Путь к frame/category/entity; BIO создаётся в памяти")
    parser.add_argument("--schema", type=Path, help="Снимок схемы запуска, по умолчанию активная схема")
    parser.add_argument("--legacy-storage", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), help="Устройство обучения")
    args = parser.parse_args()
    if not 1 <= args.epochs <= 30:
        parser.error("Число эпох должно быть от 1 до 30")
    from infrastructure.training_device import require_explicit_web_device
    try:
        require_explicit_web_device(args.device, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Ошибка запуска: {exc}\n")

    # Импорты после --help: проверка CLI не загружает ML-зависимости.
    import torch
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    from infrastructure.data.json_repositories import JsonClassificationRepository, JsonNerRepository
    from infrastructure.ml.transformers_trainers import HuggingFaceClassifierTrainer, HuggingFaceNerTrainer
    from infrastructure.data.information_model_repository import (
        InformationModelNerRepository, InformationModelClassificationRepository,
    )
    print(f"Модель: {args.task}. Эпох: {args.epochs}. Исходные веса: {args.base_model}", flush=True)
    from application.training_data import split_classification, split_ner
    from infrastructure.active_domain import active_profile
    from infrastructure.schema_source import read_schema_details
    from infrastructure.training_inputs import ner_head_labels, saved_classifier_labels

    try:
        categories = None
        if args.schema or not (args.legacy_storage or args.information_model):
            schema = args.schema or active_profile(ROOT).schema
            frames, _, settings = read_schema_details(schema)
            categories = {frame.category.name for frame in frames}
            if args.task != "classifier" and args.task not in settings["ner_entities"]:
                raise ValueError(f"Сущность {args.task!r} не объявлена для NER в выбранной схеме")
        if args.task == "classifier":
            if args.information_model:
                texts, labels = InformationModelClassificationRepository(args.information_model).load_data()
                rows = [{"text": text, "class": label} for text, label in zip(texts, labels, strict=True)]
            else:
                rows = JsonClassificationRepository(args.dataset).load_rows()
            if categories is not None:
                saved = saved_classifier_labels(args.base_model)
                split_classification(rows, categories=categories, model_labels=saved.values() if saved else None)
            HuggingFaceClassifierTrainer(args.base_model, epochs=args.epochs, device=args.device).train_rows(rows, args.output)
        else:
            labels = ner_head_labels(args.task, args.base_model)
            repository = (InformationModelNerRepository(args.information_model, entity=args.task, use_codes=False)
                          if args.information_model else
                          JsonNerRepository(args.dataset, entity=args.task, strict_entity=True))
            records = repository.load_data()
            split_ner(records, labels, categories=categories, entities={args.task})
            HuggingFaceNerTrainer(labels, args.base_model, epochs=args.epochs, device=args.device).train(records, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Ошибка обучения: {exc}\n")
    print(f"Модель сохранена: {args.output}", flush=True)


if __name__ == "__main__":
    main()
