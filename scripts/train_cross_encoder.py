# scripts/train_cross_encoder.py
"""
Обучение CrossEncoder для пар query/candidate: описания фреймов или кандидаты EntityValue.

Входные данные:
    cross_encoder_dataset.json — датасет пар (query, candidate, label),
    Для классификации фреймов создаётся через generate_frame_classification.py.
    Также поддерживаются пары EntityValue из GenerateCrossEncoderDataUseCase.

Архитектура входа CrossEncoder:
    [CLS] query [SEP] candidate [SEP]

Задача:
    Бинарная классификация: label=1 (кандидат подходит) / label=0 (не подходит).

Выходная модель:
    models/cross_encoder/ — дообученная DeepPavlov/rubert-base-cased,
    готовая к использованию в CrossEncoderClassifier или CrossEncoderRanker.
"""
import os
import sys
import json
from pathlib import Path

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

from tools.data_generation.infrastructure.json_cross_encoder_repository import (
    JsonCrossEncoderRepository,
)
from infrastructure.storage_schema import CROSS_ENCODER_MODEL_NAME


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Обучение CrossEncoder по размеченным парам query/candidate")
    parser.add_argument(
        "--dataset",
        type=str,
        default=os.path.join(PROJECT_ROOT, "tools", "data_generation", "cross_encoder_dataset.json"),
        help="Путь к JSON-датасету пар (query, candidate, label). "
             "По умолчанию: tools/data_generation/cross_encoder_dataset.json"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(PROJECT_ROOT, "models", "cross_encoder"),
        help="Папка для сохранения обученной модели. "
             "По умолчанию: models/cross_encoder в корне проекта."
    )
    parser.add_argument("--epochs", type=int, default=3, choices=range(1, 31))
    parser.add_argument("--base-model", default=CROSS_ENCODER_MODEL_NAME,
                        help="Базовая сеть или папка совместимых весов парной модели")
    parser.add_argument("--validation-split", type=Path, help="Сохранённый split.json с проверочными группами")
    parser.add_argument("--threads", type=int, choices=range(1, 17), default=2)
    parser.add_argument("--device", choices=("cuda", "cpu"), help="Устройство обучения")
    args = parser.parse_args()

    from infrastructure.training_device import require_explicit_web_device
    try:
        require_explicit_web_device(args.device, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Ошибка запуска: {exc}\n")

    import torch
    torch.set_num_threads(args.threads)
    from infrastructure.ml.cross_encoder_trainer import train_cross_encoder
    records = JsonCrossEncoderRepository(path=args.dataset).load()
    validation_groups = None
    if args.validation_split:
        split = json.loads(args.validation_split.read_text(encoding="utf-8-sig"))
        validation_groups = split["validation_queries"]
    try:
        train_cross_encoder(records,args.base_model,args.output,args.epochs,validation_groups,device=args.device)
    except ValueError as exc:
        parser.exit(2, f"Ошибка обучения: {exc}\n")


if __name__ == "__main__":
    main()
