"""Обучение классификатора через существующие репозиторий, use case и тренер."""
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="JSON с текстами и категориями")
    parser.add_argument("--output", required=True, help="Отдельная папка новых весов")
    parser.add_argument("--base-model", default="cointegrated/rubert-tiny2")
    parser.add_argument("--epochs", type=int, default=10, choices=range(1, 31))
    args = parser.parse_args()
    from infrastructure.data.json_repositories import JsonClassificationRepository
    from infrastructure.ml.transformers_trainers import HuggingFaceClassifierTrainer
    rows = JsonClassificationRepository(args.dataset).load_rows()
    HuggingFaceClassifierTrainer(args.base_model, epochs=args.epochs).train_rows(rows, args.output)


if __name__ == "__main__":
    main()
