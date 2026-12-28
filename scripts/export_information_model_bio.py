"""Создать датасеты для NER из информационной модели, а не из старых BIO-файлов."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from application.information_model_training import ExportInformationModelBioUseCase
    from infrastructure.data.information_model_repository import JsonInformationModelRepository, DEFAULT_MODEL_PATH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "information_model_bio")
    parser.add_argument("--plain-labels", action="store_true", help="B-DOCUMENT вместо B-DOCUMENT_SF")
    parser.add_argument("--positive-only", action="store_true", help="Исключить проверенные отрицательные примеры")
    args = parser.parse_args()
    model = JsonInformationModelRepository(args.model).load()
    counts = ExportInformationModelBioUseCase().execute(model, args.output, not args.plain_labels, not args.positive_only)
    print(json.dumps({"output": str(args.output), "counts": counts}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
