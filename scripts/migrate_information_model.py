"""Перенести BIO-фразы в frame/category/entity, сохранив спорные записи для проверки."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from infrastructure.active_domain import active_profile
    from infrastructure.schema_repository import InMemorySchemaRepository
    from infrastructure.system_factory import schema_slots
    from application.information_model_training import ImportBioPhrasesUseCase, discover_bio_files
    from infrastructure.data.information_model_repository import JsonInformationModelRepository, DEFAULT_MODEL_PATH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", type=Path, help="Повторяемый путь к BIO-файлу; иначе все обучающие каталоги проекта")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--report", type=Path, default=ROOT / "runs" / "information_model_migration.json")
    parser.add_argument("--category-map", type=Path, help="JSON с проверенными псевдонимами категорий")
    args = parser.parse_args()
    aliases = json.loads(args.category_map.read_text(encoding="utf-8")) if args.category_map else {}
    profile = active_profile(ROOT)
    frames, _, _ = profile.load()
    slots = schema_slots(InMemorySchemaRepository(frames))
    model, report = ImportBioPhrasesUseCase(frames, slots, aliases).execute(
        args.dataset or discover_bio_files(ROOT), ROOT,
        classification_paths=[ROOT / "data" / "ecoassistant_train.json"] if profile.id == "project" else [],
        reviewed_paths=[ROOT / "data" / "web_annotations.json"],
    )
    JsonInformationModelRepository(args.model).save(model)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"model": str(args.model), **report["statistics"],
                      "pending_reasons": report["pending_reasons"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
