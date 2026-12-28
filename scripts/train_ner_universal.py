# scripts/train_ner_universal.py
import os
import sys

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

from infrastructure.data.json_repositories import JsonNerRepository
from infrastructure.ml.transformers_trainers import HuggingFaceNerTrainer
from application.use_cases_train import TrainNerUseCase
from infrastructure.active_domain import active_profile


def main():
    output_dir = os.path.join(PROJECT_ROOT, "models", "rubert-ner-universal")
    gen_dir    = os.path.join(PROJECT_ROOT, "tools", "data_generation")

    _, _, settings = active_profile(PROJECT_ROOT).load()
    UNIVERSAL_LABELS = ["O"]
    for name in settings["ner_entities"]:
        UNIVERSAL_LABELS += [f"B-{name}", f"I-{name}"]

    print(f"[train_ner_universal] Метки ({len(UNIVERSAL_LABELS)}): {UNIVERSAL_LABELS}")

    from scripts.train_ner_specific import latest_run_dir, prepared_ner_folder
    # Источники данных
    prepared = prepared_ner_folder()
    data_paths = [prepared / "dataset.json"] if prepared else [
        os.path.join(latest_run_dir(gen_dir), "dataset_universal.json"),          # сгенерированный universal
        os.path.join(PROJECT_ROOT, "data", "ner_labeled_tickets.json"),  # ручной (необязателен)
    ]

    all_records = []
    for path in data_paths:
        if not os.path.exists(path):
            print(f"[train_ner_universal] Не найден (пропуск): {path}")
            continue
        repo    = JsonNerRepository(file_path=path)
        records = repo.load_data()
        if any(label not in UNIVERSAL_LABELS for row in records for label in row["labels"]):
            print(f"[train_ner_universal] Метки не соответствуют активной области: {path}")
            continue
        all_records.extend(records)
        print(f"[train_ner_universal] +{len(records)} из {os.path.basename(path)}")

    print(f"[train_ner_universal] Итого: {len(all_records)} записей")

    if not all_records:
        raise SystemExit("Подготовьте BIO-разметку для активной области.")

    trainer  = HuggingFaceNerTrainer(
        label_list=UNIVERSAL_LABELS,
        base_model_name="DeepPavlov/rubert-base-cased",
    )
    use_case = TrainNerUseCase(trainer=trainer)
    use_case.execute(output_dir=output_dir, dataset=all_records)


if __name__ == "__main__":
    main()
