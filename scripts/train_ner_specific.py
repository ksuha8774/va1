# scripts/train_ner_specific.py
import os
import sys

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

from infrastructure.data.json_repositories import JsonNerRepository
from infrastructure.ml.transformers_trainers import HuggingFaceNerTrainer
from application.use_cases_train import TrainNerUseCase
from infrastructure.schema_repository import InMemorySchemaRepository
from infrastructure.system_factory import schema_slots


def collect_labels(records: list) -> list:
    """
    Собирает все уникальные BIO-метки из датасета и гарантирует,
    что для каждой B-ENTITY есть парная I-ENTITY.
    Порядок: O, B-X, I-X, B-Y, I-Y ... (важен для выравнивания токенов).
    """
    b_tags = set()
    for r in records:
        for lbl in r.get("labels", []):
            if lbl.startswith("B-"):
                b_tags.add(lbl[2:])  # имя без префикса

    labels = ["O"]
    for tag in sorted(b_tags):
        labels.append(f"B-{tag}")
        labels.append(f"I-{tag}")
    return labels


def latest_run_dir(gen_dir: str) -> str:
    """
    Возвращает папку последнего запуска из runs/.
    Учитывает только папки с именем формата YYYY-MM-DD_HH-MM-SS.
    """
    import re
    runs_dir = os.path.join(gen_dir, "runs")
    if not os.path.isdir(runs_dir):
        return gen_dir  # fallback — старое поведение
    date_pattern = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$")
    runs = sorted(
        [
            d for d in os.listdir(runs_dir)
            if os.path.isdir(os.path.join(runs_dir, d)) and date_pattern.match(d)
        ],
        reverse=True,
    )
    if not runs:
        print("[train_ner_specific] Папки с датасетами не найдены в runs/")
        return gen_dir
    chosen = os.path.join(runs_dir, runs[0])
    print(f"[train_ner_specific] Используем датасеты из: {chosen}")
    return chosen


def prepared_ner_folder():
    """Выбирает последний совместимый снимок разметки активной области."""
    from infrastructure.schema_workspace import SchemaDataWorkspace

    workspace = SchemaDataWorkspace(PROJECT_ROOT)
    for job in workspace.jobs():
        if job.get("kind") != "ner" or job["status"] != "done":
            continue
        if any(job.get(key) for key in ("stale_pipeline", "stale_source", "stale_dictionary")):
            continue
        return workspace.artifact(job["id"], "dataset.json").parent
    return None


def train_prepared_entity(entity_name):
    folder = prepared_ner_folder()
    if folder is None:
        raise SystemExit("Для обучения нужна актуальная BIO-разметка.")
    path = folder / f"dataset_{entity_name}.json"
    if not path.is_file():
        raise SystemExit(f"В активной области нет разметки {entity_name}.")
    records = JsonNerRepository(file_path=path).load_data()
    trainer = HuggingFaceNerTrainer(
        label_list=["O", f"B-{entity_name}", f"I-{entity_name}"],
        base_model_name="DeepPavlov/rubert-base-cased",
    )
    output = os.path.join(PROJECT_ROOT, "models", f"rubert-ner-{entity_name}")
    TrainNerUseCase(trainer=trainer).execute(output_dir=output, dataset=records)


def main():
    gen_dir    = os.path.join(PROJECT_ROOT, "tools", "data_generation")
    models_dir = os.path.join(PROJECT_ROOT, "models")
    data_dir   = prepared_ner_folder() or latest_run_dir(gen_dir)

    # Строим множество допустимых имён сущностей из домена
    known_entity_names = {slot.entity.name for slot in schema_slots(InMemorySchemaRepository())}

    # Собираем все dataset_{ENTITY}.json из последнего запуска
    entity_datasets = {}
    for filename in sorted(os.listdir(data_dir)):
        if not (filename.startswith("dataset_") and filename.endswith(".json")):
            continue

        entity_name = filename[len("dataset_"):-len(".json")]

        # Пропускаем служебные файлы
        if entity_name == "universal":
            continue

        # Пропускаем если имя не совпадает ни с одной сущностью домена
        if entity_name not in known_entity_names:
            print(f"[train_ner_specific] Пропуск {filename} (не является сущностью домена)")
            continue

        entity_datasets[entity_name] = os.path.join(data_dir, filename)

    if not entity_datasets:
        print("[train_ner_specific] Датасеты dataset_ENTITY.json не найдены.")
        return

    print(f"[train_ner_specific] Entity для обучения: {sorted(entity_datasets.keys())}")
    print(f"[train_ner_specific] Всего моделей: {len(entity_datasets)}\n")

    trained, skipped = 0, 0

    for entity_name, dataset_path in sorted(entity_datasets.items()):
        print(f"{'='*60}")
        print(f"[train_ner_specific] Entity: {entity_name}")

        repo    = JsonNerRepository(file_path=dataset_path)
        records = repo.load_data()
        print(f"  Записей в датасете: {len(records)}")

        if len(records) < 10:
            print(f"  [ПРОПУСК] Слишком мало записей ({len(records)} < 10)")
            skipped += 1
            continue

        # Собираем метки из реальных данных — не хардкодим
        labels = collect_labels(records)
        print(f"  Метки ({len(labels)}): {labels}")

        output_dir = os.path.join(models_dir, f"rubert-ner-{entity_name}")

        trainer  = HuggingFaceNerTrainer(
            label_list=labels,
            base_model_name="DeepPavlov/rubert-base-cased",
        )
        use_case = TrainNerUseCase(trainer=trainer)
        use_case.execute(output_dir=output_dir, dataset=records)
        print(f"  Модель сохранена: {output_dir}\n")
        trained += 1

    print(f"{'='*60}")
    print(f"[train_ner_specific] Готово. Обучено: {trained}, пропущено: {skipped}")


if __name__ == "__main__":
    main()
