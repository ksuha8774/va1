"""Use the live active-domain selector for NER evaluation inputs."""
import json
from pathlib import Path

from application.training_data import training_phrase_key
from framework_domain.bio_conversion import from_bio
from infrastructure.active_domain import active_profile
from infrastructure.gliner_runtime import preparation_inputs
from infrastructure.model_metadata import read_json
from infrastructure.schema_analysis import SchemaAnalysis
from scripts.train_gliner import sha256_file


class NerEvaluationInputs:
    def __init__(self, root):
        self.profile = active_profile(root)
        self.analysis = SchemaAnalysis(self.profile)
        self.status = self.analysis.status()
        self.entities = set(self.analysis.settings.NER_MODEL_DIRS) | {
            task for task in self.status["model_errors"] if task not in {"classifier", "cross_encoder"}
        }

    def model(self, task):
        if task not in self.entities:
            raise ValueError(f"{task}: сущность не объявлена для NER в области {self.profile.id}")
        model = self.analysis.settings.NER_MODEL_DIRS.get(task)
        if model is None:
            reason = self.status["model_errors"].get(task, "нет подходящих весов")
            raise ValueError(f"{task}: в активной области {self.profile.id} нет совместимой NER-модели. {reason}")
        slots = {slot.entity.name: slot for frame in self.analysis.schema.get_schema().values()
                 for slot in frame.slots}
        run_path = model.parent / "run.json"
        run = read_json(run_path) if run_path.is_file() else {}
        return model, slots[task], {
            "domain": self.profile.id, "path": str(model), "run_id": run.get("id", model.parent.name)
            if run else None, "selection": "run" if run else "configured",
            "warning": self.status["model_warnings"].get(task),
        }

    def holdout(self, task, slot, model, path=None):
        if path is None:
            paths = [candidate for key, candidate in preparation_inputs(self.profile).items()
                     if key.startswith("holdout_") and candidate.name == f"dataset_{task}_holdout.json"]
            if len(paths) != 1:
                raise ValueError(f"{task}: для активной области {self.profile.id} не задан BIO holdout. "
                                 "Укажите отдельный размеченный JSON через параметры команды")
            path = paths[0]
        path = Path(path).resolve()
        rows = read_json(path)
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"{path}: нужен непустой список BIO-записей")
        for index, row in enumerate(rows, 1):
            try:
                from_bio(row, {task: slot.entity})
            except (TypeError, KeyError, ValueError) as exc:
                raise ValueError(f"{path}, запись {index}: {exc}") from exc
        training = model.parent / "dataset.json"
        manifest = model.parent / "run.json"
        overlap = None
        if manifest.is_file() and training.is_file():
            saved_digest = read_json(manifest).get("dataset_sha256")
            if saved_digest and sha256_file(training) != saved_digest:
                raise ValueError(f"{task}: контрольная сумма сохранённого обучающего набора не совпадает")
            with training.open(encoding="utf-8-sig") as file:
                train_rows = json.load(file)
            trained = {training_phrase_key(row["text"]) for row in train_rows if row.get("text")}
            if len(trained):
                overlap = sum(training_phrase_key(row["text"]) in trained for row in rows)
                if overlap:
                    raise ValueError(f"{task}: {overlap} оценочных записей совпадают с данными обучения ({training})")
        return rows, {
            "path": str(path), "sha256": sha256_file(path), "records": len(rows),
            "training_overlap": overlap,
            "training_snapshot": str(training) if overlap is not None else None,
        }
