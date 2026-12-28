"""Локальные проверенные примеры и отдельные процессы обучения для веб-панели."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock, Thread
from datetime import datetime, timezone
from uuid import uuid4
from framework_domain.bio_conversion import TOKEN_PATTERN, from_spans, to_bio
from framework_domain.entity_types import Entity
from infrastructure.training_inputs import validate_training_rows


TOKEN = TOKEN_PATTERN


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def log_tail(path, *, max_bytes=200_000):
    """Read a bounded suffix while the worker may still be writing UTF-8."""
    try:
        with path.open("rb") as stream:
            end = stream.seek(0, os.SEEK_END)
            stream.seek(max(0, end - max_bytes))
            return stream.read(max_bytes).decode("utf-8", errors="replace").lstrip("\ufffd")
    except FileNotFoundError:
        return ""


def bio_record(record, entity):
    names = {span["entity"] for span in record["spans"]} | {entity}
    entities = {name: Entity(name) for name in names}
    phrase = from_spans(record["text"], record["spans"], entities, names)
    # Контракт веб-моделей: три метки O/B-ENTITY/I-ENTITY, без кодов значений.
    return to_bio(phrase, entity=entity, use_codes=False)


class AnnotationStore:
    def __init__(self, root, categories, entities):
        self.root = Path(root)
        self.path = self.root / "data" / "web_annotations.json"
        self.categories = set(categories)
        self.entities = set(entities)
        self.lock = Lock()

    def _read(self):
        return json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else []

    def list(self):
        with self.lock:
            return self._read()

    def save(self, record):
        text = record["text"]
        if not text.strip() or len(text) > 6000:
            raise ValueError("Введите текст длиной от 1 до 6000 символов")
        if record["category"] not in self.categories:
            raise ValueError("Выберите существующий класс запроса")
        if not record.get("reviewed"):
            raise ValueError("Подтвердите, что проверили класс и все сущности")
        tokens = list(TOKEN.finditer(text))
        starts, ends = {t.start() for t in tokens}, {t.end() for t in tokens}
        spans = sorted(record["spans"], key=lambda s: (s["start"], s["end"]))
        previous_end = -1
        for span in spans:
            start, end = span["start"], span["end"]
            if span["entity"] not in self.entities:
                raise ValueError("Неизвестный тип сущности")
            if not (0 <= start < end <= len(text)) or start < previous_end:
                raise ValueError("Выделения не должны пересекаться или выходить за границы текста")
            if start not in starts or end not in ends:
                raise ValueError("Выделяйте слова целиком, без пробелов по краям")
            previous_end = end
        cleaned = {"text": text, "category": record["category"], "spans": spans,
                   "reviewed": True, "updated_at": datetime.now(timezone.utc).isoformat()}
        with self.lock:
            records = self._read()
            existing = next((i for i, row in enumerate(records) if row["text"] == text), None)
            cleaned["id"] = records[existing]["id"] if existing is not None else uuid4().hex
            if existing is None:
                records.append(cleaned)
            else:
                records[existing] = cleaned
            write_json(self.path, records)
        return cleaned

    def datasets(self):
        records = self.list()
        return {
            "dataset_classifier.json": [{"text": r["text"], "class": r["category"]} for r in records],
            **{f"dataset_{entity}.json": [bio_record(r, entity) for r in records]
               for entity in sorted(self.entities)},
        }


class TrainingWorkspace:
    def __init__(self, root, annotations, model_provider=None, example_paths=()):
        self.root = Path(root)
        self.annotations = annotations
        self.model_provider = model_provider
        self.example_paths = tuple(example_paths)
        self.lock = Lock()
        self.jobs = {}
        self.processes = {}

    def missing_dependencies(self, task=None):
        modules = ["datasets", "accelerate", "sklearn", "seqeval"]
        return [name for name in modules if importlib.util.find_spec(name) is None]

    def catalog(self):
        paths = [*self.example_paths, self.root / "tools" / "data_generation" / "dataset.json"]
        generated = self.root / "tools" / "data_generation"
        paths += sorted(generated.glob("runs/*/dataset_*.json"))
        paths += sorted(generated.glob("runs/*/dataset.json"))
        paths += [generated / "cross_encoder_dataset.json", generated / "runs" / "cross_encoder_dataset.json"]
        items = []
        model_path = self.root / "data" / "information_model.json"
        if model_path.exists():
            from infrastructure.data.information_model_repository import get_model_repository
            model = get_model_repository(model_path).load()
            counts = {entity: 0 for entity in model.entities}
            for frame in model.frames:
                for phrase in frame.training_phrases:
                    for entity in phrase.annotated_entities:
                        counts[entity] += 1
            counts["classifier"] = sum(len(frame.category.phrases) for frame in model.frames if frame.category)
            items.extend({"id": "model:" + task, "task": task,
                          "label": "Информационная модель · frame/category/entity", "count": count}
                         for task, count in counts.items() if count)
        for path in paths:
            if not path.is_file():
                continue
            entity = path.stem.removeprefix("dataset_")
            if path.name.startswith("dataset_") and entity not in self.annotations.entities:
                continue
            task = entity if entity in self.annotations.entities else "classifier"
            if path.stem == "cross_encoder_dataset":
                task = "cross_encoder"
            try:
                rows = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(rows, list) or not rows:
                    continue
                if task == "classifier" and "class" not in rows[0]:
                    continue
            except (ValueError, OSError, TypeError):
                continue
            relative = path.relative_to(self.root).as_posix()
            items.append({"id": hashlib.sha256(relative.encode()).hexdigest()[:20],
                          "task": task, "label": relative, "count": len(rows)})
        count = len(self.annotations.list())
        if count:
            for task in ["classifier", *sorted(self.annotations.entities)]:
                items.insert(0, {"id": "reviewed:" + task, "task": task,
                                 "label": "Проверенные примеры из интерфейса", "count": count})
        return items

    def _dataset_rows(self, dataset_id, task, item=None):
        if item is None:
            item = next((i for i in self.catalog() if i["id"] == dataset_id and i["task"] == task), None)
        if item is None:
            raise ValueError("Выберите датасет, подходящий для этой модели")
        if dataset_id.startswith("reviewed:"):
            filename = "dataset_classifier.json" if task == "classifier" else f"dataset_{task}.json"
            rows = self.annotations.datasets()[filename]
        elif dataset_id.startswith("model:"):
            from infrastructure.data.information_model_repository import (
                get_model_repository, ner_records, InformationModelClassificationRepository,
            )
            model_path = self.root / "data" / "information_model.json"
            if task == "classifier":
                texts, labels = InformationModelClassificationRepository(model_path).load_data()
                rows = [{"text": text, "class": label} for text, label in zip(texts, labels)]
            else:
                rows = list(ner_records(get_model_repository(model_path).load(), task, use_codes=False))
        else:
            source = self.root / item["label"]
            rows = json.loads(source.read_text(encoding="utf-8-sig"))
        return rows

    def start(self, task, dataset_id, epochs, source):
        if task not in {"classifier", "cross_encoder", *self.annotations.entities}:
            raise ValueError("Неизвестная модель")
        if source not in {"current", "base"} or not 1 <= epochs <= 30:
            raise ValueError("Проверьте исходную модель и число эпох (от 1 до 30)")
        missing = self.missing_dependencies(task)
        if missing:
            raise ValueError("Не установлены зависимости обучения: " + ", ".join(missing)
                             + ". Установите requirements.txt в окружение веб-сервера.")
        with self.lock:
            if any(j["status"] in {"running", "queued"} for j in self.jobs.values()):
                raise ValueError("Обучение уже идёт. Дождитесь завершения текущего запуска")
            job_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6]
            output = self.root / "models" / "web_runs" / job_id
            base = "cointegrated/rubert-tiny2" if task == "classifier" else "DeepPavlov/rubert-base-cased"
            if source == "current":
                base_path = self.model_provider().get(task) if self.model_provider else None
                if base_path is None:
                    raise ValueError("Для этой модели нет подходящих локальных весов. Выберите базовую модель")
                base = str(base_path)
            rows = self._dataset_rows(dataset_id, task)
            validate_training_rows(rows, task, base, categories=self.annotations.categories)
            dataset = output / "dataset.json"
            write_json(dataset, rows)
            if task == "cross_encoder":
                cmd = [sys.executable, "-u", str(self.root / "scripts" / "train_cross_encoder.py"),
                       "--base-model", base]
            else:
                cmd = [sys.executable, "-u", str(self.root / "scripts" / "train_from_web.py"),
                       "--task", task, "--base-model", base, "--legacy-storage"]
            cmd += ["--dataset", str(dataset), "--output", str(output / "model"), "--epochs", str(epochs)]
            job = {"id": job_id, "status": "queued", "task": task, "epochs": epochs,
                   "source": source, "output": str((output / "model").relative_to(self.root)),
                   "logs": ["Подготовлен снимок датасета. Запуск процесса обучения…"], "returncode": None}
            self.jobs[job_id] = job
            write_json(output / "run.json", {k: v for k, v in job.items() if k != "logs"})
            Thread(target=self._run, args=(job_id, cmd, output), daemon=True).start()
            return self._snapshot(job)

    @staticmethod
    def _snapshot(job):
        return {**job, "logs": list(job["logs"])}

    def status(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)
            return self._snapshot(job)

    def _training_line(self, job, line):
        pass

    def _publish_training(self, job, output):
        pass

    def _run(self, job_id, cmd, output):
        job = self.jobs[job_id]
        process = None
        final_status = "error"
        try:
            env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
            process = subprocess.Popen(cmd, cwd=self.root, env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            with self.lock:
                self.processes[job_id] = process
                job["status"] = "running"
            with (output / "training.log").open("w", encoding="utf-8") as log:
                if job.get("device"):
                    log.write(f"Выбранное устройство: {job['device_name']}. Python: {job['python']}\n")
                    log.flush()
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    with self.lock:
                        self._training_line(job, line)
                        job["logs"].append(line.rstrip())
                        job["logs"] = job["logs"][-2000:]
            code = process.wait()
            if code == 0:
                self._publish_training(job, output)
            with self.lock:
                job["returncode"] = code
                final_status = "done" if code == 0 else "error"
                job["logs"].append("Обучение завершено. Новые веса сохранены отдельно."
                                   if code == 0 else "Обучение завершилось с ошибкой. Подробности выше.")
        except Exception as exc:
            with self.lock:
                job["logs"].append(str(exc))
        finally:
            if process is not None and callable(getattr(process.stdout, "close", None)):
                process.stdout.close()
            with self.lock:
                self.processes.pop(job_id, None)
                job["completed_at"] = datetime.now(timezone.utc).isoformat()
                # Сначала публикуем манифест для выбора новых весов, затем
                # сообщаем интерфейсу о завершении. После status=done следующий
                # запрос проверки уже увидит эту версию на диске.
                saved = {k: v for k, v in job.items() if k != "logs"}
                saved["status"] = final_status
                try:
                    write_json(output / "run.json", saved)
                except OSError as exc:
                    job.update(status="error", error=f"Не удалось сохранить манифест обучения: {exc}")
                    job["logs"].append(job["error"])
                else:
                    job["status"] = final_status
