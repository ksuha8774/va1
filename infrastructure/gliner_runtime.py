"""Запуск обработчика GLiNER в отдельном процессе."""
import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from queue import Empty, Queue
from threading import RLock, Thread
from time import monotonic

from scripts.generate_gliner_data import MODEL_ID, MODEL_REVISION
from infrastructure.ml.input_validation import InputLengthError


ROOT = Path(__file__).resolve().parents[1]
GLINER_TASKS = {"gliner-intents": "intents", "gliner-slots": "slots"}
DATASETS = {"intents.json": "gliner-intents", "span_automatic.json": "gliner-slots",
            "span_reviewed.json": "gliner-slots"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def configured_path(root, value):
    return (root / value).resolve()


def domain_options(profile):
    path = os.getenv("GLINER_WEB_CONFIG", "gliner_web.json")
    path = configured_path(profile.root, path)
    if not path.is_file() and not os.getenv("GLINER_WEB_CONFIG"):
        return {}
    config = read_json(path).get(profile.id, {})
    if not isinstance(config, dict):
        raise ValueError("Некорректная конфигурация GLiNER выбранной области")
    return config


def preparation_inputs(profile):
    config = domain_options(profile)
    paths = {}
    for key in ("reviewed", "validation_split"):
        if config.get(key):
            paths[key] = configured_path(profile.root, config[key])
    references = config.get("holdouts", ())
    if not isinstance(references, (list, tuple)):
        raise ValueError("В конфигурации GLiNER holdouts должен быть списком")
    paths.update({f"holdout_{i}{Path(value).suffix.lower()}": configured_path(profile.root, value)
                  for i, value in enumerate(references)})
    return paths


def registered_models(profile, frames, settings):
    """Resolve web runs and explicitly registered historical runs for one domain."""
    from infrastructure.model_metadata import gliner_checkpoint
    from tools.data_generation.domain.gliner_data import intent_labels

    slots = {slot.entity.name: slot.entity for frame in frames for slot in frame.slots}
    legacy = domain_options(profile).get("legacy_models", {})
    models, errors = {}, {}
    candidates = profile.model_candidates(settings)
    for task, role in GLINER_TASKS.items():
        sources = [(path, False) for path in candidates.get(task, ())]
        if task in legacy:
            path = configured_path(profile.root, legacy[task]) / "model"
            if (path / "model.safetensors").is_file():
                sources.append((path, True))
        for path, is_legacy in sources:
            try:
                run = read_json(path.parent / "run.json")
                mode, digest = gliner_checkpoint(task, path, run)
                if is_legacy:
                    dataset = Path(run["dataset"]).resolve()
                    if not dataset.is_relative_to(profile.root):
                        raise ValueError("Исходные данные исторической модели находятся вне проекта")
                    audit = read_json(dataset.parent / "report.json")
                    if role == "intents":
                        rows = read_json(dataset)
                        pairs = [(r["categories"][0], rows[r["dataset_index"]]["ner"][0][2])
                                 for r in audit["intents"]["records"] if "dataset_index" in r]
                        labels = dict(pairs)
                        if set(pairs) != set(labels.items()):
                            raise ValueError("В историческом наборе метки намерений расходятся")
                    else:
                        prompts = audit["instruction_labels"]
                        if any(name not in slots or label not in [item.description for item in slots[name].description]
                               for name, label in prompts.items()):
                            raise ValueError("Текстовые метки исторической модели отсутствуют в схеме")
                        labels = list(prompts)
                else:
                    labels = run["intent_labels" if role == "intents" else "entity_labels"]
                if role == "intents" and labels != intent_labels(frames, mode):
                    raise ValueError("Метки намерений обученной модели расходятся с текущей схемой")
                if role == "slots" and (not labels or not set(labels) <= slots.keys()):
                    raise ValueError("Метки сущностей обученной модели отсутствуют в текущей схеме")
                identifier = ("legacy-" + role) if is_legacy else path.parent.name
                title = "Ранее обученная модель" if is_legacy else ("Техническая проба" if run.get("smoke") else "Дообученная модель")
                models[f"{task}:{identifier}"] = {"path": path, "revision": digest, "role": role, "mode": mode,
                                                     "labels": labels, "title": f"{title} · {identifier}"}
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors[task] = str(exc)
    return models, errors


@lru_cache(maxsize=8)
def runtime(root):
    return GLiNERRuntime(Path(root))


class GLiNERRuntime:
    def __init__(self, root):
        self.root = root
        self.python = configured_path(root, os.getenv("GLINER_PYTHON", sys.executable))
        default = Path("models/base") / MODEL_ID
        self.snapshot = configured_path(root, os.getenv("GLINER_SNAPSHOT", str(default)))
        self.device = os.getenv("GLINER_INFERENCE_DEVICE", "cpu")
        self.lock = RLock()
        self.process = None
        self.responses = None
        self.probe_cache = None
        self.gpu_training = False
        self.verified_models = {}

    @staticmethod
    def env():
        return {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}

    def command(self, script, *args):
        if not self.python.is_file():
            raise ValueError("Не найден интерпретатор Python для GLiNER. Проверьте GLINER_PYTHON.")
        return [str(self.python), "-B", "-u", str(ROOT / "scripts" / script), *map(str, args)]

    def probe(self, *, refresh=False):
        with self.lock:
            if not refresh and self.probe_cache and monotonic() - self.probe_cache[0] < 60:
                return self.probe_cache[1]
            try:
                command = self.command("gliner_inference_worker.py", "--snapshot", self.snapshot, "--probe")
                result = subprocess.run(command, cwd=self.root, env=self.env(), capture_output=True,
                                        text=True, encoding="utf-8", timeout=90, check=True)
                data = json.loads(result.stdout)
                if data.get("error"):
                    data = {"ready": False, "error": data["error"]}
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                data = {"ready": False, "error": str(exc)}
            self.probe_cache = (monotonic(), data)
            return data

    def require(self):
        probe = self.probe()
        if not probe.get("ready"):
            raise ValueError(probe.get("error", "Окружение GLiNER не готово"))
        return probe

    def start_training(self, precision):
        with self.lock:
            if self.device == "cuda":
                self.close()
            probe = self.probe(refresh=True)
            if not probe.get("ready") or not probe.get("cuda"):
                raise ValueError(probe.get("error", "Для обучения GLiNER нужна доступная CUDA"))
            if precision == "bf16" and not probe.get("bf16"):
                raise ValueError("GPU не поддерживает BF16. Выберите FP32.")
            if probe["free_bytes"] < 3 * 1024**3:
                raise ValueError("Для запуска GLiNER требуется не менее 3 ГиБ свободной VRAM")
            self.gpu_training = True
            return probe

    def reserve_gpu(self):
        with self.lock:
            if self.device == "cuda":
                self.close()
            self.gpu_training = True

    def finish_training(self):
        with self.lock:
            self.gpu_training = False
            self.probe_cache = None

    def close(self):
        with self.lock:
            process, self.process, self.responses = self.process, None, None
            self.verified_models.clear()
            if process is not None:
                try:
                    process.stdin.close()
                except OSError:
                    pass
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

    @staticmethod
    def _read_responses(process, responses):
        try:
            with process.stdout:
                for line in process.stdout:
                    responses.put(line)
        finally:
            responses.put(None)

    def request(self, operation, **payload):
        with self.lock:
            model_key = (operation, payload.get("model"), payload.get("revision"))
            if self.device not in {"cpu", "cuda"}:
                raise ValueError("GLINER_INFERENCE_DEVICE должен быть cpu или cuda")
            if self.device == "cuda" and self.gpu_training:
                raise ValueError("GLiNER использует GPU для обучения. Дождитесь завершения.")
            if self.process is None or self.process.poll() is not None:
                self.close()
                try:
                    health = self.require()
                except ValueError as exc:
                    raise RuntimeError(str(exc)) from exc
                if self.device == "cuda" and not health.get("cuda"):
                    raise RuntimeError("CUDA для инференса GLiNER недоступна")
                self.process = subprocess.Popen(
                    self.command("gliner_inference_worker.py", "--snapshot", self.snapshot, "--device", self.device),
                    cwd=self.root, env=self.env(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    text=True, encoding="utf-8", bufsize=1,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                self.responses = Queue()
                Thread(target=self._read_responses, args=(self.process, self.responses), daemon=True).start()
            try:
                self.process.stdin.write(json.dumps({"operation": operation, **payload}, ensure_ascii=False) + "\n")
                self.process.stdin.flush()
                line = self.responses.get(timeout=90)
                if line is None:
                    raise ValueError("Процесс GLiNER неожиданно завершился")
                response = json.loads(line)
            except (OSError, ValueError, Empty) as exc:
                self.close()
                raise RuntimeError(f"Нет ответа от процесса GLiNER: {exc}") from exc
            if "error" in response:
                if response.get("error_kind") == "input_too_long":
                    raise InputLengthError(response["error"])
                self.verified_models[model_key] = response.get("error_kind", "processing_error")
                raise RuntimeError(response["error"])
            self.verified_models[model_key] = "ready"
            return response["result"]

    def model_state(self, operation, path, revision):
        with self.lock:
            if self.process is None or self.process.poll() is not None:
                return "compatible"
            return self.verified_models.get((operation, str(path), revision), "compatible")
