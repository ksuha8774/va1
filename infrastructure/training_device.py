"""Verify the selected device in the same interpreter used by the trainer."""
from functools import lru_cache
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic


TRAINING_MODULES = ("datasets", "accelerate", "sklearn", "seqeval", "transformers")


def require_explicit_web_device(requested, output):
    if requested is not None:
        return
    try:
        manifest = json.loads((Path(output).parent / "run.json").read_bytes())
    except FileNotFoundError:
        return
    if (isinstance(manifest, dict) and manifest.get("project") == "schema-assistant"
            and manifest.get("status") in {"queued", "running"}):
        raise ValueError("Веб-сервер запустил обучение без выбора устройства. Перезапустите сервер.")


def resolve_training_device(requested):
    import torch

    device = torch.device(requested or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA недоступна в процессе обучения. Выберите CPU явно или восстановите CUDA.")
    return device


def log_training_device(selected, actual):
    import torch

    actual = torch.device(actual)
    if actual.type != selected.type:
        raise ValueError(f"Запрошено {selected}, тренер выбрал {actual}. Обучение остановлено.")
    name = torch.cuda.get_device_name(actual) if actual.type == "cuda" else "CPU"
    print(f"Устройство обучения: {name} ({actual}). PyTorch {torch.__version__}, CUDA {torch.version.cuda or '—'}.",
          flush=True)


def _inspect_cuda():
    import torch

    missing = [module for module in TRAINING_MODULES if importlib.util.find_spec(module) is None]
    device = resolve_training_device("cuda")
    vector = torch.arange(16, dtype=torch.float32, device=device)
    if (vector @ vector).item() != 1240.0:
        raise ValueError("Контрольная тензорная операция CUDA вернула неверный результат")
    free, total = torch.cuda.mem_get_info()
    return {"ready": not missing, "missing": missing, "python": sys.executable,
            "device_name": torch.cuda.get_device_name(), "torch": torch.__version__,
            "cuda_version": torch.version.cuda, "free_bytes": free, "total_bytes": total,
            "error": "Установите зависимости requirements.txt: " + ", ".join(missing) if missing else ""}


def _probe_cuda(executable):
    if not Path(executable).is_file():
        return {"ready": False, "error": "Не найден Python окружения CUDA. Проверьте GLINER_PYTHON."}
    try:
        process = subprocess.run(
            [str(executable), "-B", "-X", "utf8", str(Path(__file__).resolve())],
            capture_output=True, text=True, encoding="utf-8", timeout=30, check=True,
        )
        return json.loads(process.stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"ready": False, "error": f"Не удалось проверить окружение CUDA: {exc}"}


@lru_cache(maxsize=4)
def _recent_probe(executable, bucket):
    return _probe_cuda(executable)


def probe_cuda(executable, *, refresh=False):
    return _probe_cuda(executable) if refresh else _recent_probe(executable, int(monotonic() // 30))


if __name__ == "__main__":
    try:
        result = _inspect_cuda()
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        result = {"ready": False, "error": str(exc)}
    print(json.dumps(result, ensure_ascii=False))
