"""Local stdin/stdout GLiNER worker. Only protocol messages go to stdout."""
import argparse
from collections import OrderedDict
from contextlib import redirect_stdout
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from infrastructure.bio_provenance import morphology_versions
from infrastructure.ml.input_validation import InputLengthError
from infrastructure.schema_source import model_source_hash, read_model_sources, read_schema_details
from scripts.generate_gliner_data import CONFIG_SHA256, GLINER_VERSION
from scripts.train_gliner import ORIGINAL_WEIGHTS_SHA256, sha256_file


class ModelLoadError(RuntimeError):
    pass


def verify_base(snapshot):
    if version("gliner") != GLINER_VERSION:
        raise ValueError(f"Требуется gliner=={GLINER_VERSION}")
    if not (snapshot / "gliner_config.json").is_file():
        raise ValueError("Для GLiNER нужна базовая модель из каталога models/base полной сборки.")
    if (sha256((snapshot / "gliner_config.json").read_bytes()).hexdigest() != CONFIG_SHA256
            or not (snapshot / "pytorch_model.bin").is_file() or (snapshot / "model.safetensors").exists()):
        raise ValueError("Не найден исходный локальный чекпойнт GLiNER v0.5")


def probe(snapshot):
    import torch

    verify_base(snapshot)
    cuda = torch.cuda.is_available()
    return {"ready": True, "gliner": version("gliner"), "morphology": morphology_versions(),
            "cuda": cuda, "bf16": cuda and torch.cuda.is_bf16_supported(including_emulation=False),
            "free_bytes": torch.cuda.mem_get_info()[0] if cuda else 0,
            "gpu": torch.cuda.get_device_name() if cuda else None}


@lru_cache(maxsize=8)
def slots_for(path, schema_hash, dictionary_hash):
    path = Path(path)
    sources = read_model_sources(path)
    dictionary = sources.get("entities.py")
    if (model_source_hash(sources) != schema_hash
            or (sha256(dictionary).hexdigest() if dictionary is not None else None) != dictionary_hash):
        raise ValueError("Информационная модель изменилась во время проверки")
    frames, _, _ = read_schema_details(path, sources=sources)
    return {slot.entity.name: slot for frame in frames for slot in frame.slots}


class Worker:
    def __init__(self, snapshot, device):
        import torch

        verify_base(snapshot)
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA для инференса GLiNER недоступна")
        torch.set_num_threads(3)
        self.snapshot, self.device = snapshot, device
        self.models = OrderedDict()

    def model(self, path, revision):
        from gliner import GLiNER
        import torch

        key = (path, revision)
        if key in self.models:
            self.models.move_to_end(key)
            return self.models[key]
        for known in tuple(self.models):
            if known[0] == path:
                del self.models[known]
        if len(self.models) >= 3:
            self.models.popitem(last=False)
            if self.device == "cuda":
                torch.cuda.empty_cache()
        if path == self.snapshot and sha256_file(path / "pytorch_model.bin") != ORIGINAL_WEIGHTS_SHA256:
            raise ValueError("Веса исходного GLiNER не совпадают с закреплённой ревизией")
        model = GLiNER.from_pretrained(str(path), local_files_only=True).to(self.device).eval()
        self.models[key] = model
        return model

    def infer(self, request):
        from infrastructure.ml.transformers_adapters import GLiNERClassifier, GLiNERSlotExtractor
        import torch

        operation = request["operation"]
        if operation not in {"classify", "extract"}:
            raise ValueError("Неизвестная операция GLiNER")
        try:
            model = self.model(Path(request["model"]), request["revision"])
        except Exception as exc:
            raise ModelLoadError(str(exc)) from exc
        text = request["text"]
        with torch.inference_mode():
            if operation == "classify":
                adapter = GLiNERClassifier(class_names=request["labels"], model=model, raise_errors=True)
                return adapter.classify(text)
            slot = slots_for(request["schema"], request["schema_hash"], request["dictionary_hash"])[request["entity"]]
            adapter = GLiNERSlotExtractor(model=model)
            if adapter.slot_label_mode != request["label_mode"]:
                raise ValueError("Чекпойнт GLiNER использует другой режим меток")
            return [{"value": value.text_value, "raw_text": value.raw_text, "start": value.start,
                     "end": value.end, "score": value.score} for value in adapter.extract(text, slot)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.probe:
        try:
            with redirect_stdout(sys.stderr):
                result = probe(args.snapshot)
        except Exception as exc:
            result = {"error": str(exc)}
        print(json.dumps(result, ensure_ascii=False))
        return
    with redirect_stdout(sys.stderr):
        worker = Worker(args.snapshot, args.device)
    for line in sys.stdin:
        try:
            with redirect_stdout(sys.stderr):
                result = worker.infer(json.loads(line))
            response = {"result": result}
        except InputLengthError as exc:
            response = {"error": str(exc), "error_kind": "input_too_long"}
        except ModelLoadError as exc:
            response = {"error": str(exc), "error_kind": "load_error"}
        except Exception as exc:
            response = {"error": str(exc)}
        print(json.dumps(response, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
