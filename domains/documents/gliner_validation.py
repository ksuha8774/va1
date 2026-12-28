"""Inputs shared by the read-only GLiNER validation studies."""
from argparse import ArgumentParser
from collections import Counter
from importlib.metadata import version
import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from gliner import GLiNER

from scripts.generate_gliner_data import GLINER_ARTIFACT_VERSIONS, GLINER_VERSION, MODEL_ID, MODEL_REVISION
from scripts.train_gliner import ORIGINAL_WEIGHTS_SHA256, read_json, sha256_file
from .research_data import ROOT, mentions, phrase_key, reviewed_frames
from .research_data import NER_ENTITIES


FINETUNING = ROOT / "runs/domains/documents/research/gliner-v0.5-finetuning"
BASE = Path(__file__).resolve().parents[2] / "models/base" / MODEL_ID


def study_args(description):
    parser = ArgumentParser(description=description)
    parser.add_argument("--snapshot", type=Path, default=BASE)
    parser.add_argument("--fine-tuning", type=Path, default=FINETUNING)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path")
    if version("gliner") != GLINER_VERSION:
        parser.error(f"This study requires gliner=={GLINER_VERSION}")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.set_num_threads(3)
    return args


def validation_cases(fine_tuning):
    splits = [read_json(fine_tuning / mode / "split.json") for mode in ("intents", "slots")]
    if splits[0] != splits[1]:
        raise ValueError("The two experiments used different splits")
    split = splits[0]
    wanted = set(split["validation_queries"])
    if len(wanted) != 72 or wanted & set(split["train_queries"]):
        raise ValueError("Expected 72 independent validation phrases from the saved training split")
    frames = reviewed_frames()
    cases = []
    for frame_name, frame in frames.items():
        targets = {slot.entity.name for slot in frame.slots} & set(NER_ENTITIES)
        for phrase in frame.training_phrases:
            if phrase_key(phrase.text) not in wanted:
                continue
            gold = [item for item in mentions(phrase) if item["entity"] in NER_ENTITIES]
            if (not set(NER_ENTITIES) <= set(phrase.annotated_entities)
                    or not {item["entity"] for item in gold} <= targets):
                raise ValueError(f"Incomplete or inconsistent validation annotation: {phrase.text}")
            cases.append({"frame": frame_name, "text": phrase.text, "expected": gold,
                          "gold_targets": [name for name in NER_ENTITIES if name in targets]})
    if ({phrase_key(case["text"]) for case in cases} != wanted or len(cases) != len(wanted)
            or Counter(case["frame"] for case in cases) != split["validation_categories"]):
        raise ValueError("The reviewed phrases do not match the saved validation split")
    return frames, cases


def checkpoints(args, mode):
    original = args.snapshot.resolve(strict=True)
    fine = args.fine_tuning / mode
    run = read_json(fine / "run.json")
    if (run["mode"] != mode or run["smoke"] or run["gliner"] not in GLINER_ARTIFACT_VERSIONS
            or run["model_id"] != MODEL_ID or run["revision"] != MODEL_REVISION
            or run["base_weights_sha256"] != ORIGINAL_WEIGHTS_SHA256):
        raise ValueError("The selected run does not match the original GLiNER experiment")
    if (original / "model.safetensors").exists() or sha256_file(original / "pytorch_model.bin") != ORIGINAL_WEIGHTS_SHA256:
        raise ValueError("The original checkpoint does not match the recorded weights")
    return {"zero_shot": original, "fine_tuned": (fine / "model").resolve(strict=True)}


def load_model(path, device):
    return GLiNER.from_pretrained(str(path), local_files_only=True).to(device).eval()


def write_report(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
