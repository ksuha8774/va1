"""Fine-tune the original GLiNER checkpoint on prepared intent or span JSON."""
import argparse
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from infrastructure.schema_source import model_source_hash, read_model_sources, read_schema_details
from application.training_data import training_phrase_key, validation_groups
from scripts.generate_gliner_data import (
    CONFIG_SHA256, GLINER_ARTIFACT_VERSIONS, MODEL_ID, MODEL_REVISION, _checkpoint_splitter, _holdouts, write_json,
)
from tools.data_generation.domain.gliner_data import intent_labels


ORIGINAL_WEIGHTS_SHA256 = "c525ec47bac7dd49a0fef14a7d79c55247fe468e1e13ac0050d3b7136507a1f4"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256_file(path):
    digest = sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_examples(rows, audit, splitter, labels, limits, mode, *, categories=None):
    """Bind the prepared JSON to its original texts and exact adapter labels."""
    if not isinstance(rows, list) or not rows or not isinstance(audit, list):
        raise ValueError("The prepared dataset contains no valid list of examples")
    if any(not isinstance(record, dict) for record in audit):
        raise ValueError("The dataset report must contain objects")
    records = {record["dataset_index"]: record for record in audit if "dataset_index" in record}
    if len(records) != sum("dataset_index" in record for record in audit) or set(records) != set(range(len(rows))):
        raise ValueError("The dataset and its report have different row indices")
    examples = []
    for index, row in enumerate(rows):
        record = records[index]
        text = record.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Dataset report row {index} has no text")
        words = list(splitter(text))
        if (not isinstance(row, dict) or set(row) != {"tokenized_text", "ner", "negatives"}
                or not words or len(words) > limits["max_len"]
                or not isinstance(row["ner"], list) or not isinstance(row["negatives"], list)
                or any(not isinstance(label, str) for label in row["negatives"])
                or [word for word, _, _ in words] != row["tokenized_text"]):
            raise ValueError(f"Dataset row {index} has incompatible fields or tokenization")
        for span in row["ner"]:
            if not isinstance(span, list) or len(span) != 3:
                raise ValueError(f"Invalid span in dataset row {index}")
            start, end, label = span
            if not (type(start) is int and type(end) is int and 0 <= start <= end < len(words)
                    and isinstance(label, str) and label in labels):
                raise ValueError(f"Invalid span in dataset row {index}")
        spans = Counter((label, words[start][1], words[end][2]) for start, end, label in row["ner"])
        positive = {label for label, _, _ in spans}
        negatives = set(row["negatives"])
        active = positive | negatives
        if (positive & negatives or len(negatives) != len(row["negatives"]) or not active
                or not active <= labels.keys() or len(active) > limits["max_types"]):
            raise ValueError(f"Invalid active or negative labels in dataset row {index}")

        if mode == "intents":
            category, = record["categories"]
            if (row["ner"] != [[0, len(words) - 1, next(iter(positive), None)]]
                    or len(positive) != 1 or labels[next(iter(positive))] != category or active != labels.keys()):
                raise ValueError(f"Invalid whole-phrase intent target in dataset row {index}")
        else:
            category = record["category"]
            expected_spans = Counter()
            expected_negatives = set()
            for name in labels:
                layer = record["layers"].get(name, {})
                if layer.get("active") and layer["status"] == "MATCHED":
                    expected_spans.update((name, start, end) for start, end in layer["spans"])
                if layer.get("active") and layer["status"] == "ABSENT":
                    expected_negatives.add(name)
            if spans != expected_spans or negatives != expected_negatives:
                raise ValueError(f"Spans or verified negatives differ from the report in row {index}")
        if categories is not None and category not in categories:
            raise ValueError(f"Dataset row {index} uses an unknown category: {category!r}")
        examples.append({"text": text, "key": training_phrase_key(text), "category": category,
                         "row": row, "spans": spans, "active": active})
    return examples


def split_examples(examples, validation_keys, holdout_keys, seed, mode):
    from sklearn.model_selection import train_test_split

    groups = {}
    labels = {}
    for example in examples:
        key = training_phrase_key(example["key"])
        groups.setdefault(key, set()).add(example["category"])
        labels.setdefault(key, set()).update(label for label, _, _ in example["spans"])
    if groups.keys() & {training_phrase_key(key) for key in holdout_keys}:
        raise ValueError("The prepared dataset overlaps the independent test")
    if len(groups) < 2:
        raise ValueError("At least two distinct phrases are required")
    if validation_keys is None:
        keys = sorted(groups)
        strata = [tuple(sorted(groups[key])) for key in keys]
        count = math.ceil(0.2 * len(keys))
        stratified = (len(set(strata)) <= min(count, len(keys) - count)
                      and min(Counter(strata).values()) >= 2)
        # Integer strata keep multi-category phrase groups intact.
        strata_ids = {name: index for index, name in enumerate(sorted(set(strata)))}
        _, val = train_test_split(keys, test_size=count, random_state=seed,
                                  stratify=[strata_ids[item] for item in strata] if stratified else None)
        validation = set(val)
    else:
        if not isinstance(validation_keys, list) or any(not isinstance(text, str) for text in validation_keys):
            raise ValueError("The saved validation split must be a list of phrases")
        validation = {training_phrase_key(text) for text in validation_keys}
        if len(validation) != len(validation_keys) or not validation or not validation < groups.keys():
            raise ValueError("The saved validation split must be a unique, strict subset of the prepared phrases")

    observed = set().union(*labels.values())
    if (set().union(*(labels[key] for key in validation)) != observed
            or set().union(*(labels[key] for key in groups.keys() - validation)) != observed):
        if validation_keys is None:
            validation = validation_groups(labels, seed=seed)
        else:
            raise ValueError(f"Both {mode} partitions need positive examples of every observed label")
    train = [example for example in examples if training_phrase_key(example["key"]) not in validation]
    val = [example for example in examples if training_phrase_key(example["key"]) in validation]
    if not observed:
        raise ValueError(f"Both {mode} partitions need positive examples of every observed label")
    return train, val


def validation_score(model, mode, examples, labels, slots):
    from infrastructure.ml.transformers_adapters import GLiNERClassifier, GLiNERSlotExtractor
    from sklearn.metrics import f1_score
    import torch

    model.eval()
    with patch("gliner.GLiNER.from_pretrained", return_value=model):
        adapter = (GLiNERClassifier(class_names=list(labels)) if mode == "intents" else GLiNERSlotExtractor())
    with torch.inference_mode():
        if mode == "intents":
            gold = [example["row"]["ner"][0][2] for example in examples]
            failures = []
            predict = model.predict_entities

            def observe(*args, **kwargs):
                try:
                    return predict(*args, **kwargs)
                except Exception as exc:
                    failures.append(exc)
                    raise

            with patch.object(model, "predict_entities", side_effect=observe):
                predicted = [adapter.classify(example["text"])[0] for example in examples]
            if failures:
                raise RuntimeError("The intent adapter failed during validation") from failures[0]
            return float(f1_score(gold, predicted, labels=list(labels), average="macro", zero_division=0))
        tp = fp = fn = 0
        for example in examples:
            prediction = Counter()
            for name in sorted(example["active"]):
                for value in adapter.extract(example["text"], slots[name]):
                    prediction[value.description.entity.name, value.start, value.end] += 1
            gold = example["spans"]
            tp += (prediction & gold).total()
            fp += (prediction - gold).total()
            fn += (gold - prediction).total()
        return 2 * tp / max(1, 2 * tp + fp + fn)


def target_count(examples):
    return 3 * sum(len(item["row"]["tokenized_text"]) * len(item["active"]) for item in examples)


def summed_loss(model, collator, examples, precision):
    import torch

    inputs = collator([item["row"] for item in examples])
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if precision == "bf16" else nullcontext()
    with autocast:
        loss = model(**inputs, alpha=model.config.loss_alpha, gamma=model.config.loss_gamma, reduction="sum").loss
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite GLiNER loss")
    return loss


def validation_loss(model, collator, examples, micro_batch, precision):
    import torch

    model.eval()
    with torch.inference_mode():
        loss = sum(summed_loss(model, collator, examples[i:i + micro_batch], precision).item()
                   for i in range(0, len(examples), micro_batch))
    return loss / target_count(examples)


def memory_usage():
    import psutil
    import torch

    info = psutil.Process().memory_info()
    return {
        "rss_bytes": info.rss,
        "peak_working_set_bytes": getattr(info, "peak_wset", None),
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else None,
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else None,
    }


def progress(args, **event):
    if getattr(args, "web_progress", False):
        print("GLINER_PROGRESS " + json.dumps(event, allow_nan=False), flush=True)


def optimize(model, train, val, labels, slots, args):
    import torch
    from gliner.data_processing.collator import DataCollator
    from transformers import get_linear_schedule_with_warmup

    encoder = model.model.token_rep_layer.bert_layer.model.encoder.layer
    if args.encoder_layers > len(encoder):
        raise ValueError(f"The encoder has only {len(encoder)} layers")
    model.requires_grad_(False)
    model.model.scorer.requires_grad_(True)
    for layer in encoder[len(encoder) - args.encoder_layers:]:
        layer.requires_grad_(True)
    trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    groups = {}
    for name, parameter in trainable.items():
        lr = args.encoder_lr if "token_rep_layer" in name else args.head_lr
        decay = args.weight_decay if parameter.ndim > 1 else 0.0
        groups.setdefault((lr, decay), []).append(parameter)
    optimizer = torch.optim.AdamW([{"params": params, "lr": lr, "weight_decay": decay}
                                   for (lr, decay), params in groups.items()], foreach=False)
    collator = DataCollator(model.config, data_processor=model.data_processor, prepare_labels=True)
    effective_batch = args.micro_batch * args.accumulation
    total_steps = 1 if args.smoke else args.epochs * math.ceil(len(train) / effective_batch)
    warmup = 0 if args.smoke else math.ceil(total_steps * args.warmup)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, total_steps)
    rng = random.Random(args.seed)
    best, best_score, history = None, -1.0, []
    updates = stale = 0

    for epoch in range(1, (1 if args.smoke else args.epochs) + 1):
        progress(args, phase="training", current_epoch=epoch)
        epoch_started = perf_counter()
        order = rng.sample(train, len(train))
        if args.smoke:
            order = sorted(order, key=lambda item: len(item["row"]["tokenized_text"]), reverse=True)[:effective_batch]
        model.train()
        losses, targets = 0.0, 0
        for first in range(0, len(order), effective_batch):
            group = order[first:first + effective_batch]
            count = target_count(group)
            optimizer.zero_grad(set_to_none=True)
            for i in range(0, len(group), args.micro_batch):
                loss = summed_loss(model, collator, group[i:i + args.micro_batch], args.precision)
                (loss / count).backward()
                losses += loss.detach().item()
            targets += count
            torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            updates += 1
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)
        validation_started = perf_counter()
        evaluation_rows = val[:1] if args.smoke else val
        # Reporting validation loss must not advance GLiNER's training-time label shuffle.
        random_state = random.getstate()
        try:
            random.seed(args.seed)
            val_loss = validation_loss(model, collator, evaluation_rows, args.micro_batch, args.precision)
        finally:
            random.setstate(random_state)
        score = validation_score(model, args.mode, evaluation_rows, labels, slots)
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)
        history.append({"epoch": epoch, "train_loss_per_target": losses / targets,
                        "validation_loss_per_target": val_loss, "validation_score": score,
                        "optimizer_updates": updates, "train_examples": len(order),
                        "validation_examples": len(evaluation_rows),
                        "train_seconds": validation_started - epoch_started,
                        "validation_seconds": perf_counter() - validation_started,
                        **memory_usage()})
        print(history[-1], flush=True)
        if score > best_score:
            best_score, stale = score, 0
            best = {name: parameter.detach().to(device="cpu", copy=True) for name, parameter in trainable.items()}
            best_epoch = epoch
        else:
            stale += 1
        progress(args, phase="training", best_epoch=best_epoch, **history[-1])
        if stale >= args.patience:
            break

    with torch.no_grad():
        for name, parameter in trainable.items():
            parameter.copy_(best[name])
    return history, best_epoch, sum(p.numel() for p in trainable.values())


def train(args):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from gliner import GLiNER
    from transformers import set_seed

    snapshot, output = args.snapshot.resolve(strict=True), args.output.resolve()
    if output.exists() or output.is_relative_to(snapshot):
        raise ValueError("Choose a new output directory outside the original checkpoint")
    if not args.validate_only and args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"CUDA unavailable with PyTorch {torch.__version__}; no CPU fallback")
    if not args.validate_only and args.precision == "bf16" and (
        args.device != "cuda" or not torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        raise ValueError("bf16 requires a CUDA device with native support; use fp32 for CPU")
    splitter, limits = _checkpoint_splitter(snapshot)
    weights = snapshot / "pytorch_model.bin"
    if (snapshot / "model.safetensors").exists() or sha256_file(weights) != ORIGINAL_WEIGHTS_SHA256:
        raise ValueError(f"Expected the exact original {MODEL_ID} weights used in the zero-shot run")

    sources = read_model_sources(args.schema)
    report_path = args.data_dir / "report.json"
    report = read_json(report_path)
    if (report["schema_sha256"] != model_source_hash(sources) or report["revision"] != MODEL_REVISION
            or report["config_sha256"] != CONFIG_SHA256 or report["gliner_version"] not in GLINER_ARTIFACT_VERSIONS):
        raise ValueError("The preparation report does not match the current schema or the original checkpoint")
    frames, _, _ = read_schema_details(args.schema, sources=sources)
    slots = {slot.entity.name: slot for frame in frames for slot in frame.slots}
    if args.mode == "intents":
        part = report["intents"]
        if not part:
            raise ValueError("The preparation does not contain an intent dataset")
        intent_mode = part.get("label_mode", "description")
        label_map = intent_labels(frames, intent_mode)
        if part.get("labels", label_map) != label_map:
            raise ValueError("The prepared intent labels are different from the source model")
        labels = {label: name for name, label in label_map.items()}
        dataset_path = args.data_dir / "intents.json"
    else:
        if report.get("slot_label_mode") != "entity_name":
            raise ValueError("Regenerate the Span dataset with Entity.name labels before slot training")
        labels = {name: name for name in report["target_entities"]}
        if missing := labels.keys() - slots.keys():
            raise ValueError(f"The prepared slot labels are absent from the schema: {sorted(missing)}")
        part = report["spans"][args.span_source]
        dataset_path = args.data_dir / f"span_{args.span_source}.json"
    if not labels:
        raise ValueError("No compatible labels in the prepared dataset")
    tests, test_inputs = _holdouts(args.holdout)
    if not {item["sha256"] for item in report["independent_tests"]} <= {item["sha256"] for item in test_inputs}:
        raise ValueError("Supply all independent test files listed in the preparation report as --holdout")
    examples = prepare_examples(read_json(dataset_path), part["records"], splitter, labels, limits, args.mode,
                                categories={frame.category.name for frame in frames})
    split = read_json(args.validation_split)["validation_queries"] if args.validation_split else None
    train_rows, val_rows = split_examples(examples, split, tests, args.seed, args.mode)
    if args.validate_only:
        print(f"{args.mode}: {len(train_rows)} train / {len(val_rows)} validation", flush=True)
        return
    split_record = {
        "seed": args.seed, "fixed": split is not None, "train_rows": len(train_rows), "validation_rows": len(val_rows),
        "train_queries": sorted({row["key"] for row in train_rows}),
        "validation_queries": sorted({row["key"] for row in val_rows}),
        "validation_categories": dict(Counter(row["category"] for row in val_rows)),
    }

    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "split.json", split_record)
    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    progress(args, phase="loading", **{k: split_record[k] for k in ("train_rows", "validation_rows")})
    model = GLiNER.from_pretrained(str(snapshot), local_files_only=True).to(args.device)
    from infrastructure.training_device import log_training_device
    log_training_device(torch.device(args.device), model.device)
    if args.mode == "slots":
        model.config.slot_label_mode = report["slot_label_mode"]
    else:
        model.config.intent_label_mode = intent_mode
    loaded = perf_counter()
    print(f"{args.mode}: {len(train_rows)} train / {len(val_rows)} validation, {model.device}", flush=True)
    history, best_epoch, trainable = optimize(model, train_rows, val_rows, labels, slots, args)
    optimized = perf_counter()
    progress(args, phase="saving", best_epoch=best_epoch)
    model.save_pretrained(output / "model", safe_serialization=True)
    saved = perf_counter()
    parameters = {key: value for key, value in vars(args).items()
                  if not isinstance(value, Path) and key != "holdout"}
    write_json(output / "run.json", {
        "mode": args.mode, "smoke": args.smoke, "model_id": MODEL_ID, "revision": MODEL_REVISION,
        "base_weights_sha256": ORIGINAL_WEIGHTS_SHA256, "dataset": str(dataset_path),
        "dataset_sha256": sha256_file(dataset_path), "holdouts": test_inputs,
        "gliner": version("gliner"), "torch": torch.__version__, "transformers": version("transformers"),
        "device": str(model.device), "parameters": parameters | {"trainable_parameters": trainable},
        "criterion": "intent_macro_f1" if args.mode == "intents" else "exact_span_micro_f1",
        "threshold": 0.0 if args.mode == "intents" else 0.45, "best_epoch": best_epoch, "history": history,
        "wall_seconds": saved - started, "loading_seconds": loaded - started,
        "optimization_seconds": optimized - loaded, "saving_seconds": saved - optimized,
        **({"slot_label_mode": model.config.slot_label_mode} if args.mode == "slots" else {}),
        **({"intent_label_mode": intent_mode, "intent_labels": label_map} if args.mode == "intents"
           else {"entity_labels": list(labels)}),
        **memory_usage(),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("intents", "slots"), required=True)
    parser.add_argument("--snapshot", type=Path, default=ROOT / "models/base" / MODEL_ID)
    for name in ("schema", "data-dir", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--span-source", choices=("reviewed", "automatic"), default="reviewed")
    parser.add_argument("--validation-split", type=Path)
    parser.add_argument("--holdout", type=Path, action="append", default=[])
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--smoke", action="store_true", help="One optimizer update and one validation example")
    parser.add_argument("--web-progress", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--validate-only", action="store_true", help="Validate the input and split without training")
    for name, default in (("epochs", 5), ("micro-batch", 1), ("accumulation", 8), ("encoder-layers", 4),
                          ("patience", 2), ("threads", 3), ("seed", 42)):
        parser.add_argument(f"--{name}", type=int, default=default)
    for name, default in (("encoder-lr", 5e-6), ("head-lr", 7e-6), ("weight-decay", 0.01), ("warmup", 0.1)):
        parser.add_argument(f"--{name}", type=float, default=default)
    args = parser.parse_args()
    if (min(args.epochs, args.micro_batch, args.accumulation, args.patience, args.threads) < 1
            or not all(math.isfinite(value) for value in (args.encoder_lr, args.head_lr, args.weight_decay, args.warmup))
            or min(args.encoder_layers, args.seed, args.weight_decay) < 0
            or min(args.encoder_lr, args.head_lr) <= 0 or not 0 <= args.warmup < 1):
        parser.error("Invalid training parameters")
    if args.smoke and args.device == "cpu" and args.micro_batch * args.accumulation != 1:
        parser.error("For a short CPU smoke use --micro-batch 1 --accumulation 1")
    train(args)


if __name__ == "__main__":
    main()
