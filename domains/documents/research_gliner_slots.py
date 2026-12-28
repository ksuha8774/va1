"""Sweep the slot threshold on the 72 saved validation phrases."""
from time import perf_counter
from unittest.mock import patch

import torch

from infrastructure.ml.transformers_adapters import GLiNERSlotExtractor
from .evaluate_gliner import micros, spans
from .gliner_validation import checkpoints, load_model, study_args, validation_cases, write_report
from .research_data import NER_ENTITIES


THRESHOLDS = tuple(value / 100 for value in range(10, 91, 5))
MODES = ("all_five", "gold_frame")


@torch.inference_mode()
def decode_grid(adapter, cases, slots):
    model = adapter.model
    flat_ner = adapter.slot_label_mode == "instructions"
    results = {threshold: [] for threshold in THRESHOLDS}
    for row in cases:
        text = row["text"]
        predictions = {threshold: [] for threshold in THRESHOLDS}
        for name, slot in slots.items():
            labels = adapter.labels_for(slot)
            if not labels:
                continue
            inputs, batch = model.prepare_model_inputs([text], labels)
            # Use the installed decoder for each cutoff. The returned mean score
            # alone cannot reproduce its start/end/inside and overlap decisions.
            logits = model.model(**inputs)[0].cpu()
            starts = batch["all_start_token_idx_to_text_idx"][0]
            ends = batch["all_end_token_idx_to_text_idx"][0]
            for threshold in THRESHOLDS:
                decoded, = model.decoder.decode(batch["tokens"], batch["id_to_classes"], logits,
                                               flat_ner=flat_ner, multi_label=False, threshold=threshold)
                for first, last, _, score in decoded:
                    start, end = starts[first], ends[last]
                    predictions[threshold].append({"entity": name, "start": start, "end": end,
                                                   "raw_text": text[start:end], "score": score})
        for threshold, found in predictions.items():
            results[threshold].append(row | {"predicted": found})
    return results


def threshold_metrics(results):
    metric_grid = {mode: [] for mode in MODES}
    for threshold, rows in results.items():
        for mode in MODES:
            scoped = [row | {"predicted": [span for span in row["predicted"]
                                           if mode == "all_five" or span["entity"] in row["gold_targets"]]}
                      for row in rows]
            by_type = {}
            for name in NER_ENTITIES:
                subset = scoped if mode == "all_five" else [row for row in scoped if name in row["gold_targets"]]
                by_type[name] = micros(subset, {name}) | {"queries": len(subset)}
            outside = sum(span["entity"] not in row["gold_targets"] for row in scoped for span in row["predicted"])
            metric_grid[mode].append({"threshold": threshold, "overall": micros(scoped, set(NER_ENTITIES)),
                                      "by_entity": by_type, "outside_gold_frame_fp": outside})
    return metric_grid


def best_at(grid):
    peak = max(row["overall"]["f1"] for row in grid)
    tied = [row for row in grid if row["overall"]["f1"] == peak]
    best = max(tied, key=lambda row: (row["overall"]["exact_match_count"], row["threshold"]))
    return best | {"f1_ties": [row["threshold"] for row in tied]}


@torch.inference_mode()
def verify_adapter(model, slots, grid, thresholds):
    checks = {}
    with patch("gliner.GLiNER.from_pretrained", return_value=model):
        for threshold in sorted(thresholds):
            adapter = GLiNERSlotExtractor(threshold=threshold)
            rows = grid[threshold]
            for row in rows:
                actual = [{"entity": name, "start": span.start, "end": span.end}
                          for name, slot in slots.items() for span in adapter.extract(row["text"], slot)]
                if spans(actual) != spans(row["predicted"]):
                    raise ValueError(f"Cached decoding differs from the original adapter at {threshold}: {row['text']}")
            checks[str(threshold)] = len(rows) * len(slots)
    return checks


def main():
    args = study_args(__doc__)
    frames, cases = validation_cases(args.fine_tuning)
    slots = {slot.entity.name: slot for frame in frames.values() for slot in frame.slots
             if slot.entity.name in NER_ENTITIES}
    study = {"queries": len(cases), "gold_spans": sum(len(row["expected"]) for row in cases),
             "thresholds": THRESHOLDS, "device": args.device,
             "tie_break": "higher exact-match count, then higher threshold",
             "per_entity_scope": {"all_five": "all queries", "gold_frame": "queries with this slot in the gold frame"},
             "checkpoints": {}}
    for mode, path in checkpoints(args, "slots").items():
        start = perf_counter()
        model = load_model(path, args.device)
        with patch("gliner.GLiNER.from_pretrained", return_value=model):
            adapter = GLiNERSlotExtractor()
        grid = decode_grid(adapter, cases, slots)
        metrics = threshold_metrics(grid)
        best = {scope: best_at(curve) for scope, curve in metrics.items()}
        selected = {0.45, *(row["threshold"] for row in best.values())}
        verified = verify_adapter(model, slots, grid, selected)
        study["checkpoints"][mode] = {
            "path": str(path), "grid": metrics, "best": best, "adapter_verification_calls": verified,
            "predictions_at_reported_thresholds": {str(threshold): grid[threshold] for threshold in sorted(selected)},
        }
        print(mode, {scope: (row["threshold"], round(row["overall"]["f1"], 6))
                     for scope, row in best.items()}, f"{perf_counter() - start:.1f} s", flush=True)
        del adapter, model
    write_report(args.output, study)


if __name__ == "__main__":
    main()
