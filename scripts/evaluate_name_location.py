"""Compare original NER spans with name disambiguation, using local weights.

Run from va1:
  python scripts/evaluate_name_location.py --output runs/name_location_evaluation.json
The classifier is deliberately excluded so this measures entity extraction only.
"""
import argparse
import json
import os
from pathlib import Path
from hashlib import sha256
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


CASES = [
    ("байкальская нерпа", []),
    ("Покажи байкальскую нерпу", []),
    ("Расскажи о байкальской нерпе", []),
    ("Где встречается байкальская нерпа?", []),
    ("Расскажи про байкальского омуля", []),
    ("Покажи фиалку иркутскую", []),
    ("Что известно о шлемнике байкальском?", []),
    ("Покажи незабудку байкальскую", []),
    ("Где встречается байкальская нерпа рядом с Иркутском?", ["Иркутском"]),
    ("Байкальская нерпа у Байкальска", ["Байкальска"]),
    ("Покажи байкальскую нерпу возле Байкальска", ["Байкальска"]),
    ("Покажи байкальского омуля около Северобайкальска", ["Северобайкальска"]),
    ("Покажи фиалку иркутскую около Братска", ["Братска"]),
    ("Покажи шлемник байкальский в Иркутске", ["Иркутске"]),
    ("Найди байкальскую нерпу на Байкале", ["Байкале"]),
    ("Какие животные встречаются в Байкальске?", ["Байкальске"]),
    ("Какие растения встречаются в Иркутске?", ["Иркутске"]),
    ("Какие растения на Ольхоне?", ["Ольхоне"]),
    ("Какие животные возле Листвянки?", ["Листвянки"]),
    ("Какие растения есть в Северобайкальске?", ["Северобайкальске"]),
]


def gold_spans(record, slot):
    from framework_domain.bio_conversion import from_bio

    phrase = from_bio(record, {slot.entity.name: slot.entity})
    return [phrase.text[value.start:value.end] for value in phrase.mentions]


def compare(adapter, slot_description, cases, policy):
    """Use the same weights for both paths; compare complete source spans."""
    from infrastructure.extractors import SmartEntityExtractor

    # Precompute the real model predictions in batches. Reuse them only inside
    # this evaluation, leaving extract() and its production postprocessing intact.
    texts = [text for text, _ in cases]
    model_texts = [policy.prepare_text(text) if policy.prepare_text else text for text in texts]
    inputs = list(dict.fromkeys(texts + model_texts))
    pipeline = adapter.pipe
    predictions = dict(zip(inputs, pipeline(inputs, batch_size=8)))
    adapter.pipe = predictions.__getitem__
    try:
        extractor = SmartEntityExtractor(adapter, {slot_description.entity.name: policy})
        return compare_cached(adapter, extractor, slot_description, cases)
    finally:
        adapter.pipe = pipeline


def compare_cached(adapter, extractor, slot_description, cases):
    rows = []
    for text, expected in cases:
        name = slot_description.entity.name
        original = [text[item["start"]:item["end"]] for item in adapter.pipe(text)
                    if item["entity_group"] == name or item["entity_group"].startswith(name + "_")]
        fixed, _ = extractor._ner_with_source(text, slot_description, extractor.policies[name])
        corrected = [slot.raw_text for slot in fixed]
        expected_key = sorted(value.casefold() for value in expected)
        rows.append({
            "text": text,
            "expected": expected,
            "original_ner": original,
            "fixed_ner": corrected,
            "fixed_values": [slot.text_value for slot in fixed],
            "original_exact": sorted(v.casefold() for v in original) == expected_key,
            "fixed_exact": sorted(v.casefold() for v in corrected) == expected_key,
        })
    return {
        "total": len(rows),
        "original_exact": sum(row["original_exact"] for row in rows),
        "fixed_exact": sum(row["fixed_exact"] for row in rows),
        "regressions": [row for row in rows if row["original_exact"] and not row["fixed_exact"]],
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skip-object-holdout", action="store_true")
    parser.add_argument("--location-holdout", type=Path)
    parser.add_argument("--object-holdout", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Файл отчёта уже существует, выберите новый путь")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from infrastructure.extractors import ExtractionPolicy
    from infrastructure.ml.transformers_adapters import BertNerSlotExtractor
    from scripts.ner_evaluation_inputs import NerEvaluationInputs

    torch.set_num_threads(2)
    try:
        inputs = NerEvaluationInputs(PROJECT_ROOT)
        report = {"domain": inputs.profile.id,
                  "scope": "Raw NER vs active domain NER policy; no classifier"}
        tasks = [("LOCATION", "location_holdout", args.location_holdout)]
        if not args.skip_object_holdout:
            tasks.append(("OBJECT_NAME", "object_holdout", args.object_holdout))
        for task, key, holdout in tasks:
            path, slot, provenance = inputs.model(task)
            rows, dataset = inputs.holdout(task, slot, path, holdout)
            print(f"{task} · запуск {provenance['run_id'] or 'CURRENT_MODELS'} · {path}", flush=True)
            if provenance["warning"]:
                print(provenance["warning"], flush=True)
            print(f"Набор {dataset['path']} · {dataset['records']} записей · SHA-256 {dataset['sha256']}")
            policy = (inputs.analysis.settings.EXTRACTION_POLICIES or {}).get(task, ExtractionPolicy())
            adapter = BertNerSlotExtractor(str(path))
            report[key] = compare(adapter, slot, [(row["text"], gold_spans(row, slot)) for row in rows], policy)
            report[key].update(model=provenance, dataset=dataset)
            if task == "LOCATION" and inputs.profile.id == "project" and policy.prepare_text:
                report["location_regressions"] = compare(adapter, slot, CASES, policy)
                report["location_regressions"].update(model=provenance,
                                                       dataset={"source": "built-in targeted examples",
                                                                "records": len(CASES),
                                                                "sha256": sha256(json.dumps(CASES, ensure_ascii=False)
                                                                                 .encode("utf-8")).hexdigest()})
            del adapter
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"Ошибка оценки NER: {exc}\n")

    for key, result in report.items():
        if isinstance(result, dict):
            print(f"{key}: original={result['original_exact']}/{result['total']}; "
                  f"fixed={result['fixed_exact']}/{result['total']}; "
                  f"regressions={len(result['regressions'])}", flush=True)
            for row in result["rows"]:
                if not row["fixed_exact"]:
                    print("  Remaining error:", row["text"], "->", row["fixed_ner"], flush=True)
    if args.output:
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2)
        print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
