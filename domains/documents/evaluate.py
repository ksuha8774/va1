"""Четыре эксперимента для «Документов» на независимом тестовом наборе."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

from rapidfuzz.fuzz import partial_ratio

from application.slot_rules import apply_frame_rules
from infrastructure.domain_profiles import DomainRegistry, SLOT_RANKING_TASK
from infrastructure.extractors import ExtractionPolicy, SmartEntityExtractor
from infrastructure.model_metadata import compatible_model
from scripts.evaluate_joint_cross_encoder import load_pair_scorer
from scripts.prepare_joint_cross_encoder import slot_candidate

from .research_data import (GOLD, ROOT, SCHEMA, SUITES, load_gold, phrase_key, reviewed_frames,
                            slot_names, training_values, validate_corpora, write_json)
from .research_data import NER_ENTITIES


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def span_record(slot):
    return {"entity": slot.description.entity.name, "raw_text": slot.raw_text,
            "value": slot.text_value, "start": slot.start, "end": slot.end}


def numeric_gold(row):
    return [span for span in row["spans"] if span["entity"] in NER_ENTITIES]


def alternative_text(row, test_values, training_keys):
    """Заменяем один числовой фрагмент, сохраняя его формат и условие."""
    for span in numeric_gold(row):
        value = span["raw_text"]
        if not any(char.isdecimal() for char in value):
            continue
        shape = re.sub(r"\d+", "#", value)
        for other in sorted(test_values[span["entity"]] - {value}):
            if re.sub(r"\d+", "#", other) != shape:
                continue
            changed = row["text"][:span["start"]] + other + row["text"][span["end"]:]
            if phrase_key(changed) not in training_keys:
                return changed


def evaluate_intents(rows, frames, predictors):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    values = {name: set() for name in NER_ENTITIES}
    for row in rows:
        for span in numeric_gold(row):
            values[span["entity"]].add(span["raw_text"])
    train_keys = {phrase_key(text) for frame in frames.values() for text in frame.category.phrases}
    labels = sorted(frames)
    output = {}
    for name, classifier in predictors.items():
        examples = []
        for row in rows:
            predicted, _ = classifier.classify(row["text"])
            changed = alternative_text(row, values, train_keys)
            alternate, _ = classifier.classify(changed) if changed else (None, None)
            examples.append({"id": row["id"], "frame": row["frame"], "suite": row["suite"],
                             "prediction": predicted, "replacement": changed, "after_replacement": alternate})

        def metrics(items):
            expected = [item["frame"] for item in items]
            predicted = [item["prediction"] for item in items]
            replacements = [item for item in items if item["replacement"] is not None]
            unchanged_correct = sum(item["prediction"] == item["frame"] == item["after_replacement"]
                                    for item in replacements)
            return {"accuracy": accuracy_score(expected, predicted),
                    "macro_f1": f1_score(expected, predicted, labels=labels, average="macro", zero_division=0),
                    "confusion_matrix": confusion_matrix(expected, predicted, labels=labels).tolist(),
                    "replacement_total": len(replacements), "replacement_correct": unchanged_correct,
                    "correct_invariance": ratio(unchanged_correct, len(replacements))}

        output[name] = {"labels": labels, "overall": metrics(examples),
                        "by_suite": {suite: metrics([item for item in examples if item["suite"] == suite])
                                     for suite in SUITES}, "examples": examples}
    return output


def run_extractors(rows, frames, extractor):
    descriptions = {slot.entity.name: slot for frame in frames.values() for slot in frame.slots}
    output = {}
    for row in rows:
        query, frame = row["text"], frames[row["frame"]]
        # Проверяем ошибочные типы и вне известного фрейма, но для основного
        # сравнения пропускаем результат через штатные правила этого фрейма.
        values = [value for name in NER_ENTITIES for value in extractor(query, descriptions[name])]
        scoped = apply_frame_rules(frame, values, text=query, add_fixed=False)
        output[row["id"]] = ([span_record(slot) for slot in scoped], [span_record(slot) for slot in values])
    return output


def value_rank(catalog, source_values, query, limit):
    ordered = sorted(catalog, key=lambda value: (
        not re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", query, flags=re.IGNORECASE),
        -partial_ratio(value.casefold(), query.casefold()),
        value,
    ))
    return list(dict.fromkeys([*source_values, *ordered]))[:limit]


def rank_values(rows, frames, catalog, regex_outputs, score, limit, include_regex):
    jobs, pairs = [], []
    for row in rows:
        allowed = slot_names(frames[row["frame"]])
        expected = {span["entity"]: span["value"] for span in numeric_gold(row)}
        raw_regex = regex_outputs[row["id"]][1]
        for name in NER_ENTITIES:
            dynamic = [span["value"] for span in raw_regex if span["entity"] == name] if include_regex else []
            candidates = value_rank(catalog[name], dynamic, row["text"], limit)
            jobs.append((row["id"], name, expected.get(name), name in allowed, candidates))
            pairs.extend({"query": row["text"], "candidate": slot_candidate(name, value)}
                         for value in [*candidates, None])
    scores = list(score(pairs))
    if len(scores) != len(pairs):
        raise ValueError("Ранжировщик должен вернуть одну оценку на каждую пару")
    scores = iter(scores)
    by_id = {}
    for row_id, name, expected, active, candidates in jobs:
        ranked = [value for _, value in sorted(
            ((next(scores), value) for value in [*candidates, None]), key=lambda item: -item[0])]
        position = ranked.index(expected) + 1 if expected in ranked else None
        by_id.setdefault(row_id, []).append({"entity": name, "expected": expected, "in_frame": active,
                                             "candidates": candidates, "prediction": ranked[0],
                                             "expected_rank": position})
    return by_id


def extraction_metrics(examples, names, coordinates):
    tp = fp = fn = valid = totals = correct = present = present_correct = 0
    spans_with_correct_value = coordinate_hits = 0
    for item in examples:
        expected = {s["entity"]: s for s in item["expected"] if s["entity"] in names}
        predicted = {s["entity"]: s for s in item["predicted"] if s["entity"] in names}
        for name in set(item["targets"]) & names:
            gold, result = expected.get(name, {}), predicted.get(name, {})
            value_correct = gold.get("value") == result.get("value")
            totals += 1
            correct += value_correct
            present += bool(gold)
            present_correct += bool(gold and value_correct)
            if coordinates:
                match = (bool(gold and result) and
                         (gold["start"], gold["end"]) == (result["start"], result["end"]))
                tp += match
                fn += bool(gold and not match)
                fp += bool(result and not match)
                valid += bool(gold)
                spans_with_correct_value += bool(gold and result and value_correct)
                coordinate_hits += match and value_correct
    result = {"total_slots": totals, "value_accuracy": ratio(correct, totals),
              "present_slots": present, "present_value_accuracy": ratio(present_correct, present)}
    if coordinates:
        result.update(precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                      f1=ratio(2 * tp, 2 * tp + fp + fn),
                      exact_coordinates=ratio(tp, valid),
                      exact_coordinates_given_correct_value=ratio(coordinate_hits, spans_with_correct_value),
                      true_positive=tp, false_positive=fp, false_negative=fn)
    return result


def ranking_metrics(rows, limit):
    present = [row for row in rows if row["expected"] is not None]
    found = [row for row in present if row["expected_rank"] is not None]
    missing = [row for row in present if row["expected_rank"] is None]
    empty = [row for row in rows if row["expected"] is None]
    return {"k": limit, "expected_present": len(present), "with_candidate": len(found),
            "without_candidate": len(missing), "expected_absent": len(empty),
            "recall_at_k": ratio(len(found), len(present)),
            "top1_given_candidate": ratio(sum(row["expected_rank"] == 1 for row in found), len(found)),
            "mrr_given_candidate": ratio(sum(1 / row["expected_rank"] for row in found), len(found)),
            "end_to_end_accuracy": ratio(sum(row["expected"] == row["prediction"] for row in rows), len(rows)),
            "declined_when_candidate_missing": ratio(sum(row["prediction"] is None for row in missing), len(missing)),
            "declined_when_no_gold": ratio(sum(row["prediction"] is None for row in empty), len(empty))}


def type_errors(examples, coordinates):
    confusion = Counter()
    for item in examples:
        for guess in item["probe"]:
            if coordinates:
                alternatives = [span for span in item["expected"] if guess["start"] is not None
                                and guess["end"] is not None and guess["start"] < span["end"]
                                and span["start"] < guess["end"]]
            else:
                fragment = re.escape(guess["value"])
                alternatives = [span for span in item["expected"]
                                if re.search(r"(?<!\w)" + fragment + r"(?!\w)", span["value"], re.IGNORECASE)]
            if not any(span["entity"] == guess["entity"] for span in alternatives):
                confusion.update((span["entity"], guess["entity"]) for span in alternatives)
    return [{"gold_type": gold, "predicted_type": predicted, "count": count}
            for (gold, predicted), count in sorted(confusion.items())]


def summarize_method(rows, frames, extracted, ranked=None, limit=None):
    examples = []
    for row in rows:
        name = row["id"]
        scoped, probe = extracted[name] if extracted is not None else ([], [])
        ranking = ranked[name] if ranked is not None else []
        if ranked is not None:
            for candidate in ranking:
                if candidate["prediction"] is not None:
                    guess = {"entity": candidate["entity"], "value": candidate["prediction"]}
                    probe.append(guess)
                    if candidate["in_frame"]:
                        scoped.append(guess)
        examples.append({"id": name, "frame": row["frame"], "suite": row["suite"], "text": row["text"],
                         "expected": numeric_gold(row), "predicted": scoped, "probe": probe, "ranking": ranking,
                         "targets": sorted(set(NER_ENTITIES) & slot_names(frames[row["frame"]]))})
    coordinate_output = ranked is None

    def summarize(items):
        names = set(NER_ENTITIES)
        result = extraction_metrics(items, names, coordinate_output)
        result["by_entity"] = {name: extraction_metrics(items, {name}, coordinate_output)
                               for name in NER_ENTITIES}
        if ranked is not None:
            result["ranking"] = ranking_metrics(
                [row for item in items for row in item["ranking"] if row["in_frame"]], limit)
        return result

    roles = {name: sum(any(span["entity"] == name and re.search(r"(?<!\d)10(?!\d)", span["value"])
                           for span in item["expected"]) for item in examples) for name in NER_ENTITIES}
    same_number = [item for item in examples if any(re.search(r"(?<!\d)10(?!\d)", span["value"])
                                                   for span in item["expected"])]
    multiple = [item for item in examples if len(item["expected"]) > 1]
    return {"overall": summarize(examples),
            "by_suite": {suite: summarize([item for item in examples if item["suite"] == suite])
                         for suite in SUITES},
            "numeric_roles": {"number_10_by_gold_role": roles,
                              "number_10_metrics": summarize(same_number),
                              "multiple_values_metrics": summarize(multiple),
                              "wrong_type_overlaps": type_errors(examples, coordinate_output)},
            "examples": examples}


def evaluate(rows, frames, predictors=None, ner=None, ranker=None, limit=5):
    regex = SmartEntityExtractor(None, {name: ExtractionPolicy(sources=("regex",)) for name in NER_ENTITIES})
    regex_outputs = run_extractors(rows, frames, regex)
    extraction = {"regex": summarize_method(rows, frames, regex_outputs)}
    if ner is not None:
        extraction["ner"] = summarize_method(rows, frames, run_extractors(rows, frames, ner))
    if ranker is not None:
        catalog = training_values(frames)
        for source in ("catalog", "regex_and_catalog"):
            ranked = rank_values(rows, frames, catalog, regex_outputs, ranker, limit,
                                 include_regex=(source == "regex_and_catalog"))
            extraction["cross_encoder_" + source] = summarize_method(rows, frames, None, ranked, limit)
    return {"intents": evaluate_intents(rows, frames, predictors) if predictors else {},
            "extraction": extraction}


def parse_ner_paths(items, published):
    paths = {name: path for name, path in published.items() if name in NER_ENTITIES}
    for item in items:
        name, sep, path = item.partition("=")
        if not sep or name not in NER_ENTITIES or not path:
            raise ValueError(f"Укажите NER как СУЩНОСТЬ=ПУТЬ: {item}")
        paths[name] = Path(path).resolve()
    return paths


def configured_models(args, frames):
    from infrastructure.ml.cross_encoder_classifier import CrossEncoderClassifier
    from infrastructure.ml.transformers_adapters import HuggingFaceClassifier, PerEntityBertExtractor

    profile = DomainRegistry(ROOT).get("documents")
    candidates = profile.model_candidates()
    published = {name: paths[0] for name, paths in candidates.items()}
    paths = {name: (path.resolve() if path else published.get(name)) for name, path in
             (("classifier", args.bert), ("cross_encoder", args.intent_ce))}
    ner_paths = parse_ner_paths(args.ner_model, published)
    missing = [name for name, path in paths.items() if path is None]
    missing.extend(name for name in NER_ENTITIES if name not in ner_paths)
    ranked_models = [args.slot_ce.resolve()] if args.slot_ce else candidates.get(SLOT_RANKING_TASK, ())
    if not ranked_models:
        missing.append("Cross-Encoder ранжирования (--slot-ce или обучение в панели)")
    if missing:
        raise ValueError("Укажите обученные веса: " + ", ".join(missing)
                         + ". Для отдельного запуска Regex используйте --regex-only.")
    descriptions = {code: frame.category.description for code, frame in frames.items()}
    for name, path in {**paths, **ner_paths}.items():
        compatible_model(name, path, descriptions, domain_id=profile.id)
    for ranker_path in ranked_models:
        try:
            if ranker_path == paths["cross_encoder"].resolve():
                raise ValueError("Для намерений и значений нужны отдельно обученные Cross-Encoder")
            compatible_model(SLOT_RANKING_TASK, ranker_path, descriptions, domain_id=profile.id)
        except (OSError, ValueError) as exc:
            ranker_error = exc
        else:
            break
    else:
        raise ValueError(f"Нет совместимых весов ранжирования: {ranker_error}") from ranker_error
    predictors = {"bert": HuggingFaceClassifier(str(paths["classifier"]), allowed_labels=list(frames)),
                  "cross_encoder": CrossEncoderClassifier(str(paths["cross_encoder"]), descriptions)}
    ner = SmartEntityExtractor(PerEntityBertExtractor(None, model_dirs=ner_paths),
                               {name: ExtractionPolicy(sources=("ner",), matching="exact") for name in NER_ENTITIES})
    provenance = {**paths, **ner_paths, "slot_cross_encoder": ranker_path}
    return predictors, ner, load_pair_scorer(ranker_path), {key: str(path) for key, path in provenance.items()}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Новый JSON-файл результатов")
    parser.add_argument("--regex-only", action="store_true", help="Проверить только Regex, без загрузки моделей")
    parser.add_argument("--bert", type=Path)
    parser.add_argument("--intent-ce", type=Path)
    parser.add_argument("--slot-ce", type=Path)
    parser.add_argument("--ner-model", action="append", default=[], metavar="СУЩНОСТЬ=ПУТЬ")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k должен быть положительным")
    if args.output.exists():
        parser.error("Файл результатов уже существует")
    if args.regex_only and (args.bert or args.intent_ce or args.slot_ce or args.ner_model):
        parser.error("--regex-only запускается без аргументов весов")
    try:
        frames, rows = reviewed_frames(), load_gold()
        validation = validate_corpora(frames, rows)
        predictors, ner, ranker, models = (None, None, None, {}) if args.regex_only else configured_models(args, frames)
        report = evaluate(rows, frames, predictors, ner, ranker, args.k)
        report["provenance"] = {"models": models, "validation": validation, "k": args.k,
                                "sha256": {path.name: sha256(path.read_bytes()).hexdigest()
                                           for path in (SCHEMA, SCHEMA.with_name("entities.py"), GOLD)}}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, report)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(args.output)


if __name__ == "__main__":
    main()
