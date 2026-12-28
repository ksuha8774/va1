"""Use local classification examples without changing the source information model."""
from collections import defaultdict
from hashlib import sha256
import json

from application.prepare_classification import PrepareFrameClassificationUseCase
from framework_domain.training_model import InformationModel


EXAMPLE_MODES = ("additional_only", "combined")


def prepare_examples(frames, examples, mode, holdout_keys=()):
    """Return a working copy and an audit. Each example is an internal (text, category) pair."""
    if mode not in EXAMPLE_MODES:
        raise ValueError("Выберите отдельный или объединённый обучающий набор")
    model = InformationModel.from_schema(frames)
    categories = {frame.category.name: frame.category for frame in model.frames}
    phrase_key = PrepareFrameClassificationUseCase.phrase_key
    known, proposed = defaultdict(set), defaultdict(set)
    for frame in model.frames:
        for text in frame.category.phrases:
            known[phrase_key(text)].add(frame.category.name)
    examples = list(examples)
    for text, category in examples:
        if isinstance(text, str) and text.strip() and isinstance(category, str) and category in categories:
            proposed[phrase_key(text)].add(category)
    holdout_keys = set(holdout_keys)
    removed_base = 0
    for category in categories.values():
        if mode == "additional_only":
            category.phrases.clear()
        else:
            retained = [text for text in category.phrases if phrase_key(text) not in holdout_keys]
            removed_base += len(category.phrases) - len(retained)
            category.phrases[:] = retained

    accepted, rejected, seen = [], [], set()
    for index, (text, category) in enumerate(examples):
        key = phrase_key(text) if isinstance(text, str) else ""
        if not key:
            reason = "empty_text"
        elif not isinstance(category, str) or category not in categories:
            reason = "unknown_category"
        elif key in holdout_keys:
            reason = "independent_test"
        elif len(known[key] | proposed[key]) > 1:
            reason = "conflicting_labels"
        elif known[key] or key in seen:
            reason = "duplicate"
        else:
            seen.add(key)
            categories[category].phrases.append(text.strip())
            accepted.append(index)
            continue
        rejected.append({"index": index, "reason": reason})
    return model.frames, {"mode": mode, "accepted": accepted, "rejected": rejected,
                          "base_holdout_excluded": removed_base}


def load_examples(path):
    """Read the workspace's internal snapshot, in its existing BERT row representation."""
    raw = path.read_bytes()
    rows = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(rows, list) or any(not isinstance(row, dict) or set(row) != {"text", "class"} for row in rows):
        raise ValueError("Внутренний снимок примеров должен содержать записи text/class")
    return [(row["text"], row["class"]) for row in rows], sha256(raw).hexdigest()


def save_audit(folder, audit):
    (folder / "additional_examples_report.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
