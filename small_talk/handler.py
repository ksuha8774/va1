"""Shared local scoring and conservative routing; this module performs no domain actions."""
import json
import math
import os
import re
from threading import RLock

from infrastructure.ml.cross_encoder_classifier import CrossEncoderClassifier
from infrastructure.ml.input_validation import InputLengthError
from infrastructure.model_metadata import compatible_model, model_revision
from small_talk import LABELS

SEGMENTS = re.compile(r"[.!?,;\n]+")
SENTENCE_BOUNDARY = re.compile(r"[.!?;\n]+\s*\S")
WORDS = re.compile(r"\S+")
ROUTING_THRESHOLD = 0.976
PROFILE_FIELDS = {"name", "developers", "capabilities", "help_text"}
MODEL_MISSING = "Модель Small Talk ещё не обучена."


class MissingModel(Exception):
    pass


def assistant_profile(domain):
    source = domain.schema.with_name("assistant.json")
    details = json.loads(source.read_text(encoding="utf-8-sig")) if source.is_file() else {}
    if not isinstance(details, dict) or any(key not in PROFILE_FIELDS or not isinstance(value, str)
                                            for key, value in details.items()):
        raise ValueError("assistant.json должен содержать текстовые настройки помощника")
    return {key: value.strip() for key, value in details.items() if value.strip()}


def response(category, profile):
    name = profile.get("name")
    developers = profile.get("developers")
    answers = {
        "GREETING": "Здравствуйте! Чем могу помочь?",
        "FAREWELL": "До свидания!",
        "GRATITUDE": "Пожалуйста!",
        "IDENTITY": f"Я — {name}." if name else "Я виртуальный помощник.",
        "CAPABILITIES": profile.get("capabilities", "Расскажите, что вам нужно, и я подскажу, могу ли помочь."),
        "CREATOR": f"Меня разработали {developers}." if developers else "У меня нет сведений о разработчиках.",
        "WELLBEING": "Я на связи и готов помочь.",
        "GENERAL_HELP": profile.get("help_text", "Напишите, что хотите узнать или сделать, обычными словами."),
        "COMPLIMENT": "Спасибо за добрые слова!",
        "COMPLAINT": "Уточните, пожалуйста, что именно не получилось.",
    }
    return answers[category]


def thresholds(*, combined=False):
    default = ROUTING_THRESHOLD if combined else 0.80
    return float(os.getenv("SMALL_TALK_THRESHOLD", str(default))), float(os.getenv("SMALL_TALK_MARGIN", "0.12"))


def decision_for(scores, threshold, margin):
    if not 0 <= threshold <= 1 or not 0 <= margin <= 1:
        raise ValueError("Порог и отступ Small Talk должны быть в диапазоне от 0 до 1")
    if set(scores) != LABELS.keys() or any(not math.isfinite(value) or not 0 <= value <= 1
                                           for value in scores.values()):
        raise ValueError("Ожидаются оценки релевантности десяти категорий от 0 до 1")
    ranking = sorted(scores.items(), key=lambda row: (-row[1], row[0]))
    best, relevance = ranking[0]
    gap = relevance - ranking[1][1]
    reason = ("below_threshold" if relevance < threshold else
              "ambiguous" if gap <= 0 or gap < margin else "accepted")
    return best, relevance, gap, reason


class SharedSmallTalkModel:
    def __init__(self, profile):
        self.profile = profile
        self._lock = RLock()
        self._version = None
        self._classifier = None
        self._checked = None

    def model_path(self):
        return self.profile.current_models().get("cross_encoder")

    def status(self):
        with self._lock:
            path = self.model_path()
            state = "unavailable"
            if path is not None:
                try:
                    descriptions = self._descriptions(path)
                    compatible_model("cross_encoder", path, descriptions, domain_id="@small-talk")
                    state = "compatible"
                    if self._checked and self._checked[0] == model_revision(path):
                        state = self._checked[1]
                except (OSError, ValueError, KeyError, TypeError):
                    state = "incompatible"
            return path, state

    @staticmethod
    def _descriptions(path):
        manifest = json.loads((path.parent / "source/manifest.json").read_bytes())
        if not isinstance(manifest, dict) or manifest.get("scope") != "small_talk":
            raise ValueError("Версия не относится к Small Talk")
        descriptions = manifest["category_descriptions"]
        if not isinstance(descriptions, dict) or descriptions.keys() != LABELS.keys() or any(
            not isinstance(text, str) or not text.strip() for text in descriptions.values()
        ):
            raise ValueError("Версия Small Talk использует несовместимые описания")
        return descriptions

    def _score(self, method, value):
        with self._lock:
            path = self.model_path()
            if path is None:
                self._version, self._classifier, self._checked = None, None, None
                raise MissingModel(MODEL_MISSING)
            version = model_revision(path)
            try:
                if version != self._version:
                    self._version, self._classifier = None, None
                    classifier = CrossEncoderClassifier(str(path), self._descriptions(path))
                    if classifier.activation != "Sigmoid":
                        raise ValueError("Для Small Talk нужны оценки Cross-Encoder с активацией sigmoid")
                    self._version, self._classifier = version, classifier
                scores = getattr(self._classifier, method)(value)
            except InputLengthError:
                raise
            except Exception:
                self._checked = version, "load_error" if getattr(self._classifier, "_model", None) is None else "processing_error"
                raise
            self._checked = version, "ready"
            return scores

    def score_all(self, text):
        return self._score("score_all", text)

    def score_many(self, texts):
        return self._score("score_many", texts)


class SmallTalkHandler:
    def __init__(self, classifier, threshold=0.80, margin=0.12):
        if not 0 <= threshold <= 1 or not 0 <= margin <= 1:
            raise ValueError("Порог и отступ Small Talk должны быть в диапазоне от 0 до 1")
        self.classifier = classifier
        self.threshold, self.margin = threshold, margin

    def analyze(self, text, profile=None, *, scores=None):
        text = text.strip()
        if not text:
            raise ValueError("Введите текст запроса")
        result = {"is_small_talk": False, "category": None, "category_label": None,
                  "candidate_category": None, "relevance": None, "margin": None,
                  "scores": {}, "decision": None, "answer": None, "message": None}
        try:
            if scores is None:
                scores = self.classifier.score_all(text)
            best, relevance, gap, reason = decision_for(scores, self.threshold, self.margin)
        except MissingModel:
            return result | {"decision": "model_missing", "message": MODEL_MISSING}
        except InputLengthError as exc:
            return result | {"decision": "input_too_long", "message": str(exc)}
        except Exception:
            return result | {"decision": "model_unavailable", "message": "Модель Small Talk недоступна."}
        result.update(candidate_category=best, relevance=relevance, margin=gap, scores=scores, decision=reason)
        if reason == "accepted":
            result.update(is_small_talk=True, category=best, category_label=LABELS[best],
                          answer=response(best, profile or {}))
        return result

    def route(self, text, profile=None, *, dialog_active=False, expected_reply=None):
        """Pick a route without consuming the query or touching a dialog's state."""
        if dialog_active or expected_reply:
            return {"route": "domain", "reason": "active_dialog", "small_talk": None}
        result = self.analyze(text, profile)
        if result["decision"] in {"model_missing", "model_unavailable"}:
            return {"route": "domain", "reason": result["decision"], "small_talk": result}
        text = text.strip()
        segments = [part.strip() for part in SEGMENTS.split(text) if part.strip()]
        if len(segments) > 6:
            return {"route": "domain", "reason": "multiple_segments", "small_talk": result}
        if not result["is_small_talk"]:
            return {"route": "domain", "reason": result["decision"], "small_talk": result}

        fragments = {}
        words = list(WORDS.finditer(text))
        cuts = sorted({cut for size in (1, 2, 3) for cut in (size, len(words) - size)
                       if 0 < cut < len(words)})
        edges = [(cut, text[:words[cut].start()].rstrip(), text[words[cut].start():]) for cut in cuts]
        if callable(getattr(type(self.classifier), "score_many", None)):
            pieces = dict.fromkeys([*(segments if len(segments) > 1 else []),
                                   *(piece for _, left, right in edges for piece in (left, right))])
            if pieces:
                try:
                    for part, scores in zip(pieces, self.classifier.score_many(list(pieces)), strict=True):
                        fragments[part] = self.analyze(part, scores=scores)
                except Exception:
                    result = result | {"decision": "model_unavailable", "message": "Модель Small Talk недоступна."}
                    return {"route": "domain", "reason": "model_unavailable", "small_talk": result}

        def fragment(part):
            if part not in fragments:
                fragments[part] = self.analyze(part)
            return fragments[part]

        if len(segments) > 1:
            decisions = [fragment(part) for part in segments]
            accepted = {part["category"] for part in decisions if part["is_small_talk"]}
            rejected = any(not part["is_small_talk"] for part in decisions)
            if any(not part["scores"] for part in decisions):
                return {"route": "domain", "reason": "model_unavailable", "small_talk": result}
            if rejected or accepted != {result["category"]}:
                # Commas can join parts of one utterance. Independent sentences
                # require agreement, even when the complete text scores highly.
                separates_turns = SENTENCE_BOUNDARY.search(text) or any(
                    part["relevance"] - result["relevance"] > 0.02
                    and decision_for(part["scores"], 0.80, 0.12)[3] == "accepted"
                    for part in decisions
                )
                if separates_turns:
                    reason = "mixed" if accepted and rejected else "multiple_segments"
                    return {"route": "domain", "reason": reason, "small_talk": result}

        for cut, prefix, suffix in edges:
            left, right = fragment(prefix), fragment(suffix)
            if not left["scores"] or not right["scores"]:
                return {"route": "domain", "reason": "model_unavailable", "small_talk": result}
            for short, rest, short_size, rest_size in (
                (left, right, cut, len(words) - cut),
                (right, left, len(words) - cut, cut),
            ):
                if (short_size <= 3 and rest_size >= 2 and short["candidate_category"] == result["category"]
                        and short["relevance"] >= result["relevance"] - 0.01
                        and decision_for(short["scores"], 0.90, 0.12)[3] == "accepted"
                        and rest["relevance"] < 0.25):
                    return {"route": "domain", "reason": "mixed", "small_talk": result}
        return {"route": "small_talk", "reason": "accepted", "small_talk": result}
