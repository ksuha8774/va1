"""Web and CLI inference using the same domain profile as data preparation."""
from hashlib import sha256
from threading import RLock
from types import SimpleNamespace

from fastapi import HTTPException

from application.use_cases import AnalyzeTicketSchemaDrivenUseCase
from framework_domain.entity_types import SlotValue
from infrastructure import system_factory
from infrastructure.gliner_runtime import MODEL_REVISION, registered_models, runtime
from infrastructure.model_metadata import compatible_model, model_revision, read_json
from infrastructure.ml.input_validation import InputLengthError
from infrastructure.schema_repository import InMemorySchemaRepository
from infrastructure.schema_source import SCHEMA_FORMAT
from tools.data_generation.domain.gliner_data import intent_labels


MODES = {"2": ("classifier", "bert"), "ce": ("cross_encoder", "cross_encoder")}


class SchemaAnalysis:
    def __init__(self, profile):
        self.profile = profile
        self._lock = RLock()
        self._definition = None
        self._signature = None
        self._cases = {}
        self._paths = {}
        self._errors = {}
        self._warnings = {}
        self._states = {}
        self._runtime_errors = {}
        self._extractor = None

    def _model_candidates(self, settings):
        return self.profile.model_candidates(settings)

    def _snapshot(self):
        profile = self.profile
        schema_hash = profile.source_hash()
        dictionary_hash = profile.dictionary_hash()
        source_revision = schema_hash, dictionary_hash
        if self._definition is None or self._definition[0] != source_revision:
            frames, _, settings = profile.load()
            if profile.source_hash() != schema_hash or profile.dictionary_hash() != dictionary_hash:
                raise ValueError("Схема или словарь меняются. Повторите запрос.")
            files = profile.analysis_files(settings)
            self._definition = source_revision, frames, settings, files
        _, frames, settings, files = self._definition

        tasks = ("classifier", "cross_encoder", *settings["ner_entities"])
        candidates = {task: paths for task, paths in self._model_candidates(settings).items()
                      if task in tasks}
        revision = (profile.id, str(profile.schema), source_revision,
                    tuple((str(path), sha256(path.read_bytes()).hexdigest()) for path in files),
                    tuple(sorted((task, tuple(model_revision(path) for path in paths))
                                 for task, paths in candidates.items())))
        if revision == self._signature:
            return
        schema = InMemorySchemaRepository(frames)
        descriptions = {name: frame.category.description for name, frame in schema.get_schema().items()}
        policies, processor = system_factory.domain_slot_rules(frames, settings, files)
        compatible, errors, warnings = {}, {}, {}
        for task in tasks:
            rejection = None
            for path in candidates.get(task, ()):
                try:
                    compatible_model(task, path, descriptions, domain_id=profile.id)
                    warnings_for_model = self._model_warnings(task, path, schema_hash, dictionary_hash)
                except (OSError, ValueError, TypeError) as exc:
                    rejection = rejection or str(exc)
                    continue
                compatible[task] = path
                if rejection:
                    warnings_for_model.insert(0, f"Новая версия несовместима. Используется предыдущая: {rejection}")
                if warnings_for_model:
                    warnings[task] = " ".join(warnings_for_model)
                break
            else:
                errors[task] = rejection or "Нет локальных весов для выбранной области"
        self.settings = SimpleNamespace(
            CLASSIFIER_DIR=compatible.get("classifier"), FRAME_CLASSIFIER_DIR=compatible.get("cross_encoder"),
            MODELS_DIR=None, NER_MODEL_DIRS={task: path for task, path in compatible.items()
                                           if task in settings["ner_entities"]},
            EXTRACTION_POLICIES=policies, SLOT_POSTPROCESSOR=processor,
        )
        self.schema = schema
        self._paths, self._errors, self._warnings = compatible, errors, warnings
        self._cases.clear()
        self._states.clear()
        self._runtime_errors.clear()
        self._extractor = None
        self._detected = set(candidates)
        self._signature = revision

    def _model_warnings(self, task, path, schema_hash, dictionary_hash):
        run, manifest = path.parent / "run.json", path.parent / "source/manifest.json"
        metadata = read_json(manifest) if manifest.is_file() else {}
        if not isinstance(metadata, dict):
            raise ValueError(f"Некорректный манифест {manifest.name}")
        if run.is_file():
            summary = read_json(run)
            if not isinstance(summary, dict):
                raise ValueError(f"Некорректный манифест {run.name}")
            metadata.update(summary)
        source = metadata.get("source_sha256", schema_hash)
        dictionary = (None if task in {"classifier", "cross_encoder"}
                      else metadata.get("dictionary_sha256", dictionary_hash))
        if not self.profile.matches_source(source, dictionary):
            return ["Веса подготовлены по другой версии схемы или словаря. Проверьте качество."]
        return []

    def _describe(self, paths):
        return {task: path.relative_to(self.profile.root).as_posix() if path.is_relative_to(self.profile.root)
                else str(path) for task, path in paths.items()}

    def status(self):
        with self._lock:
            self._snapshot()
            states = self._model_states()
            return {
                "ready": True, "format": SCHEMA_FORMAT, "frames": list(self.schema.get_schema()),
                "domain_name": self._definition[2]["name"],
                "modes": [mode for mode, (task, _) in MODES.items() if task in self._paths],
                "analysis_available": any(task in self._paths for task, _ in MODES.values()),
                "model_loaded": any(state["loaded"] for state in states.values()),
                "model_ready": any(state["state"] == "ready" for state in states.values()),
                "model_states": states, "model_paths": self._describe(self._paths),
                "model_errors": self._errors | self._runtime_errors, "model_warnings": dict(self._warnings),
                "automatic_latest_models": True,
            }

    def _model_states(self):
        backend = getattr(self._extractor, "slot_extractor", None)
        model_states = getattr(backend, "model_states", None)
        states = self._states | (model_states if isinstance(model_states, dict) else {})
        return {
            task: {"detected": task in self._detected, "compatible": task in self._paths,
                   "loaded": state in {"loaded", "ready", "processing_error"}, "state": state}
            for task in self._paths.keys() | self._errors.keys()
            for state in [states.get(task, "compatible" if task in self._paths else "unavailable")]
        }

    def _current_extractor(self):
        if self._extractor is None:
            self._extractor = system_factory.create_slot_extractor(self.settings)
        return self._extractor

    def _case(self, mode):
        task, kind = MODES[mode]
        if task not in self._paths:
            raise HTTPException(422, f"{'BERT' if mode == '2' else 'Cross-Encoder'}: {self._errors[task]}")
        if mode not in self._cases:
            try:
                # Construct through the factory so the normal and method-aware
                # paths share exactly one lazy extractor.
                self._cases[mode] = system_factory.create_schema_analysis(
                    self.settings, self.schema, kind, self._extractor,
                )
                self._extractor = getattr(self._cases[mode], "extractor", self._extractor)
            except Exception as exc:
                self._states[task] = "load_error"
                self._runtime_errors[task] = str(exc)
                raise HTTPException(503, f"Не удалось загрузить модель {task}: {exc}") from exc
            self._states[task] = "loaded" if mode == "2" else "compatible"
            self._runtime_errors.pop(task, None)
        return self._cases[mode]

    def _classify(self, mode, classifier, text):
        task, _ = MODES[mode]
        try:
            prediction = classifier.classify(text)
        except InputLengthError:
            if mode == "ce" and getattr(classifier, "_model", None) is not None:
                if self._states.get(task) != "ready":
                    self._states[task] = "loaded"
            raise
        except Exception as exc:
            loaded = mode == "2" or getattr(classifier, "_model", None) is not None
            self._states[task] = "processing_error" if loaded else "load_error"
            self._runtime_errors[task] = str(exc)
            raise
        self._states[task] = "ready"
        self._runtime_errors.pop(task, None)
        return prediction

    def case(self, mode):
        with self._lock:
            self._snapshot()
            return self._case(mode)

    def analyze(self, text, mode):
        text = text.strip()
        if not text:
            raise HTTPException(422, "Введите текст запроса")
        if mode not in MODES:
            raise HTTPException(422, "Выберите BERT или Cross-Encoder")
        with self._lock:
            try:
                self._snapshot()
                case = self._case(mode)
                if isinstance(case, AnalyzeTicketSchemaDrivenUseCase):
                    result = case.execute(text, classify=lambda content: self._classify(mode, case.classifier, content))
                else:
                    result = case.execute(text)
                    self._states[MODES[mode][0]] = "ready"
            except InputLengthError as exc:
                raise HTTPException(422, str(exc)) from exc
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(503, f"Не удалось выполнить проверку: {exc}") from exc
            task, _ = MODES[mode]
            used = {key: path for key, path in self._paths.items()
                    if key == task or key in self.settings.NER_MODEL_DIRS}
        return {
            "text": text, "mode": mode, "category": result.category.name if result.category else None,
            "category_description": result.category.description if result.category else "",
            "result_status": "classified" if result.category else "no_candidate",
            "confidence": round(float(result.class_confidence), 4),
            "score_kind": "probability" if mode == "2" else "relevance",
            "model_paths": self._describe(used),
            "slots": [{"entity": slot.description.entity.name, "value": slot.text_value,
                       "raw_text": slot.raw_text, "start": slot.start, "end": slot.end,
                       "score": round(float(slot.score), 3)}
                      for slot in result.universal_slots + result.specific_slots],
        }

    def gliner_status(self):
        gliner = runtime(self.profile.root)
        health = gliner.probe()
        result = {"runtime": health, "classifiers": [], "extractors": [], "errors": {}}
        if not health.get("ready"):
            return result
        if gliner.device not in {"cpu", "cuda"} or (gliner.device == "cuda" and not health["cuda"]):
            return {**result, "errors": {"runtime": "Выбранное устройство инференса GLiNER недоступно"}}
        with self._lock:
            self._snapshot()
            frames, settings = self._definition[1:3]
            for mode in ("name", "description"):
                try:
                    intent_labels(frames, mode)
                except ValueError as exc:
                    result["errors"][mode] = str(exc)
                    continue
                result["classifiers"].append({"id": "zero-" + mode, "label": f"GLiNER Zero-shot · Category.{mode}",
                                              "state": gliner.model_state("classify", gliner.snapshot, MODEL_REVISION)})
            if any(slot.entity.description for frame in frames for slot in frame.slots):
                result["extractors"].append({"id": "zero", "label": "GLiNER Zero-shot",
                                             "state": gliner.model_state("extract", gliner.snapshot, MODEL_REVISION)})
            models, errors = registered_models(self.profile, frames, settings)
            result["errors"].update(errors)
            for model_id, model in models.items():
                key = "classifiers" if model["role"] == "intents" else "extractors"
                operation = "classify" if model["role"] == "intents" else "extract"
                result[key].append({"id": model_id, "label": model["title"], "label_mode": model["mode"],
                                    "state": gliner.model_state(operation, model["path"], model["revision"])})
        return result

    def analyze_with_methods(self, text, classifier_id, extractor_id, slot_strategy):
        text = text.strip()
        if not text:
            raise HTTPException(422, "Введите текст запроса")
        gliner = runtime(self.profile.root)
        with self._lock:
            self._snapshot()
            frames, settings = self._definition[1:3]
            models, _ = registered_models(self.profile, frames, settings)
            model_paths, label_modes = {}, {}
            if classifier_id in MODES:
                classifier = self._case(classifier_id).classifier
                model_paths[MODES[classifier_id][0]] = self._paths[MODES[classifier_id][0]]
            else:
                if classifier_id in {"zero-name", "zero-description"}:
                    mode = classifier_id.removeprefix("zero-")
                    intent_model = {"path": gliner.snapshot, "revision": MODEL_REVISION, "mode": mode,
                                    "labels": intent_labels(frames, mode)}
                else:
                    intent_model = models.get(classifier_id)
                    if not intent_model or intent_model["role"] != "intents":
                        raise ValueError("Выберите совместимую GLiNER-модель намерений этой области")
                labels = {label: name for name, label in intent_model["labels"].items()}

                def classify(content):
                    label, score = gliner.request("classify", model=str(intent_model["path"]),
                                                  revision=intent_model["revision"], labels=list(labels), text=content)
                    if label is None:
                        return None, score
                    if label not in labels:
                        raise RuntimeError("GLiNER вернул метку вне активной схемы")
                    return labels[label], score

                classifier = SimpleNamespace(classify=classify)
                model_paths["gliner-intents"] = intent_model["path"]
                label_modes["intents"] = intent_model["mode"]
            if extractor_id == "current":
                extractor = self._current_extractor()
                model_paths.update(self.settings.NER_MODEL_DIRS)
                net_source = "bert"
                direct = False
            else:
                if extractor_id == "zero":
                    slot_model = {"path": gliner.snapshot, "revision": MODEL_REVISION, "mode": "instructions",
                                  "labels": None}
                else:
                    slot_model = models.get(extractor_id)
                    if not slot_model or slot_model["role"] != "slots":
                        raise ValueError("Выберите совместимую GLiNER-модель сущностей этой области")
                model_paths["gliner-slots"] = slot_model["path"]
                label_modes["slots"] = slot_model["mode"]
                schema_hash, dictionary_hash = self._definition[0]

                def extract(content, slot):
                    if slot_model["labels"] is not None and slot.entity.name not in slot_model["labels"]:
                        return []
                    rows = gliner.request("extract", model=str(slot_model["path"]), revision=slot_model["revision"],
                                          label_mode=slot_model["mode"], schema=str(self.profile.schema),
                                          schema_hash=schema_hash, dictionary_hash=dictionary_hash,
                                          entity=slot.entity.name, text=content)
                    return [SlotValue(row["value"], row["raw_text"], slot, row["score"], row["start"], row["end"])
                            for row in rows]

                extractor = system_factory.create_slot_extractor(self.settings, SimpleNamespace(extract=extract))
                net_source = "gliner"
                direct = slot_strategy == "gliner-only"
            sources = {}

            def key(value):
                return value.description.entity.name, value.start, value.end, value.raw_text

            def traced(text, frame):
                tagged = ([(value, "ner") for value in extract(text, frame)] if direct
                          else extractor.extract_with_sources(text, frame))
                for value, source in tagged:
                    sources[key(value)] = net_source if source == "ner" else source
                return [value for value, _ in tagged]

            processor = self.settings.SLOT_POSTPROCESSOR
            try:
                use_case = AnalyzeTicketSchemaDrivenUseCase(
                    classifier, traced, self.schema, processor, apply_slot_rules=not direct,
                )
                if classifier_id in MODES:
                    result = use_case.execute(text, classify=lambda content: self._classify(classifier_id, classifier, content))
                else:
                    result = use_case.execute(text)
            except InputLengthError as exc:
                raise HTTPException(422, str(exc)) from exc
            except (RuntimeError, OSError) as exc:
                raise HTTPException(503, f"Не удалось выполнить проверку GLiNER: {exc}") from exc
            return {"text": text, "mode": classifier_id, "extraction_method": extractor_id,
                    "category": result.category.name if result.category else None,
                    "category_description": result.category.description if result.category else "",
                    "result_status": "classified" if result.category else "no_candidate",
                    "confidence": round(float(result.class_confidence), 4),
                    "score_kind": "probability" if classifier_id == "2" else "relevance",
                    "model_paths": self._describe(model_paths), "label_modes": label_modes,
                    "slots": [{"entity": slot.description.entity.name, "value": slot.text_value,
                               "raw_text": slot.raw_text, "start": slot.start, "end": slot.end,
                               "score": round(float(slot.score), 3), "source": sources.get(key(slot), "rule")}
                              for slot in result.universal_slots + result.specific_slots]}
