import ast
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from application.prepare_classification import PrepareFrameClassificationUseCase
from framework_domain.bio_conversion import from_bio
from framework_domain.training_model import InformationModel
from domains.documents.evaluate import configured_models, evaluate, evaluate_intents
from domains.documents.research_data import (SCHEMA, load_gold, reviewed_frames, schema_frames, training_values,
                                             validate_corpora, value_pairs)
from domains.documents.schema import NER_ENTITIES
from infrastructure.data.information_model_repository import ner_records
from infrastructure.domain_profiles import DomainRegistry, SLOT_RANKING_TASK
from infrastructure.ml.cross_encoder_trainer import split_pairs
from infrastructure.model_metadata import compatible_model
from infrastructure.schema_repository import InMemorySchemaRepository
from infrastructure.schema_workspace import TrainingCoordinator
import schema_web_app as server
from active_fixture import install
from scripts.generate_frame_bio import generate


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SLOTS = {
    "Д1": {"DOCUMENT_TYPE", "DOCUMENT_NUMBER"},
    "Д2": {"DOCUMENT_TYPE", "DATE"},
    "Д3": {"DOCUMENT_TYPE", "TIME"},
    "Д4": {"DOCUMENT_TYPE", "AMOUNT"},
    "Д5": {"DOCUMENT_TYPE", "QUANTITY"},
    "Д6": {"DOCUMENT_TYPE", "DOCUMENT_NUMBER", "DATE", "TIME", "AMOUNT"},
}


class DocumentCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames, cls.gold = reviewed_frames(), load_gold()

    def test_registry_and_exact_schema(self):
        registry = DomainRegistry(ROOT)
        profile = registry.get("documents")
        self.assertEqual(profile.schema, SCHEMA)
        frames, _, settings = profile.load()
        self.assertEqual(settings["name"], "Документы")
        self.assertEqual(set(settings["ner_entities"]), set(NER_ENTITIES))
        self.assertEqual(len(settings["ner_entities"]), 5)
        self.assertTrue(all(not frame.training_phrases for frame in frames))
        self.assertEqual({code: {slot.entity.name for slot in frame.slots} for code, frame in self.frames.items()},
                         EXPECTED_SLOTS)
        for paths in profile.model_candidates().values():
            self.assertTrue(all(path.is_relative_to(ROOT / "models/domains/documents") for path in paths))
        for other in ("project", "med"):
            self.assertNotEqual(profile.preparation_dir, registry.get(other).preparation_dir)
            self.assertNotEqual(profile.training_dir, registry.get(other).training_dir)
        self.assertNotIn("payments", {profile.id for profile in registry.profiles()})

    def test_schema_uses_direct_frame_and_category_declarations(self):
        module = ast.parse(SCHEMA.read_bytes())
        expected = [f"FRAME_D{i}" for i in range(1, 7)]
        assignments = {node.targets[0].id: node.value for node in module.body if isinstance(node, ast.Assign)}
        self.assertIsInstance(assignments["CLASS_SCHEMA"], ast.List)
        self.assertEqual([item.id for item in assignments["CLASS_SCHEMA"].elts], expected)
        for name in expected:
            frame = assignments[name]
            self.assertEqual(frame.func.id, "Frame")
            category = next(arg.value for arg in frame.keywords if arg.arg == "category")
            self.assertEqual(category.func.id, "Category")
            phrases = next(arg.value for arg in category.keywords if arg.arg == "phrases")
            self.assertIsInstance(phrases, ast.List)
            self.assertTrue(all(isinstance(item.value, str) for item in phrases.elts))
            self.assertEqual(len(phrases.elts), 60)

    def test_held_out_gold_is_independent_and_well_formed(self):
        summary = validate_corpora(self.frames, self.gold)
        self.assertEqual(summary["training"], dict.fromkeys(EXPECTED_SLOTS, 60))
        self.assertEqual(summary["test"], dict.fromkeys(EXPECTED_SLOTS, 20))
        self.assertEqual(summary["test_suites"], {"new_values": 42, "new_wording": 36, "both": 42})
        self.assertEqual(summary["shared_phrases"], 0)

    def test_intent_models_use_the_same_360_phrases(self):
        prepare = PrepareFrameClassificationUseCase(InMemorySchemaRepository(self.frames.values()))
        labels = {(row["text"], row["class"]) for row in prepare.execute("classifier")}
        pairs = prepare.execute("cross_encoder")
        self.assertEqual(len(labels), 360)
        self.assertEqual(len(pairs), 2160)
        self.assertEqual({(row["query"], row["category"]) for row in pairs if row["label"]}, labels)

    def test_standard_bio_and_all_reviewed_training_layers(self):
        expected = {"DOCUMENT_NUMBER": (96, 24), "DATE": (96, 24), "TIME": (93, 27),
                    "AMOUNT": (93, 27), "QUANTITY": (60, 0)}
        with tempfile.TemporaryDirectory() as work:
            output = Path(work) / "bio"
            manifest = generate(output, schema_path=SCHEMA)
            self.assertEqual(manifest["dictionary_checked"], 303)
            self.assertEqual(manifest["needs_review"], 57)
            self.assertFalse((output / "dataset_DOCUMENT_TYPE.json").exists())
            prepared = {name: json.loads((output / f"dataset_{name}.json").read_text(encoding="utf-8"))
                        for name in NER_ENTITIES}
            records = json.loads((output / "annotation_report.json").read_text(encoding="utf-8"))["records"]
            self.assertTrue(all(item["source"] != "reviewed" for row in records
                                for item in row["entity_results"].values()))
        model = InformationModel.from_schema(self.frames.values())
        self.assertEqual(
            {mention.entity.name for phrase in model.get_frame("Д6").training_phrases for mention in phrase.mentions},
            EXPECTED_SLOTS["Д6"],
        )
        spans = {row["text"][m.start:m.end] for row in prepared["DOCUMENT_NUMBER"]
                 for m in from_bio(row, model.entities).mentions}
        self.assertTrue({"0010", "АБ-124", "P_158", "8.125"} <= spans)
        for name in NER_ENTITIES:
            layer = list(ner_records(model, name, use_codes=False))
            self.assertEqual(len(layer), 360)
            positive, unknown = expected[name]
            stats = manifest["per_entity"][name]
            self.assertEqual((stats["positive"], stats["negative"], stats["unknown"], stats["ambiguous"]),
                             (positive, 0, unknown, 0))
            self.assertEqual([row for row in layer if "B-" + name in row["labels"]],
                             [row | {"annotated_entities": [name]} for row in prepared[name]])

    def test_slot_pairs_group_every_query_and_exclude_unseen_gold(self):
        pairs = value_pairs(self.frames)
        published = SCHEMA.parent / "slot_ranking/cross_encoder_dataset.json"
        self.assertEqual(json.loads(published.read_text(encoding="utf-8")), pairs)
        interesting = [pair for pair in pairs if pair["query"] == "Отыщи платёжку номер 10"
                       and pair["entity_name"] == "DOCUMENT_NUMBER"]
        self.assertEqual({row["candidate_value"] for row in interesting if row["label"]}, {"10"})
        self.assertEqual({row["candidate_value"] for row in interesting if not row["label"]},
                         {"20", "100", "01", "0010", None})
        train, validation, train_ids, validation_ids = split_pairs(pairs)
        self.assertEqual(len(train_ids) + len(validation_ids), 360)
        self.assertFalse({row["query"] for row in train} & {row["query"] for row in validation})
        self.assertFalse({row["query"] for row in pairs} & {row["text"] for row in self.gold})
        catalog = training_values(self.frames)
        self.assertTrue(all(row["candidate_value"] is None or row["candidate_value"] in catalog[row["entity_name"]]
                            for row in pairs))

    def test_intent_evaluator_counts_accurate_replacements_and_confusions(self):
        classifier = Mock()
        classifier.classify.return_value = ("Д2", .9)
        metrics = evaluate_intents(self.gold, self.frames, {"stub": classifier})["stub"]["overall"]
        self.assertEqual(metrics["accuracy"], 20 / 120)
        self.assertEqual(sum(row[1] for row in metrics["confusion_matrix"]), 120)
        self.assertGreater(metrics["replacement_correct"], 0)
        self.assertLess(metrics["replacement_correct"], metrics["replacement_total"])

    def test_evaluation_reports_retrieval_and_does_not_add_ranker_coordinates(self):
        result = evaluate(self.gold, self.frames, ranker=lambda pairs: [0] * len(pairs))
        regex = result["extraction"]["regex"]
        self.assertEqual(len(regex["examples"]), 120)
        self.assertGreater(regex["overall"]["true_positive"], 0)
        self.assertTrue(all(roles > 0 for roles in regex["numeric_roles"]["number_10_by_gold_role"].values()))
        for name in ("cross_encoder_catalog", "cross_encoder_regex_and_catalog"):
            comparison = result["extraction"][name]
            self.assertEqual(comparison["overall"]["total_slots"], regex["overall"]["total_slots"])
            self.assertNotIn("exact_coordinates", comparison["overall"])
            self.assertGreater(comparison["overall"]["ranking"]["with_candidate"], 0)
            self.assertGreater(comparison["overall"]["ranking"]["without_candidate"], 0)


class DocumentWebTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        shutil.copytree(SCHEMA.parent, self.root / "domains/documents",
                        ignore=shutil.ignore_patterns("__pycache__"))
        install(self.root, self.root / "domains/documents", "documents")
        for key, value in {"ROOT": self.root, "workspaces": {},
                           "adapters": {}, "coordinator": TrainingCoordinator()}.items():
            context = patch.object(server, key, value)
            context.start()
            self.addCleanup(context.stop)
        self.client = TestClient(server.app)
        for task, labels in (("classifier", list(EXPECTED_SLOTS)), ("cross_encoder", ["LABEL_0"])):
            model = self.root / "models/domains/documents/runs" / task / "model"
            model.mkdir(parents=True)
            (model / "config.json").write_text(json.dumps({"id2label": dict(enumerate(labels))}), encoding="utf-8")
            (model / "model.safetensors").touch()
            (model.parent / "run.json").write_text(json.dumps(
                {"domain_id": "documents", "status": "done", "task": task}), encoding="utf-8")

    def analyze(self, text, frame, mode="2"):
        if mode == "2":
            target = "infrastructure.ml.transformers_adapters.HuggingFaceClassifier"
        else:
            target = "infrastructure.ml.cross_encoder_classifier.CrossEncoderClassifier"
        server.adapters.clear()
        with patch(target) as classifier:
            classifier.return_value.classify.return_value = (frame, .9)
            return self.client.post("/api/analyze", json={"domain_id": "documents", "mode": mode, "text": text})

    def assert_values(self, response, frame, values, source):
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertEqual(payload["category"], frame)
        self.assertEqual(payload["text"], source)
        self.assertEqual({slot["entity"]: slot["value"] for slot in payload["slots"]}, values)
        for slot in payload["slots"]:
            self.assertEqual(source[slot["start"]:slot["end"]], slot["raw_text"])

    def test_web_list_workspace_and_public_result(self):
        self.assertEqual({item["name"] for item in self.client.get("/api/domains").json()["domains"]},
                         {"Документы"})
        workspace = self.client.get("/api/workspace", params={"domain_id": "documents"}).json()
        self.assertEqual(workspace["datasets"][0]["records"], 360)
        self.assertEqual(set(workspace["ner_entities"]), set(NER_ENTITIES))
        self.assertEqual({code: set(slots) for code, slots in workspace["frame_slots"].items()}, EXPECTED_SLOTS)
        text = "Найди платёжку № 0020 от 10 ноября"
        values = {"DOCUMENT_TYPE": "платёжное поручение", "DOCUMENT_NUMBER": "0020", "DATE": "10 ноября"}
        for mode in ("2", "ce"):
            self.assert_values(self.analyze(text, "Д6", mode), "Д6", values, text)

    def test_d6_counts_distinct_conditions_and_requires_only_two(self):
        for text in ("Покажи заявки", "Покажи заявки за сегодня", "Найди договор номер 10 или номер 20"):
            response = self.analyze(text, "Д6")
            self.assertEqual(response.status_code, 422)
            self.assertIn("минимум два условия", response.json()["detail"])
        text = "Покажи заявки за последние три дня после 14:30 на сумму больше 10000 рублей"
        values = {"DOCUMENT_TYPE": "заявка", "DATE": "за последние три дня", "TIME": "после 14:30",
                  "AMOUNT": "больше 10000 рублей"}
        self.assert_values(self.analyze(text, "Д6"), "Д6", values, text)

    def test_distinguishes_number_quantity_and_preserves_text(self):
        cases = [
            ("Покажи договор АБ-124", "Д1", {"DOCUMENT_TYPE": "договор", "DOCUMENT_NUMBER": "АБ-124"}),
            ("Найди платёжку № 0010", "Д1", {"DOCUMENT_TYPE": "платёжное поручение", "DOCUMENT_NUMBER": "0010"}),
            ("Покажи 10 последних заявок", "Д5", {"DOCUMENT_TYPE": "заявка", "QUANTITY": "10"}),
            ("Найди пять последних договоров", "Д5", {"DOCUMENT_TYPE": "договор", "QUANTITY": "пять"}),
            ("Покажи договоры, оформленные в два часа дня", "Д3", {"DOCUMENT_TYPE": "договор", "TIME": "два часа дня"}),
            ("Покажи платёжки на 12 500,50 ₽", "Д4", {"DOCUMENT_TYPE": "платёжное поручение", "AMOUNT": "12 500,50 ₽"}),
        ]
        for text, frame, expected in cases:
            with self.subTest(text=text):
                self.assert_values(self.analyze(text, frame), frame, expected, text)

    def test_pair_training_uses_separate_task_data_split_and_weights(self):
        with patch("infrastructure.schema_workspace.Thread") as worker:
            result = self.client.post("/api/preparations", json={"domain_id": "documents", "kind": "cross_encoder"})
            self.assertEqual(result.status_code, 200, result.text)
        preparation = worker.call_args.kwargs
        preparation["target"](*preparation["args"])
        params = {"domain_id": "documents"}
        items = {row["task"]: row for row in self.client.get("/api/workspace", params=params).json()["training_datasets"]}
        self.assertEqual({task: row["count"] for task, row in items.items()},
                         {"cross_encoder": 2160, SLOT_RANKING_TASK: 3138})
        experiment = self.root / "domains/documents/slot_ranking"
        split = json.loads((experiment / "validation_split.json").read_text(encoding="utf-8"))
        with patch("infrastructure.schema_workspace.Thread") as worker:
            common = {"domain_id": "documents", "epochs": 4, "source": "base", "device": "cpu"}
            for task, wrong in (("cross_encoder", SLOT_RANKING_TASK), (SLOT_RANKING_TASK, "cross_encoder")):
                rejected = self.client.post("/api/training", json=common | {
                    "task": task, "dataset_id": items[wrong]["id"]})
                self.assertEqual(rejected.status_code, 422, rejected.text)
            worker.assert_not_called()
            output = self.client.post("/api/training", json=common | {
                "task": SLOT_RANKING_TASK, "dataset_id": items[SLOT_RANKING_TASK]["id"]})
        self.assertEqual(output.status_code, 200, output.text)
        command = worker.call_args.kwargs["args"][1]
        queued = output.json()
        self.assertEqual(queued["task"], SLOT_RANKING_TASK)
        self.assertTrue(command[2].endswith("train_cross_encoder.py"))
        self.assertEqual(command[command.index("--epochs") + 1], "4")
        self.assertEqual(command[command.index("--base-model") + 1], "DeepPavlov/rubert-base-cased")
        self.assertEqual(json.loads(Path(command[command.index("--validation-split") + 1]).read_text(encoding="utf-8")), split)
        self.assertEqual(Path(command[command.index("--dataset") + 1]).read_bytes(),
                         (experiment / "cross_encoder_dataset.json").read_bytes())
        self.assertIn("/slot_ranking/runs/", Path(queued["output"]).as_posix())
        manifest = (self.root / queued["output"]).parent / "source/manifest.json"
        self.assertEqual(json.loads(manifest.read_text(encoding="utf-8"))["kind"], SLOT_RANKING_TASK)
        for domain in ("med", "project"):
            self.assertFalse(DomainRegistry(ROOT).get(domain).slot_ranking_sources())

    def test_published_ranker_is_only_used_for_slot_experiment(self):
        profile = DomainRegistry(self.root).get("documents")
        intent = profile.training_dir / "cross_encoder/model"
        ranker = profile.training_dir_for(SLOT_RANKING_TASK) / "ranker/model"
        ranker.mkdir(parents=True)
        shutil.copy2(intent / "config.json", ranker / "config.json")
        (ranker / "model.safetensors").touch()
        (ranker.parent / "run.json").write_text(json.dumps(
            {"domain_id": "documents", "status": "done", "task": SLOT_RANKING_TASK}), encoding="utf-8")
        (ranker.parent / "source").mkdir()
        (ranker.parent / "source/manifest.json").write_text(
            json.dumps({"domain_id": "documents", "kind": SLOT_RANKING_TASK}), encoding="utf-8")
        self.assertEqual(profile.current_models()["cross_encoder"], intent)
        self.assertEqual(profile.current_models()[SLOT_RANKING_TASK], ranker)
        status = self.client.get("/api/status", params={"domain_id": "documents"}).json()
        self.assertEqual(status["model_paths"]["cross_encoder"], intent.relative_to(self.root).as_posix())
        self.assertNotIn(SLOT_RANKING_TASK, status["model_paths"])
        for task, wrong in (("cross_encoder", ranker), (SLOT_RANKING_TASK, intent)):
            with self.assertRaisesRegex(ValueError, "Веса относятся к задаче"):
                compatible_model(task, wrong, {})
        for name in NER_ENTITIES:
            model = profile.training_dir / name / "model"
            model.mkdir(parents=True)
            (model / "config.json").write_text(json.dumps(
                {"id2label": {"0": "O", "1": f"B-{name}", "2": f"I-{name}"}}), encoding="utf-8")
            (model / "model.safetensors").touch()
            (model.parent / "run.json").write_text(json.dumps(
                {"domain_id": "documents", "status": "done", "task": name}), encoding="utf-8")
        with patch("domains.documents.evaluate.ROOT", self.root), \
                patch("domains.documents.evaluate.load_pair_scorer") as loader, \
                patch("infrastructure.ml.transformers_adapters.HuggingFaceClassifier"):
            args = SimpleNamespace(bert=None, intent_ce=None, slot_ce=None, ner_model=[])
            _, _, _, paths = configured_models(args, schema_frames())
        loader.assert_called_once_with(ranker)
        self.assertEqual(paths["slot_cross_encoder"], str(ranker))
        self.assertEqual(paths["cross_encoder"], str(intent))
