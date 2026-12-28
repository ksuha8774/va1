from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import shutil
import tempfile
import time
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from fastapi.testclient import TestClient

from infrastructure.domain_profiles import DomainRegistry
from infrastructure.ml.cross_encoder_trainer import split_pairs
from infrastructure.schema_workspace import TrainingCoordinator
import schema_web_app as server
from active_fixture import install
from scripts.evaluate_small_talk import CachedScorer, evaluate, predictions, tune
from small_talk.data import corpus, load_negatives, load_schema, phrase_key
from small_talk.handler import MODEL_MISSING, SharedSmallTalkModel, SmallTalkHandler
from small_talk import LABELS

ROOT = Path(__file__).resolve().parents[1]


def scores(category=None, high=.96, other=.08):
    return {name: high if name == category else other for name in LABELS}


class RoutingTests(unittest.TestCase):
    def test_acceptance_uses_absolute_score_and_gap(self):
        model = Mock()
        model.score_all.side_effect = [scores("CAPABILITIES"), scores("GREETING", .42),
                                       scores("CREATOR") | {"IDENTITY": .92}, scores()]
        handler = SmallTalkHandler(model)
        result = handler.analyze("Что ты умеешь?", {"capabilities": "Ответ из профиля."})
        self.assertEqual((result["is_small_talk"], result["category"], result["answer"]),
                         (True, "CAPABILITIES", "Ответ из профиля."))
        self.assertEqual(len(result["scores"]), 10)
        self.assertEqual(handler.analyze("Найди договор")["decision"], "below_threshold")
        self.assertEqual(handler.analyze("С кем общаюсь?")["decision"], "ambiguous")
        self.assertIsNone(handler.analyze("Открой раздел")["category"])

    def test_routes_mixed_requests_and_protects_active_dialogs(self):
        model = Mock()
        query = "Привет, покажи фотографию нерпы"
        model.score_all.side_effect = lambda text: scores("GREETING") if text in {query, "Привет", "Привет,", "Привет!"} else scores()
        handler = SmallTalkHandler(model)
        self.assertEqual(handler.route(query)["reason"], "mixed")
        self.assertEqual(handler.route("Привет!")["route"], "small_talk")
        model.reset_mock()
        for options in ({"dialog_active": True}, {"expected_reply": "pain_scale"}):
            result = handler.route("Спасибо", **options)
            self.assertEqual(result, {"route": "domain", "reason": "active_dialog", "small_talk": None})
        model.score_all.assert_not_called()

    def test_comma_in_one_utterance_and_unpunctuated_mixed_request(self):
        complete = "Объясни, как отправлять тебе сообщения"
        mixed = "Доброе утро выключи проектор"
        model = Mock()
        model.score_all.side_effect = {
            complete: scores("GENERAL_HELP", .987), mixed: scores("GREETING", .986),
            "Доброе утро": scores("GREETING", .989),
        }.get
        by_text = model.score_all.side_effect
        model.score_all.side_effect = lambda text: by_text(text) or scores()
        handler = SmallTalkHandler(model, .976, .12)
        self.assertEqual(handler.route(complete)["route"], "small_talk")
        self.assertEqual(handler.route(mixed)["reason"], "mixed")

    def test_missing_or_failed_model_delegates_without_inventing_an_answer(self):
        profile = Mock()
        profile.current_models.return_value = {}
        handler = SmallTalkHandler(SharedSmallTalkModel(profile))
        missing = handler.analyze("Привет")
        self.assertEqual(missing["message"], MODEL_MISSING)
        self.assertEqual(missing["scores"], {})
        self.assertIsNone(missing["answer"])
        self.assertEqual(handler.route("Привет")["route"], "domain")
        model = Mock()
        model.score_all.side_effect = OSError("bad weights")
        self.assertEqual(SmallTalkHandler(model).route("Привет")["reason"], "model_unavailable")

    def test_shared_model_is_lazy_and_switches_only_after_a_new_version(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            def version(name):
                path = root / name
                (path / "source").mkdir(parents=True)
                (path / "model").mkdir()
                (path / "source/manifest.json").write_text(json.dumps({
                    "scope": "small_talk", "category_descriptions": dict(LABELS),
                }), encoding="utf-8")
                return path / "model"
            first, second = version("first"), version("second")
            profile = Mock()
            profile.current_models.return_value = {"cross_encoder": first}
            with patch("small_talk.handler.CrossEncoderClassifier") as factory:
                factory.return_value.activation = "Sigmoid"
                factory.return_value.score_all.return_value = scores("IDENTITY")
                service = SmallTalkHandler(SharedSmallTalkModel(profile))
                self.assertEqual(service.analyze("Кто ты?", {"name": "Библиотекарь"})["answer"], "Я — Библиотекарь.")
                self.assertEqual(service.analyze("Кто ты?", {"name": "Карта боли"})["answer"], "Я — Карта боли.")
                factory.assert_called_once()
                profile.current_models.return_value = {"cross_encoder": second}
                service.analyze("Кто ты?")
                self.assertEqual(factory.call_count, 2)

    def test_calibration_and_metrics_do_not_train(self):
        stub = Mock()
        stub.score_all.side_effect = lambda text: scores("GREETING") if text == "Привет" else scores()
        scorer = CachedScorer(stub)
        rows = [{"query": "Привет", "category": "GREETING", "kind": "small_talk"},
                {"query": "У меня болит колено", "category": None, "kind": "unseen"},
                {"query": "Привет, найди договор", "category": None, "kind": "mixed"}]
        threshold, margin, report = tune(rows, scorer, 0)
        self.assertEqual((report["f1"], report["false_intercept_rate"]), (1.0, 0))
        self.assertEqual(evaluate(rows, predictions(scorer, threshold, margin)[1])["matrix"]["DOMAIN"]["DOMAIN"], 2)


class DataTests(unittest.TestCase):
    def test_600_unique_positives_grouped_before_pairing(self):
        frames, groups, labels, _ = load_schema(ROOT / "small_talk/schema.py")
        negatives, _ = load_negatives(ROOT / "small_talk/negatives.py")
        rows = corpus(groups, negatives)
        self.assertEqual(set(labels), set(LABELS))
        self.assertTrue(all(not frame.slots for frame in frames))
        self.assertEqual(Counter(row["category"] for row in rows if row["category"]), dict.fromkeys(LABELS, 60))
        self.assertEqual(len({phrase_key(row["query"]) for row in rows}), len(rows))
        group_counts = {(row["group_id"], row["split"]) for row in rows}
        self.assertEqual(len(group_counts), len({row["group_id"] for row in rows}))
        self.assertEqual({row["split"] for row in rows if row["kind"] == "unseen"}, {"test"})
        self.assertTrue(all(row["category"] is None for row in rows if row["kind"] == "mixed"))
        with self.assertRaisesRegex(ValueError, "Повтор или противоречие"):
            corpus(groups, (*negatives, ("dupe", "train", "domain", " ПрИвЕт!! ")))


class WebTests(unittest.TestCase):
    def setUp(self):
        temp_root = ROOT / ".tmp"
        temp_root.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=temp_root)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.coordinator = TrainingCoordinator()
        for relative in ("small_talk", "domain", "domains/library", "static"):
            (self.root / relative).mkdir(parents=True, exist_ok=True)
        for filename in ("schema.py", "negatives.py"):
            shutil.copyfile(ROOT / "small_talk" / filename, self.root / "small_talk" / filename)
        shutil.copyfile(ROOT / "static/eco_workspace.html", self.root / "static/eco_workspace.html")
        simple_schema = (
            "from domain.entities import Category, Frame\n"
            "CLASS_SCHEMA = [Frame([], Category('X', ['Образец'], 'Операция'))]\n"
            "DOMAIN_NAME = 'Библиотека'\n"
        )
        for relative in ("domain", "domains/library"):
            (self.root / relative / "schema.py").write_text(simple_schema, encoding="utf-8")
        (self.root / "domain/entities.py").write_text("from framework_domain.entity_types import *\n", encoding="utf-8")
        with (self.root / "domain/schema.py").open("a", encoding="utf-8") as file:
            file.write("\nDOMAIN_ID = 'project'\n")
        (self.root / "domain/assistant.json").write_text(json.dumps({"name": "Помощник проекта"}), encoding="utf-8")
        for name, value in {"ROOT": self.root,
                            "workspaces": {}, "adapters": {}, "coordinator": self.coordinator}.items():
            manager = patch.object(server, name, value)
            manager.start()
            self.addCleanup(manager.stop)
        self.client = TestClient(server.app)
        self.addCleanup(self.client.close)

    def prepare(self):
        response = self.client.post("/api/small-talk/preparations", json={"kind": "cross_encoder"})
        self.assertEqual(response.status_code, 200, response.text)
        job_id = response.json()["id"]
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            job = self.client.get(f"/api/small-talk/preparations/{job_id}").json()
            if job["status"] in {"done", "error"}:
                self.assertEqual(job["status"], "done", job)
                return job
            time.sleep(.08)
        self.fail("Small Talk preparation timed out")

    def test_prepare_and_configure_training_without_running_it(self):
        self.assertEqual({row["id"] for row in self.client.get("/api/domains").json()["domains"]}, {"project"})
        html = self.client.get("/").text
        self.assertIn('id="workspace-select"', html)
        self.assertIn('id="analysis-pipeline"', html)
        self.assertEqual(self.client.post("/api/small-talk/preparations", json={"kind": "ner"}).status_code, 422)
        self.assertEqual(self.client.get("/api/small-talk/workspace").json()["datasets"][0]["negative_requests"], 180)
        job = self.prepare()
        job_id = job["id"]
        archive = self.client.get(f"/api/small-talk/preparations/{job_id}/download")
        self.assertEqual(archive.status_code, 200)
        self.assertEqual(self.client.get(f"/api/preparations/{job_id}").status_code, 404)
        self.assertFalse(self.coordinator.jobs)
        self.assertFalse((self.root / "models").exists())
        with ZipFile(BytesIO(archive.content)) as zipped:
            training = json.loads(zipped.read("cross_encoder_dataset.json"))
            test = json.loads(zipped.read("test_pairs.json"))
            train, val, _, _ = split_pairs(training, json.loads(zipped.read("validation_split.json"))["validation_queries"])
            self.assertEqual([len(train), len(val), len(test)], [1788, 920, 920])
            self.assertEqual([sum(row["label"] for row in pairs) for pairs in (train, val, test)], [480, 60, 60])
            self.assertTrue({phrase_key(row["query"]) for row in training}.isdisjoint(phrase_key(row["query"]) for row in test))
            self.assertTrue(any(row["category"] == "DOMAIN" and row["label"] == 0 for row in train))
            self.assertTrue(any(row["query"] == "Кто создал этот договор?" and
                                row["candidate_category"] == "CREATOR" and row["label"] == 0 for row in train))
        workspace = self.client.get("/api/small-talk/workspace").json()
        self.assertEqual(workspace["current_models"], {})
        dataset = workspace["training_datasets"][0]["id"]
        with patch("infrastructure.schema_workspace.Thread") as thread:
            self.assertEqual(self.client.post("/api/small-talk/training", json={
                "dataset_id": dataset, "task": "cross_encoder", "source": "current"}).status_code, 422)
            params = {"dataset_id": dataset, "task": "cross_encoder", "source": "base", "epochs": 2, "device": "cpu"}
            response = self.client.post("/api/small-talk/training", json=params)
            self.assertEqual(response.status_code, 200, response.text)
            command = thread.call_args.kwargs["args"][1]
            self.assertTrue(command[2].endswith("train_cross_encoder.py"))
            self.assertIn("--validation-split", command)
            snapshot = Path(command[command.index("--dataset") + 1])
            self.assertEqual(len(json.loads(snapshot.read_bytes())), 2708)
            training_id = response.json()["id"]
            self.assertEqual(self.client.get(f"/api/training/{training_id}").status_code, 404)
            self.assertEqual(self.client.get(f"/api/small-talk/training/{training_id}").status_code, 200)
            training_record = self.coordinator.jobs[training_id]
            model_path = self.root / training_record["output"]
            model_path.mkdir()
            (model_path / "config.json").write_text("{}", encoding="utf-8")
            (model_path / "model.safetensors").touch()
            run = model_path.parent / "run.json"
            run.write_text(json.dumps(json.loads(run.read_bytes()) | {"status": "done"}), encoding="utf-8")
            training_record["status"] = "done"
            response = self.client.post("/api/small-talk/training", json=params | {"source": "current"})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(Path(response.json()["base_model"]), model_path)
        with (self.root / "small_talk/negatives.py").open("a", encoding="utf-8") as source:
            source.write("\n# new input revision\n")
        self.assertTrue(self.client.get(f"/api/small-talk/preparations/{job_id}").json()["stale_dictionary"])
        self.assertEqual(self.client.get("/api/small-talk/workspace").json()["training_datasets"], [])

    def test_analyze_routes_and_preserves_existing_api(self):
        full_query = "Привет, покажи договор"
        adapter = Mock()
        adapter.analyze.side_effect = lambda text, mode: {"text": text, "category": "X", "slots": []}
        with patch.object(server, "adapter", return_value=adapter):
            original = self.client.post("/api/analyze", json={"text": "Предметный запрос"}).json()
            self.assertEqual(original, {"text": "Предметный запрос", "category": "X", "slots": []})
            no_weights = self.client.post("/api/analyze", json={"text": "Привет", "routing": "small_talk"}).json()
            self.assertEqual(no_weights["small_talk"]["message"], MODEL_MISSING)
            combined = self.client.post("/api/analyze", json={"text": "Найди книгу", "routing": "combined"}).json()
            self.assertEqual((combined["route"], combined["reason"]), ("domain", "model_missing"))
            _, _, model = server.small_talk_services(self.root, self.coordinator)
            def fake_score(text):
                if text in {full_query, "Привет", "Привет,"}:
                    return scores("GREETING", .99)
                return scores("IDENTITY", .99) if text=="Кто ты?" else scores()
            with patch.object(model, "score_all", side_effect=fake_score) as scorer, patch.object(
                model, "score_many", side_effect=lambda texts: [fake_score(text) for text in texts],
            ):
                result = self.client.post("/api/analyze", json={"text": full_query, "routing": "combined"}).json()
                self.assertEqual((result["route"], result["reason"], result["domain_result"]["text"]),
                                 ("domain", "mixed", full_query))
                result = self.client.post("/api/analyze", json={"text": "Кто ты?", "routing": "small_talk"}).json()
                self.assertEqual(result["small_talk"]["answer"], "Я — Помощник проекта.")
                foreign = self.client.post("/api/analyze", json={
                    "text": "Кто ты?", "routing": "small_talk", "domain_id": "library"}).json()
                self.assertIn("другой информационной модели", foreign["detail"])
                adapter.analyze.reset_mock()
                accepted = self.client.post("/api/analyze", json={"text": "Кто ты?", "routing": "combined"}).json()
                self.assertEqual(accepted["route"], "small_talk")
                adapter.analyze.assert_not_called()
                scorer.reset_mock()
                active = self.client.post("/api/analyze", json={
                    "text": "Спасибо", "routing": "combined", "dialog_active": True}).json()
                self.assertEqual(active["reason"], "active_dialog")
                adapter.analyze.assert_called_with("Спасибо", "2")
                scorer.assert_not_called()
