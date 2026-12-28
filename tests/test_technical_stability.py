from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from infrastructure.active_domain import active_profile
from infrastructure.ml.input_validation import InputLengthError
from infrastructure.ml.transformers_adapters import BertNerSlotExtractor, GLiNERClassifier
from infrastructure.schema_workspace import SchemaDataWorkspace, SchemaTrainingWorkspace
from infrastructure.training_device import require_explicit_web_device
from infrastructure.web_workspace import write_json
from schema_web_app import preparation_payload
from scripts.open_web import main as open_web


class InferenceBoundariesTests(unittest.TestCase):
    def test_gliner_ignores_zero_and_unknown_candidates_and_reports_backend_failure(self):
        model = SimpleNamespace(predict_entities=Mock(side_effect=[
            [], [{"label": "FIRST", "score": 0.0}, {"label": "EXTERNAL", "score": .9}],
            [{"label": "SECOND", "score": .25}], RuntimeError("unavailable"),
        ]))
        classifier = GLiNERClassifier(model=model, class_names=["FIRST", "SECOND"])
        self.assertEqual(classifier.classify("test"), (None, 0.0))
        self.assertEqual(classifier.classify("test"), (None, 0.0))
        self.assertEqual(classifier.classify("test"), ("SECOND", .25))
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            classifier.classify("test")

    def test_gliner_rejects_text_before_word_truncation(self):
        model = SimpleNamespace(
            config=SimpleNamespace(max_len=2),
            data_processor=SimpleNamespace(words_splitter=lambda text: [(w, 0, 0) for w in text.split()]),
            predict_entities=Mock(),
        )
        classifier = GLiNERClassifier(model=model, class_names=["INTENT"])
        with self.assertRaises(InputLengthError):
            classifier.classify("one two three")
        model.predict_entities.assert_not_called()

    def test_words_shared_by_dictionary_phrases_are_lemmatized_once(self):
        adapter = BertNerSlotExtractor
        adapter._normal_form.cache_clear()
        adapter._lemmatize.cache_clear()
        self.addCleanup(adapter._normal_form.cache_clear)
        self.addCleanup(adapter._lemmatize.cache_clear)
        morph = SimpleNamespace(parse=Mock(side_effect=lambda word: [SimpleNamespace(normal_form=word)]))
        with patch("infrastructure.ml.transformers_adapters.get_morph", return_value=morph):
            self.assertEqual(adapter._lemmatize("синий минеральный"), "синий минеральный")
            self.assertEqual(adapter._lemmatize("синий камень"), "синий камень")
        self.assertEqual([call.args[0] for call in morph.parse.call_args_list], ["синий", "минеральный", "камень"])


class TrainingDeviceBoundaryTests(unittest.TestCase):
    def test_old_web_job_cannot_start_without_device(self):
        with tempfile.TemporaryDirectory() as name:
            output = Path(name) / "model"
            write_json(output.parent / "run.json", {"project": "schema-assistant", "status": "queued"})
            with self.assertRaisesRegex(ValueError, "Перезапустите сервер"):
                require_explicit_web_device(None, output)
            for device in ("cpu", "cuda"):
                require_explicit_web_device(device, output)

    def test_launcher_does_not_open_a_stale_panel(self):
        with (
            patch.object(sys, "argv", ["open_web.py", "--no-browser"]),
            patch("scripts.open_web.panel_status", return_value={"ready": True}),
            patch("scripts.open_web.open_site") as open_site,
            patch("scripts.open_web.subprocess.Popen") as start,
            patch("builtins.print") as message,
        ):
            self.assertEqual(open_web(), 1)
            open_site.assert_not_called()
            start.assert_not_called()
            self.assertIn("прежняя версия", message.call_args.args[0])


class WorkspaceRecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        domain = self.root / "domain"
        domain.mkdir()
        (domain / "entities.py").write_text("", encoding="utf-8")
        (domain / "schema.py").write_text(
            "from framework_domain.entity_types import Category, Frame\n"
            "DOMAIN_ID='stability'\n"
            "CLASS_SCHEMA=[Frame([], Category('FIRST', ['one'], 'first')), "
            "Frame([], Category('SECOND', ['two'], 'second'))]\n",
            encoding="utf-8",
        )
        self.profile = active_profile(self.root)

    def test_damaged_preparation_does_not_hide_healthy_jobs(self):
        workspace = SchemaDataWorkspace(self.root, self.profile)
        active_id = workspace.start_preparation("classifier")["id"]
        end = time.monotonic() + 20
        while (job := workspace.job(active_id))["status"] in {"queued", "running"} and time.monotonic() < end:
            time.sleep(.05)
        self.assertEqual(job["status"], "done", job.get("error"))
        active = workspace.bio_dir / active_id
        broken_id = "1" * 32
        broken = workspace.bio_dir / broken_id / "job.json"
        broken.parent.mkdir()
        broken.write_text("{", encoding="utf-8")
        states = {row["id"]: row["status"] for row in workspace.jobs()}
        self.assertEqual(states, {active_id: "done", broken_id: "error"})
        dataset = active / "result/dataset_classifier.json"
        dataset.write_text("false", encoding="utf-8")
        status = preparation_payload(workspace, active_id)
        self.assertEqual(status["status"], "error")
        self.assertIn(dataset.name, status["error"])
        (active / "result/manifest.json").write_text("null", encoding="utf-8")
        self.assertIn("manifest.json", workspace.job(active_id)["error"])

    def test_training_snapshot_and_bounded_log_are_available_after_restart(self):
        workspace = SchemaTrainingWorkspace(self.root, SchemaDataWorkspace(self.root, self.profile))
        job_id = "20261214-040000-abcdef"
        folder = self.profile.training_dir / job_id
        manifest = folder / "run.json"
        write_json(manifest, {"id": job_id, "domain_id": self.profile.id, "task": "classifier", "status": "done"})
        log = folder / "training.log"
        log.write_text("строка\n" * 60000 + "конец\n", encoding="utf-8")
        response = workspace.status(job_id)
        self.assertEqual(response["status"], "done")
        self.assertEqual(response["logs"][-1], "конец")
        self.assertEqual(len(response["logs"]), 2000)
        self.assertEqual(workspace.log_path(job_id), log)
        write_json(manifest, {"id": job_id, "domain_id": self.profile.id, "task": "classifier", "status": "running"})
        interrupted = workspace.status(job_id)
        self.assertEqual(interrupted["status"], "error")
        self.assertIn("перезапущен", interrupted["logs"][-1])
        manifest.write_text("[", encoding="utf-8")
        self.assertIn("run.json", workspace.status(job_id)["error"])
