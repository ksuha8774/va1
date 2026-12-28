import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from fastapi.testclient import TestClient
from fastapi import FastAPI
from infrastructure.web_workspace import AnnotationStore, TrainingWorkspace, bio_record
import web_workspace_api as api


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        (Path(__file__).resolve().parents[1] / ".tmp").mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / ".tmp")
        self.root = Path(self.temporary.name)
        self.store = AnnotationStore(self.root, ["О1", "О5"], ["OBJECT_NAME", "LOCATION"])
        self.example = self.root / "data/ecoassistant_train.json"
        self.base_model = self.root / "models/rubert_base_ecobot_classifier"
        self.training = TrainingWorkspace(self.root, self.store, example_paths=(self.example,),
                                          model_provider=lambda: {"classifier": self.base_model}
                                          if (self.base_model / "config.json").is_file() else {})
        self.app = FastAPI()
        self.app.include_router(api.router)
        self.patches = [patch.object(api, "annotations", self.store), patch.object(api, "training", self.training)]
        for item in self.patches:
            item.start()
        self.client = TestClient(self.app)
        self.record = {"text": "Байкальская нерпа у Байкальска", "category": "О5", "reviewed": True,
                       "spans": [{"entity": "OBJECT_NAME", "start": 0, "end": 17},
                                 {"entity": "LOCATION", "start": 20, "end": 30}]}

    def tearDown(self):
        for item in self.patches:
            item.stop()
        self.temporary.cleanup()

    def test_save_and_update_same_text(self):
        first = self.client.post("/api/annotations", json=self.record)
        self.assertEqual(first.status_code, 200, first.text)
        changed = {**self.record, "category": "О1"}
        second = self.client.post("/api/annotations", json=changed)
        self.assertEqual(first.json()["record"]["id"], second.json()["record"]["id"])
        self.assertEqual(len(self.store.list()), 1)
        self.assertEqual(self.store.list()[0]["category"], "О1")

    def test_unreviewed_records_are_rejected(self):
        self.assertEqual(self.client.post("/api/annotations", json={**self.record, "reviewed": False}).status_code, 422)
        self.assertEqual(self.store.list(), [])

    def test_rejects_unknown_classes_and_entities(self):
        for changed in [{"category": "unknown"}, {"spans": [{"entity": "unknown", "start": 0, "end": 10}]}]:
            with self.subTest(changed=changed):
                self.assertEqual(self.client.post("/api/annotations", json={**self.record, **changed}).status_code, 422)

    def test_rejects_partial_words_and_overlaps(self):
        for spans in [[{"entity": "LOCATION", "start": 0, "end": 4}],
                      [{"entity": "OBJECT_NAME", "start": 0, "end": 17}, {"entity": "LOCATION", "start": 12, "end": 17}],
                      [{"entity": "LOCATION", "start": 20, "end": 1000}]]:
            with self.subTest(spans=spans):
                self.assertEqual(self.client.post("/api/annotations", json={**self.record, "spans": spans}).status_code, 422)

    def test_zip_exports_actual_bio_labels(self):
        self.store.save(self.record)
        response = self.client.get("/api/annotations/export")
        self.assertEqual(response.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            obj = json.loads(archive.read("dataset_OBJECT_NAME.json"))[0]
            loc = json.loads(archive.read("dataset_LOCATION.json"))[0]
            self.assertEqual(obj["tokens"], ["Байкальская", "нерпа", "у", "Байкальска"])
            self.assertEqual(obj["labels"], ["B-OBJECT_NAME", "I-OBJECT_NAME", "O", "O"])
            self.assertEqual(loc["labels"], ["O", "O", "O", "B-LOCATION"])

    def test_emoji_and_punctuation_preserve_codepoint_offsets(self):
        row = {"text": "🦭 Нерпа, Иркутск!", "spans": [{"entity":"LOCATION", "start":9, "end":16}]}
        result = bio_record(row, "LOCATION")
        self.assertEqual(result["tokens"], ["🦭", "Нерпа", ",", "Иркутск", "!"])
        self.assertEqual(result["labels"], ["O", "O", "O", "B-LOCATION", "O"])

    def test_reviewed_data_is_available_for_training(self):
        self.store.save(self.record)
        catalog = self.client.get("/api/workspace").json()["datasets"]
        self.assertTrue(any(row["id"] == "reviewed:LOCATION" for row in catalog))

    def prepare_training_data(self):
        data = self.example
        data.parent.mkdir(parents=True, exist_ok=True)
        data.write_text(json.dumps([{"text": f"Запрос {i}", "class": "О1" if i < 5 else "О5"} for i in range(10)]), encoding="utf-8")
        model = self.base_model
        model.mkdir(parents=True)
        (model / "config.json").write_text("{}")
        return next(row["id"] for row in self.training.catalog() if row["task"] == "classifier")

    def test_start_passes_epochs_dataset_and_current_weights_without_overwrite(self):
        dataset_id = self.prepare_training_data()
        with patch.object(self.training, "missing_dependencies", return_value=[]), patch("infrastructure.web_workspace.Thread") as thread:
            response = self.client.post("/api/training",json={"task":"classifier", "dataset_id":dataset_id,"epochs":7,"source":"current"})
            self.assertEqual(response.status_code,200,response.text)
            job = response.json()
            cmd = thread.call_args.kwargs["args"][1]
            self.assertEqual(cmd[cmd.index("--epochs") + 1], "7")
            self.assertIn(str(self.root / "models" / "rubert_base_ecobot_classifier"),cmd)
            self.assertIn("web_runs",job["output"])
            dataset = Path(cmd[cmd.index("--dataset") + 1])
            self.assertEqual(len(json.loads(dataset.read_text(encoding="utf-8"))),10)
            self.assertEqual(self.client.get(f'/api/training/{job["id"]}').status_code,200)
            duplicate = self.client.post("/api/training",json={"task":"classifier", "dataset_id":dataset_id,"epochs":7})
            self.assertEqual(duplicate.status_code,422)

    def test_missing_dependencies_return_actionable_error(self):
        with patch.object(self.training,"missing_dependencies",return_value=["datasets"]):
            result = self.client.post("/api/training",json={"task":"classifier","dataset_id":"missing","epochs":3})
            self.assertEqual(result.status_code,422)
            self.assertIn("requirements.txt",result.json()["detail"])

    def test_invalid_training_inputs_do_not_start_process(self):
        with patch("infrastructure.web_workspace.Thread") as thread:
            for body in [{"task":"../../secret","dataset_id":"x"}, {"task":"LOCATION","dataset_id":"x","epochs":0}]:
                self.assertEqual(self.client.post("/api/training",json=body).status_code,422)
            thread.assert_not_called()

    def test_training_log_reports_process_failure(self):
        output = self.root / "run"
        output.mkdir()
        self.training.jobs["test"] = {"id":"test","status":"queued","logs":[]}
        with patch("infrastructure.web_workspace.subprocess.Popen") as popen:
            popen.return_value.stdout = iter(["example error\n"])
            popen.return_value.wait.return_value = 1
            self.training._run("test",["python"],output)
        result = self.training.status("test")
        self.assertEqual(result["status"],"error")
        self.assertEqual(result["returncode"],1)
        self.assertIn("example error",(output / "training.log").read_text())


if __name__ == "__main__":
    unittest.main()
