"""Выбор опубликованных весов, переключение кэша и реальные офлайн-предсказания."""
from datetime import datetime, timezone
import json
import io
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from threading import Lock
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from framework_domain.entity_types import Category, Entity, Frame, SlotDescription
from infrastructure.domain_profiles import DomainRegistry
from infrastructure.schema_analysis import SchemaAnalysis
import schema_web_app as server
from active_fixture import install


class LatestModelsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for domain in ["one", "two"]:
            folder = self.root / "domains" / domain
            folder.mkdir(parents=True)
            (folder / "schema.py").write_text(
                "from domain.entities import Category,Entity,Frame,SlotDescription\n"
                "CLASS_SCHEMA=[Frame(slots=[SlotDescription(Entity('OBJECT_NAME')),SlotDescription(Entity('LOCATION')),SlotDescription(Entity('FEATURE'))],category=Category('X',phrases=['пример'],description='Тестовый фрейм'))]\n"
                "ANALYSIS_ADAPTER='test_adapter:Adapter'\n", encoding="utf-8")
        self.registry = DomainRegistry(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def run_model(self, task, run_id, finished, status="done", domain="one", recorded_domain=None):
        folder = self.root / "models/domains" / domain / "runs" / run_id
        model = folder / "model"
        model.mkdir(parents=True)
        labels = (["X"] if task == "classifier" else ["LABEL_0"] if task == "cross_encoder"
                  else ["O", f"B-{task}", f"I-{task}"])
        (model / "config.json").write_text(json.dumps({"id2label": dict(enumerate(labels))}), encoding="utf-8")
        (model / "model.safetensors").touch()
        row = {"id": run_id, "domain_id": recorded_domain or domain, "task": task, "status": status}
        if finished:
            row["completed_at"] = finished
        (folder / "run.json").write_text(json.dumps(row), encoding="utf-8")
        return model

    def test_latest_successful_models_are_selected_separately_by_completion(self):
        old = self.run_model("classifier", "zzz-started-later", "2026-11-08T01:00:00+00:00")
        latest = self.run_model("classifier", "aaa-finished-later", "2026-11-09T01:00:00+00:00")
        ce = self.run_model("cross_encoder", "ce", "2026-11-08T01:00:00+00:00")
        ner = {task: self.run_model(task, task, "2026-11-08T01:00:00+00:00")
               for task in ["OBJECT_NAME", "LOCATION", "FEATURE"]}
        for status in ["error", "running", "queued"]:
            self.run_model("classifier", status, "2026-11-10T01:00:00+00:00", status=status)
        self.run_model("classifier", "wrong-domain", "2026-11-11T01:00:00+00:00", recorded_domain="two")
        self.run_model("classifier", "other-domain", "2026-11-12T01:00:00+00:00", domain="two")
        missing = self.run_model("classifier", "missing-config", "2026-11-13T01:00:00+00:00")
        (missing / "config.json").unlink()
        malformed = self.run_model("classifier", "partial-manifest", None)
        (malformed.parent / "run.json").write_text('{"status":', encoding="utf-8")
        models = self.registry.get("one").current_models()
        self.assertEqual(models, {"classifier": latest, "cross_encoder": ce, **ner})
        self.assertNotEqual(models["classifier"], old)

    def test_legacy_runs_use_completion_file_time_and_configured_fallback(self):
        old = self.run_model("classifier", "z-old", None)
        new = self.run_model("classifier", "a-new", None)
        os.utime(old.parent / "run.json", (100, 100))
        os.utime(new.parent / "run.json", (200, 200))
        fallback = self.root / "models/domains/one/seed"
        fallback.mkdir(parents=True)
        (fallback / "config.json").write_text("{}", encoding="utf-8")
        (fallback / "model.safetensors").touch()
        schema = self.root / "domains/one/schema.py"
        schema.write_text(schema.read_text(encoding="utf-8") + "\nCURRENT_MODELS={'classifier':'models/domains/one/seed','FEATURE':'models/domains/one/seed'}\n", encoding="utf-8")
        self.assertEqual(self.registry.get("one").current_models(), {"classifier": new, "FEATURE": fallback})

    def test_completed_and_configured_runs_without_weights_are_archived_only(self):
        archived = self.run_model("classifier", "archive", "2026-11-08T01:00:00+00:00")
        (archived / "model.safetensors").unlink()
        (archived / "training_args.bin").write_bytes(b"saved training configuration")
        schema = self.root / "domains/one/schema.py"
        with schema.open("a", encoding="utf-8") as source:
            source.write("\nCURRENT_MODELS={'classifier':'models/domains/one/runs/archive/model'}\n")
        profile = self.registry.get("one")
        self.assertEqual(profile.current_models(), {})
        self.assertEqual(SchemaAnalysis(profile).status()["modes"], [])
        self.assertEqual(json.loads((archived.parent / "run.json").read_bytes())["status"], "done")

    def test_both_modes_reload_after_new_ner_and_keep_unchanged_versions(self):
        models = {task: self.run_model(task, task + "-v1", "2026-11-08T01:00:00+00:00")
                  for task in ["classifier", "cross_encoder", "OBJECT_NAME", "LOCATION", "FEATURE"]}
        engine = SchemaAnalysis(self.registry.get("one"))
        created = []

        def create(settings, schema, kind, extractor=None):
            extractor = extractor if extractor is not None else object()
            created.append((settings, kind, extractor))
            return SimpleNamespace(extractor=extractor, execute=lambda text: SimpleNamespace(
                category=schema.get_frame("X").category, class_confidence=1.0, universal_slots=[], specific_slots=[]))

        with patch("infrastructure.system_factory.create_schema_analysis", side_effect=create):
            engine.analyze("нерпа", "2")
            engine.analyze("нерпа", "ce")
            self.assertEqual(len(created), 2)
            self.assertIs(created[0][2], created[1][2])
            self.assertTrue(engine.status()["model_loaded"])
            self.run_model("FEATURE", "failed", "2026-11-10T01:00:00+00:00", status="error")
            engine.analyze("нерпа", "2")
            self.assertEqual(len(created), 2)
            feature = self.run_model("FEATURE", "feature-v2", "2026-11-09T01:00:00+00:00")
            self.assertFalse(engine.status()["model_loaded"])
            result = engine.analyze("нерпа", "ce")
            engine.analyze("нерпа", "2")
            self.assertEqual(len(created), 4)
            self.assertIsNot(created[0][2], created[2][2])
            self.assertIs(created[2][2], created[3][2])
            self.assertEqual(created[2][0].NER_MODEL_DIRS["FEATURE"], feature)
            self.assertEqual(created[2][0].NER_MODEL_DIRS["LOCATION"], models["LOCATION"])
            self.assertEqual(created[2][0].CLASSIFIER_DIR, models["classifier"])
            self.assertEqual(created[2][0].FRAME_CLASSIFIER_DIR, models["cross_encoder"])
            self.assertEqual(result["model_paths"]["FEATURE"], feature.relative_to(self.root).as_posix())
            self.assertNotIn("classifier", result["model_paths"])
            classifier = self.run_model("classifier", "classifier-v2", "2026-11-10T01:00:00+00:00")
            engine.analyze("нерпа", "2")
            self.assertEqual(created[-1][0].CLASSIFIER_DIR, classifier)

    def test_api_binds_active_adapter_to_its_live_model_provider(self):
        install(self.root, self.root / "domains/one", "one")
        class Adapter:
            def set_model_provider(self, provider):
                self.provider = provider
            def status(self):
                return {"modes": ["2"], "model_paths": {k: str(v) for k, v in self.provider().items()}}
            def analyze(self, text, mode):
                return self.status()
        one = self.run_model("classifier", "one-v1", "2026-11-08T01:00:00+00:00")
        two = self.run_model("classifier", "two-v1", "2026-11-08T01:00:00+00:00", domain="two")
        with patch.object(server, "ROOT", self.root), \
             patch.object(server, "workspaces", {}), patch.object(server, "adapters", {}), \
             patch.object(server, "import_module", return_value=SimpleNamespace(Adapter=Adapter)):
            client = TestClient(server.app)
            self.assertEqual(Path(client.get("/api/status?domain_id=one").json()["model_paths"]["classifier"]), one)
            self.assertEqual(client.get("/api/status?domain_id=two").status_code, 422)
            latest = self.run_model("classifier", "one-v2", "2026-11-09T01:00:00+00:00")
            response = client.post("/api/analyze", json={"domain_id": "one", "text": "пример", "mode": "2"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(Path(response.json()["model_paths"]["classifier"]), latest)
            self.assertEqual(client.get("/api/status?domain_id=two").status_code, 422)


class RealWeightSwitchTests(unittest.TestCase):
    def test_real_classifier_predictions_and_ner_paths_switch_without_training_or_network(self):
        import torch
        from transformers import BertConfig, BertForSequenceClassification, BertForTokenClassification, BertTokenizerFast

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            vocab = root / "vocab.txt"
            vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nнерпа\nтест\n", encoding="utf-8")
            tokenizer = BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)

            def save(path, labels, predicted, token_model=False):
                config = BertConfig(vocab_size=7, hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
                                    intermediate_size=16, id2label=dict(enumerate(labels)), label2id={v: i for i, v in enumerate(labels)})
                model = (BertForTokenClassification if token_model else BertForSequenceClassification)(config)
                with torch.no_grad():
                    for parameter in model.parameters():
                        parameter.zero_()
                    model.classifier.bias[predicted] = 10
                model.save_pretrained(path)
                tokenizer.save_pretrained(path)
                return path

            schema = root / "domains" / "sample" / "schema.py"
            schema.parent.mkdir(parents=True)
            schema.write_text(
                "from domain.entities import Category,Entity,Frame,SlotDescription\n"
                "slot=SlotDescription(Entity('SIGNAL'))\n"
                "CLASS_SCHEMA=[Frame([slot],Category('A', ['пример'], 'Первый')), "
                "Frame([slot],Category('B', ['тест'], 'Второй'))]\n"
                "CURRENT_MODELS={'classifier':'models/domains/sample/classifier',"
                "'SIGNAL':'models/domains/sample/ner'}\n", encoding="utf-8")
            engine = SchemaAnalysis(DomainRegistry(root).get("sample"))
            models = root / "models" / "domains" / "sample"
            classifier_dir = save(models / "classifier", ["A", "B"], 0)
            ner_dir = save(models / "ner", ["O", "B-SIGNAL", "I-SIGNAL"], 1, True)
            self.assertEqual(engine.analyze("тест", "2")["category"], "A")
            self.assertEqual(engine.analyze("тест", "2")["slots"][0]["entity"], "SIGNAL")
            save(classifier_dir, ["A", "B"], 1)
            save(ner_dir, ["O", "B-SIGNAL", "I-SIGNAL"], 0, True)
            latest = engine.analyze("тест", "2")
            self.assertEqual(latest["category"], "B")
            self.assertEqual(latest["slots"], [])
            self.assertEqual(latest["model_paths"]["SIGNAL"], "models/domains/sample/ner")


class TrainingPublicationTests(unittest.TestCase):
    def test_done_is_visible_only_after_success_manifest_has_been_saved(self):
        from infrastructure.web_workspace import TrainingWorkspace, write_json
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            workspace = TrainingWorkspace(root, SimpleNamespace(entities=[]))
            workspace.jobs["run"] = {"id": "run", "status": "queued", "logs": []}
            observed = []
            def publish(path, saved):
                observed.append((workspace.jobs["run"]["status"], saved["status"]))
                write_json(path, saved)
            process = SimpleNamespace(stdout=io.StringIO("done\n"), wait=lambda: 0)
            with patch("infrastructure.web_workspace.subprocess.Popen", return_value=process), \
                 patch("infrastructure.web_workspace.write_json", side_effect=publish):
                workspace._run("run", ["unused"], root)
            self.assertEqual(observed, [("running", "done")])
            self.assertEqual(workspace.jobs["run"]["status"], "done")
            saved = json.loads((root / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "done")
            self.assertIsNotNone(datetime.fromisoformat(saved["completed_at"]).tzinfo)


if __name__ == "__main__":
    unittest.main()
