import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from framework_domain.entity_types import Category, Frame
from infrastructure.gliner_runtime import GLiNERRuntime
from scripts.generate_gliner_data import generate
from tools.data_generation.domain.gliner_data import intent_examples


def splitter(text):
    return [(m.group(), m.start(), m.end()) for m in re.finditer(r"\w+|[^\w\s]", text)]


class GLiNERWebTests(unittest.TestCase):
    def test_cpu_smoke_uses_one_example_without_changing_normal_training(self):
        from schema_web_app import TrainingRequest, start_training

        service = Mock()
        with patch("schema_web_app.selected", return_value=(None, service)):
            for smoke in (True, False):
                request = TrainingRequest(task="gliner-slots", dataset_id="current", device="cpu",
                                          gliner_options={"smoke": smoke, "precision": "fp32",
                                                          "micro_batch": 2, "accumulation": 4})
                start_training(request)
                options = service.start.call_args.kwargs["gliner_options"]
                self.assertEqual(options["precision"], "fp32")
                self.assertEqual((options["micro_batch"], options["accumulation"]), (1, 1) if smoke else (2, 4))

    def test_intent_name_labels_allow_missing_descriptions(self):
        frames = [Frame([], Category("FIND", ["Найди 12"], "")),
                  Frame([], Category("COUNT", ["Сосчитай 23"], ""))]
        options = dict(max_len=32, max_types=8)
        rows, _ = intent_examples(frames, splitter, set(), label_mode="name", **options)
        self.assertEqual(rows[0], {"tokenized_text": ["Найди", "12"], "ner": [[0, 1, "FIND"]],
                                   "negatives": ["COUNT"]})
        with self.assertRaisesRegex(ValueError, "Category.description"):
            intent_examples(frames, splitter, set(), label_mode="description", **options)

    def test_preparation_reports_successful_sibling_when_a_dataset_fails(self):
        frames = [Frame([], Category("FIND", ["Найди 12"], ""))]
        fake_span = {"tokenized_text": ["12"], "ner": [[0, 0, "VALUE"]], "negatives": []}
        limits = {"max_len": 32, "max_types": 8}
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch("scripts.generate_gliner_data._checkpoint_splitter", return_value=(splitter, limits)),
            patch("scripts.generate_gliner_data.read_model_sources", return_value={"schema.py": b"schema"}),
            patch("scripts.generate_gliner_data.read_schema_details", return_value=(frames, {}, {"ner_entities": []})),
        ):
            root = Path(temporary)
            with patch("scripts.generate_gliner_data.span_examples",
                       return_value=({"automatic": [fake_span]}, {"automatic": []}, {"backend": "pymorphy3"})):
                report = generate(schema=root/"schema.py", snapshot=root, output=root/"span")
            self.assertIn("intents", report["errors"])
            self.assertTrue((root/"span/span_automatic.json").is_file())
            self.assertFalse((root/"span/intents.json").exists())
            with patch("scripts.generate_gliner_data.span_examples", side_effect=ValueError("NLP недоступен")):
                report = generate(schema=root/"schema.py", snapshot=root, output=root/"intent", intent_label_mode="name")
            self.assertEqual(report["errors"], {"slots": "NLP недоступен"})
            self.assertTrue((root/"intent/intents.json").is_file())
            self.assertFalse((root/"intent/span_automatic.json").exists())

    def test_cuda_unavailable_and_low_vram_are_reported(self):
        service = GLiNERRuntime(Path("."))
        with patch.object(service, "probe", return_value={"ready": True, "cuda": False}):
            with self.assertRaisesRegex(ValueError, "CUDA"):
                service.start_training("fp32")
        with patch.object(service, "probe", return_value={"ready": True, "cuda": True, "bf16": True,
                                                         "free_bytes": 1000}):
            with self.assertRaisesRegex(ValueError, "VRAM"):
                service.start_training("bf16")
        self.assertFalse(service.gpu_training)
