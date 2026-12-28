import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from application.additional_examples import prepare_examples
from framework_domain.entity_types import Category, Frame
from scripts.generate_frame_classification import generate as classification
from scripts.generate_gliner_data import generate as gliner


ROOT = Path(__file__).resolve().parents[1]


class AdditionalExamplesTests(unittest.TestCase):
    def test_duplicates_conflicts_and_test_examples_have_separate_reasons(self):
        frames = [Frame([], Category("A", ["Ёлка"], "Первый")),
                  Frame([], Category("B", ["Тест"], "Второй"))]
        examples = [(" елка ", "A"), ("ёлка", "B"), ("Один", "A"), (" один ", "B"),
                    ("ТЕСТ", "B"), ("Раз", "UNKNOWN"), ("Два", "A"), ("два ", "A")]
        projection, audit = prepare_examples(frames, examples, "combined", {"тест"})
        self.assertEqual(audit["accepted"], [6])
        self.assertEqual([row["reason"] for row in audit["rejected"]],
                         ["conflicting_labels", "conflicting_labels", "conflicting_labels",
                          "conflicting_labels", "independent_test", "unknown_category", "duplicate"])
        self.assertEqual(audit["base_holdout_excluded"], 1)
        self.assertEqual([frame.category.phrases for frame in projection], [["Ёлка", "Два"], []])
        self.assertEqual([frame.category.phrases for frame in frames], [["Ёлка"], ["Тест"]])
        projection, _ = prepare_examples(frames, [("Два", "A")], "additional_only")
        self.assertEqual([frame.category.phrases for frame in projection], [["Два"], []])
        with self.assertRaises(ValueError):
            prepare_examples(frames, [("Два", "A")], None)

    def test_three_generators_keep_their_formats_and_scope(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            schema = root / "schema.py"
            schema.write_text(
                "from domain.entities import Category, Frame\n"
                "CLASS_SCHEMA=[Frame([],Category('A',['a seed'],'First')),Frame([],Category('B',['b seed'],'Second'))]\n",
                encoding="utf-8",
            )
            samples = root / "internal.json"
            samples.write_text(json.dumps([{"text": text, "class": name} for text, name in
                                           [("new A","A"),("new B","B"),("foreign","X"),("held","A")]]),
                               encoding="utf-8")
            holdout = root / "test.json"
            holdout.write_text('["held"]', encoding="utf-8")
            options = {"examples_path": samples, "examples_mode": "additional_only", "holdouts": [holdout]}
            classification("classifier", root/"base", schema)
            classification("classifier", root/"bert", schema, **options)
            classification("cross_encoder", root/"cross", schema, **options)
            self.assertEqual(json.loads((root/"base/dataset_classifier.json").read_bytes()),
                             [{"text":"a seed","class":"A"}, {"text":"b seed","class":"B"}])
            self.assertEqual(json.loads((root/"bert/dataset_classifier.json").read_bytes()),
                             [{"text":"new A","class":"A"}, {"text":"new B","class":"B"}])
            pairs = json.loads((root/"cross/cross_encoder_dataset.json").read_bytes())
            self.assertEqual({row["query"] for row in pairs}, {"new A", "new B"})
            self.assertEqual(sum(row["label"] for row in pairs), 2)

            def splitter(text):
                return [(match.group(),match.start(),match.end()) for match in re.finditer(r"\w+",text)]
            with patch("scripts.generate_gliner_data._checkpoint_splitter",
                       return_value=(splitter,{"max_types":30,"max_len":100})):
                report=gliner(schema=schema,snapshot=root,output=root/"gliner",tasks=("intents",),
                              intent_label_mode="name",**options)
            self.assertEqual(report["spans"],{})
            self.assertEqual(report["additional_examples"]["accepted"],2)
            data=json.loads((root/"gliner/intents.json").read_bytes())
            self.assertEqual({tuple(row["tokenized_text"]) for row in data},{("new","A"),("new","B")})
            self.assertEqual(data[0]["ner"], [[0, 1, "A"]])
            for name in ("bert", "cross", "gliner"):
                audit=json.loads((root/name/"additional_examples_report.json").read_bytes())
                self.assertEqual([row["reason"] for row in audit["rejected"]],["unknown_category","independent_test"])
