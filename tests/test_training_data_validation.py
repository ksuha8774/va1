import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from application.training_data import split_classification, split_ner, training_phrase_key
from infrastructure.ml.cross_encoder_trainer import split_pairs
from infrastructure.ml.transformers_trainers import HuggingFaceNerTrainer
from infrastructure.schema_workspace import SchemaTrainingWorkspace
from infrastructure.web_workspace import TrainingWorkspace
from scripts.ner_evaluation_inputs import NerEvaluationInputs
from scripts.train_gliner import split_examples


def bio(text, *labels):
    return {"text": text, "tokens": text.split(), "labels": list(labels)}


class TrainingDataTests(unittest.TestCase):
    def test_subwords_keep_o_and_use_named_i_labels_in_any_order(self):
        labels = ["I-TIME", "O", "B-NAME", "I-NAME", "B-TIME"]
        trainer = HuggingFaceNerTrainer(labels)
        with TemporaryDirectory() as directory:
            from transformers import BertTokenizerFast

            vocabulary = Path(directory) / "vocab.txt"
            vocabulary.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nplay\n##ing\nfoot\n##ball\nran\n",
                                  encoding="utf-8")
            tokenizer = BertTokenizerFast(vocab_file=str(vocabulary))
            encoding = tokenizer(["playing", "football", "ran", "playing"], is_split_into_words=True)
            aligned = trainer.align_labels(encoding.word_ids(), ["B-NAME", "I-NAME", "B-TIME", "O"])
        self.assertEqual(aligned, [-100, 2, 3, 3, 3, 4, 1, 1, -100])
        self.assertEqual(trainer.align_labels([0, 0, 0], ["B-TIME"]), [4, 0, 0])

    def test_classifier_groups_duplicates_and_explicit_variants_reproducibly(self):
        rows = [{"text": text, "class": label, **metadata} for text, label, metadata in (
            ("Альфа １", "A", {"group_id": "alpha"}),
            ("альфа 1", "A", {}),
            ("другая альфа", "A", {"group_id": "alpha"}),
            ("следующая альфа", "A", {}),
            ("бета", "B", {}), ("следующая бета", "B", {}),
        )]
        train, val, split = split_classification(rows, categories={"A", "B"})
        self.assertEqual({row["class"] for row in train}, {"A", "B"})
        self.assertEqual({row["class"] for row in val}, {"A", "B"})
        self.assertIn(sum(row in train for row in rows[:3]), {0, 3})
        rev = split_classification(rows[::-1])[2]
        self.assertEqual(split["validation_queries"], rev["validation_queries"])
        self.assertFalse(set(split["train_queries"]) & set(split["validation_queries"]))

    def test_classifier_rejects_bad_categories_conflicts_and_insufficient_groups(self):
        with self.assertRaisesRegex(ValueError, "непустой"):
            split_classification([])
        with self.assertRaisesRegex(ValueError, "активной схеме"):
            split_classification([{"text": "пример", "class": "X"}], categories={"A", "B"})
        with self.assertRaisesRegex(ValueError, "разные категории"):
            split_classification([{"text": "Текст", "class": "A"}, {"text": "текст", "class": "B"}])
        with self.assertRaisesRegex(ValueError, "двух независимых"):
            split_classification([{"text": "один", "class": "A"}, {"text": "два", "class": "B"}])

    def test_ner_reserves_rare_positives_and_preserves_known_negatives(self):
        labels = ["O", "B-PLACE", "I-PLACE"]
        rows = [bio("У моря", "O", "B-PLACE"), bio("у МОРЯ", "O", "B-PLACE"),
                bio("В горах", "O", "B-PLACE")]
        rows += [bio(f"фон {i}", "O", "O") for i in range(12)]
        train, val, metadata = split_ner(rows, labels)
        for part in (train, val):
            self.assertTrue(any("B-PLACE" in row["labels"] for row in part))
            self.assertTrue(any(set(row["labels"]) == {"O"} for row in part))
        self.assertEqual(len(train) + len(val), len(rows))
        self.assertFalse({training_phrase_key(row["text"]) for row in train}
                         & {training_phrase_key(row["text"]) for row in val})
        self.assertEqual(metadata, split_ner(rows, labels)[2])

    def test_ner_rejects_unknown_labels_invalid_i_counts_and_unconfirmed_layers(self):
        labels = ["O", "B-PLACE", "I-PLACE"]
        for record, message in ((bio("место", "I-PLACE"), "без начала"),
                                (bio("место", "B-OTHER"), "недопустимая"),
                                (bio("два слова", "B-PLACE"), "количество"),
                                (bio("место", "O") | {"annotated_entities": []}, "не подтверждена")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                split_ner([record], labels, entities={"PLACE"})
        with self.assertRaisesRegex(ValueError, "двух независимых"):
            split_ner([bio("место", "B-PLACE"), bio("МЕСТО", "B-PLACE"), bio("фон", "O")], labels)

    def test_minimal_cross_encoder_split_is_valid_and_checks_domain(self):
        rows = [{"query": text, "candidate": candidate, "label": label, "category": "A"}
                for text in ("один", "два") for candidate, label in (("да", 1), ("нет", 0))]
        self.assertEqual([len(part) for part in split_pairs(rows, categories={"A"})[:2]], [2, 2])
        with self.assertRaisesRegex(ValueError, "активной схеме"):
            split_pairs(rows, categories={"B"})
        with self.assertRaisesRegex(ValueError, "непустой"):
            split_pairs({})
        rows.append({"query": "фон", "candidate": "да", "label": 0, "category": "DOMAIN"})
        with self.assertRaisesRegex(ValueError, "активной схеме"):
            split_pairs(rows, categories={"A"})
        split_pairs(rows, categories={"A"}, negative_category="DOMAIN")
        rows[-1]["label"] = 1
        with self.assertRaisesRegex(ValueError, "фоновая категория"):
            split_pairs(rows, categories={"A"}, negative_category="DOMAIN")

    def test_gliner_repairs_coverage_when_random_split_misses_rare_types(self):
        examples = [{"key": f"query {i}", "category": "C",
                     "spans": {("RARE" if i < 2 else "COMMON", 0, 1): 1}} for i in range(14)]
        for seed in range(5):
            train, val = split_examples(examples, None, set(), seed, "slots")
            for part in (train, val):
                self.assertEqual({tag for row in part for tag, _, _ in row["spans"]}, {"RARE", "COMMON"})

    def test_invalid_web_dataset_creates_no_run_and_schedules_no_process(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "example.json"
            workspace = TrainingWorkspace(root, SimpleNamespace(categories={"A", "B"}, entities=[], list=list),
                                          example_paths=[source])
            rows = [{"text": text, "class": label} for text, label in
                    (("текст", "A"), ("текст", "B"), ("ещё один", "A"), ("ещё другой", "B"))]
            source.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
            reference = workspace.catalog()[0]["id"]
            with patch.object(workspace, "missing_dependencies", return_value=[]), \
                    patch("infrastructure.web_workspace.Thread") as thread:
                with self.assertRaisesRegex(ValueError, "разные категории"):
                    workspace.start("classifier", reference, 1, "base")
                thread.assert_not_called()
                self.assertFalse((root / "models").exists())

    def test_gliner_failed_preflight_keeps_training_dir_and_cuda_untouched(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            sample = root / "prepared"
            sample.mkdir()
            payload = b"[]"
            files = {"intents.json": payload, "report.json": payload, "schema.py": b"",
                     "manifest.json": json.dumps({"inputs": {},
                         "artifacts": {name: sha256(payload).hexdigest()
                                       for name in ("intents.json", "report.json")}}).encode()}
            for name, value in files.items():
                (sample / name).write_bytes(value)
            profile = SimpleNamespace(id="test", training_dir=root / "models")
            data = SimpleNamespace(profile=profile, job=lambda _: {"id": "test"},
                                   available_artifacts=lambda _: files, artifact=lambda _, name: sample / name)
            workspace = SchemaTrainingWorkspace(root, data)
            service = unittest.mock.Mock()
            service.command.side_effect = lambda script, *args: [script, *map(str, args)]
            service.env.return_value = {}
            with patch("infrastructure.schema_workspace.subprocess.run",
                       return_value=SimpleNamespace(returncode=1, stderr="Empty intent dataset", stdout="")) as run:
                options = {"filename": "intents.json", "task": "gliner-intents", "preparation_id": "test"}
                with self.assertRaisesRegex(ValueError, "Empty intent dataset"):
                    workspace._launch_gliner(service, options, 1, {})
                self.assertIn("--validate-only", run.call_args.args[0])
            service.start_training.assert_not_called()
            self.assertFalse(profile.training_dir.exists())

    def test_ner_evaluation_uses_compatible_current_run_and_checks_holdout(self):
        from active_fixture import install

        with TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "source"
            folder.mkdir()
            (folder / "schema.py").write_text(
                "from domain.entities import Category,Entity,Frame,SlotDescription\n"
                "CLASS_SCHEMA=[Frame([SlotDescription(Entity('PLACE'))],Category('F',['пример'], 'фрейм'))]\n",
                encoding="utf-8",
            )
            install(root, folder, "evaluation")
            for run, tags, completed in (
                ("valid", ["O", "B-PLACE", "I-PLACE"], "2026-01-01T00:00:00+00:00"),
                ("new-invalid", ["O", "B-OTHER", "I-OTHER"], "2026-02-01T00:00:00+00:00"),
            ):
                model = root / "models/domains/evaluation/runs" / run / "model"
                model.mkdir(parents=True)
                (model / "model.safetensors").touch()
                (model / "config.json").write_text(json.dumps({"id2label": dict(enumerate(tags))}))
                (model.parent / "run.json").write_text(json.dumps(
                    {"domain_id": "evaluation", "id": run, "task": "PLACE", "status": "done",
                     "completed_at": completed}))
            evaluation = NerEvaluationInputs(root)
            path, slot, provenance = evaluation.model("PLACE")
            self.assertEqual(provenance["run_id"], "valid")
            self.assertIn("предыдущая", provenance["warning"])
            with self.assertRaisesRegex(ValueError, "не объявлена"):
                evaluation.model("OTHER")
            holdout = root / "holdout.json"
            holdout.write_text(json.dumps([bio("место", "B-PLACE")]), encoding="utf-8")
            (path.parent / "dataset.json").write_text(json.dumps([bio("МЕСТО", "B-PLACE")]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "совпадают с данными обучения"):
                evaluation.holdout("PLACE", slot, path, holdout)
