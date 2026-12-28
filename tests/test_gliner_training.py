import importlib.util
from collections import Counter
from pathlib import Path
import re
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from framework_domain.entity_types import Entity, EntityCode, EntityValue, InstructionDescription, SlotDescription, SlotValue
from scripts.train_gliner import prepare_examples, split_examples, validation_loss, validation_score


def words(text):
    return ((match.group(), match.start(), match.end()) for match in re.finditer(r"\w+|\S", text))


LIMITS = {"max_len": 768, "max_types": 30}


class GLiNERTrainingDataTests(unittest.TestCase):
    def test_exact_intent_labels_and_whole_phrase_required(self):
        labels = {"First": "a", "Second": "b"}
        audit = [{"text": "Test 22!", "categories": ["a"], "dataset_index": 0}]
        row = {"tokenized_text": ["Test", "22", "!"], "ner": [[0, 2, "First"]], "negatives": ["Second"]}
        self.assertEqual(prepare_examples([row], audit, words, labels, LIMITS, "intents")[0]["key"], "test 22!")
        for change in ({"ner": [[1, 2, "First"]]}, {"negatives": []}, {"label": list(labels)}):
            with self.assertRaises(ValueError):
                prepare_examples([row | change], audit, words, labels, LIMITS, "intents")

    def test_only_confirmed_negative_layers_are_valid(self):
        labels = {"NUM": "NUM", "DATE": "DATE"}
        audit = [{"text": "№ 22", "category": "a", "dataset_index": 0,
                  "layers": {"NUM": {"active": True, "status": "MATCHED", "spans": [[2, 4]]},
                             "DATE": {"active": False, "status": "UNKNOWN", "spans": []}}}]
        row = {"tokenized_text": ["№", "22"], "ner": [[1, 1, "NUM"]], "negatives": []}
        self.assertEqual(prepare_examples([row], audit, words, labels, LIMITS, "slots")[0]["active"], {"NUM"})
        with self.assertRaisesRegex(ValueError, "verified negatives"):
            prepare_examples([row | {"negatives": ["DATE"]}], audit, words, labels, LIMITS, "slots")

    def test_slot_modes_keep_original_prompts_and_normalize_canonical_values(self):
        from infrastructure.ml.transformers_adapters import GLiNERSlotExtractor

        otter = EntityValue("нерпа", EntityCode("SEAL"), ["тюлень"])
        slot = SlotDescription(Entity("ANIMAL", values=[otter], description=[
            InstructionDescription("дикий тюлень", 2), InstructionDescription("животное"),
        ]))
        adapter = GLiNERSlotExtractor.__new__(GLiNERSlotExtractor)
        adapter.threshold = 0.45
        text = "Вот тюлень"

        def result(label):
            return [{"label": label, "start": 4, "end": 10, "text": "unused", "score": 0.876}]

        for config in (SimpleNamespace(), SimpleNamespace(slot_label_mode="instructions")):
            adapter.model = SimpleNamespace(config=config)
            with patch.object(adapter.model, "predict_entities", create=True, return_value=result("дикий тюлень")) as predict:
                self.assertEqual(adapter.extract(text, slot), [SlotValue("нерпа", "тюлень", slot, 0.88, 4, 10)])
            predict.assert_called_once_with(text, ["дикий тюлень", "животное"], threshold=0.45)

        adapter.model.config.slot_label_mode = "entity_name"
        with patch.object(adapter.model, "predict_entities", create=True, return_value=result("ANIMAL")) as predict:
            self.assertEqual(adapter.extract(text, slot), [SlotValue("нерпа", "тюлень", slot, 0.88, 4, 10)])
        predict.assert_called_once_with(text, ["ANIMAL"], threshold=0.45, flat_ner=False)
        self.assertEqual(slot.entity.values[0].entity_code.code, "SEAL")

        open_slot = SlotDescription(Entity("OPEN"))
        with patch.object(adapter.model, "predict_entities", create=True, return_value=result("OPEN")) as predict:
            self.assertEqual(adapter.extract(text, open_slot), [SlotValue("тюлень", "тюлень", open_slot, 0.88, 4, 10)])
        predict.assert_called_once_with(text, ["OPEN"], threshold=0.45, flat_ner=False)

    @unittest.skipUnless(importlib.util.find_spec("gliner"), "Requires GLiNER")
    def test_validation_extracts_each_active_slot_once_and_checks_type_and_boundaries(self):
        slots = {name: SlotDescription(Entity(name)) for name in ("FIRST", "SECOND", "UNKNOWN")}
        rows = [{"text": "один два", "active": {"FIRST", "SECOND"},
                 "spans": Counter({("FIRST", 0, 4): 1, ("FIRST", 5, 8): 1})}]
        actual = [
            [SlotValue("один", "один", slots["FIRST"], 0.9, 0, 4),
             SlotValue("дв", "дв", slots["FIRST"], 0.9, 5, 7)],
            [SlotValue("два", "два", slots["SECOND"], 0.9, 5, 8)],
        ]
        model = SimpleNamespace(eval=lambda: None)
        with patch("infrastructure.ml.transformers_adapters.GLiNERSlotExtractor") as extractor:
            calls = extractor.return_value.extract
            calls.side_effect = actual
            self.assertEqual(validation_score(model, "slots", rows, slots, slots), 0.4)
        self.assertEqual([call.args for call in calls.call_args_list],
                         [("один два", slots["FIRST"]), ("один два", slots["SECOND"])])

    def test_saved_split_groups_duplicates_and_rejects_independent_overlap(self):
        texts = ["a1", "a1", "a2", "b1", "b2"]
        rows = [{"key": text, "category": text[0], "spans": {(text[0], 0, 2): 1}} for text in texts]
        train, val = split_examples(rows, ["A1", "b1"], {"independent"}, 42, "intents")
        self.assertEqual([row["key"] for row in train], ["a2", "b2"])
        self.assertEqual([row["key"] for row in val], ["a1", "a1", "b1"])
        with self.assertRaisesRegex(ValueError, "independent test"):
            split_examples(rows, ["a1", "b1"], {"b2"}, 42, "intents")

    def test_generated_split_is_reproducible_and_covers_each_label(self):
        rows = [{"key": f"{label}{n}", "category": label, "spans": {(label, 0, 2): 1}}
                for label in ("a", "b") for n in range(10)]
        train, val = split_examples(rows, None, set(), 42, "intents")
        self.assertEqual((len(train), len(val)), (16, 4))
        self.assertEqual({row["category"] for row in val}, {"a", "b"})
        reversed_train, reversed_val = split_examples(list(reversed(rows)), None, set(), 42, "intents")
        self.assertEqual({row["key"] for row in train}, {row["key"] for row in reversed_train})
        self.assertEqual({row["key"] for row in val}, {row["key"] for row in reversed_val})

    def test_validation_loss_uses_active_targets_independent_of_micro_batch(self):
        import torch

        class FakeModel:
            config = SimpleNamespace(loss_alpha=0.75, loss_gamma=0)
            device = torch.device("cpu")

            def eval(self):
                return self

            def __call__(self, losses, **unused):
                if not torch.is_inference_mode_enabled():
                    raise AssertionError("Validation loss must run without gradients")
                return SimpleNamespace(loss=losses.sum())

        examples = [{"row": {"tokenized_text": ["x", "y"], "loss": 3.0}, "active": {"A", "B"}},
                    {"row": {"tokenized_text": ["z"], "loss": 1.0}, "active": {"C"}}]

        def collator(rows):
            return {"losses": torch.tensor([row["loss"] for row in rows])}

        for batch in (1, 2):
            self.assertAlmostEqual(validation_loss(FakeModel(), collator, examples, batch, "fp32"), 4 / 15)

    @unittest.skipUnless(importlib.util.find_spec("gliner"), "Requires GLiNER")
    def test_evaluator_uses_two_independent_checkpoints_or_one_shared_checkpoint(self):
        from domains.documents.evaluate_gliner import load_adapters

        class FakeModel:
            def to(self, device):
                self.device = device
                return self

            def eval(self):
                return self

        for same in (True, False):
            intent, slots = Path("intent"), Path("intent" if same else "slots")
            with patch("gliner.GLiNER.from_pretrained", side_effect=lambda path, **kwargs: FakeModel()) as load:
                classifier, extractor, _ = load_adapters(intent, ["label"], slot_snapshot=slots)
            self.assertEqual(load.call_count, 1 if same else 2)
            self.assertEqual([call.args[0] for call in load.call_args_list],
                             [str(slots)] if same else [str(slots), str(intent)])
            self.assertEqual((classifier.threshold, extractor.threshold), (0.0, 0.45))
            self.assertEqual(classifier.model is extractor.model, same)
