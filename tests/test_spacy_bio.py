"""Регрессии общего BIO-NLP на настоящей русской модели, без обучения BERT."""
import json
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from framework_domain.entity_types import Category, Entity, EntityValue, Frame, SlotDescription
from infrastructure.bio_provenance import pipeline_fingerprint
from infrastructure.name_normalization import get_morph
from infrastructure.spacy_bio import SpacyBioContext, get_bio_context, load_spacy
from scripts.generate_frame_bio import generate
from tools.data_generation.domain.bio_tagger import BioTagger


def make_frame(name, value, synonyms=()):
    entity = Entity(name, values=[EntityValue(value, synonyms=list(synonyms))])
    return Frame(slots=[SlotDescription(entity)], category=Category("EXAMPLE"))


class SpacyBioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nlp = load_spacy("ru_core_news_lg")

    def tag(self, text, frame):
        return BioTagger(use_codes=False, morph_analyzer=get_morph(),
                         context_tagger=SpacyBioContext(self.nlp)).tag_frame(text, frame)

    def test_confirmed_synonym_forms_share_canonical_value_with_arbitrary_slot_names(self):
        cases = [("CUSTOM_BODY", "стопа", "ступня", "Боль в ступне", "ступне"),
                 ("GOODS", "автомобиль", "машина", "Расскажи о машине", "машине")]
        for name, value, alias, text, mention in cases:
            with self.subTest(name=name):
                record, audit = self.tag(text, make_frame(name, value, [alias]))
                match = next(row for row in audit["matches"] if row["text"] == mention)
                self.assertEqual(match["values"], [value])
                self.assertEqual(match["entity"], name)
                self.assertIn("B-" + name, record.labels)

    def test_unlisted_semantic_relations_are_suggestions_in_different_domains(self):
        for name, value, text, mention in [("CUSTOM_BODY", "стопа", "Боль в ступне", "ступне"),
                                           ("GOODS", "автомобиль", "Нужна машина", "машина"),
                                           ("ACTION", "приобрести", "Хочу купить", "купить")]:
            with self.subTest(name=name):
                record, audit = self.tag(text, make_frame(name, value))
                proposals = [row for row in audit["semantic_suggestions"] if row["text"] == mention]
                self.assertTrue(proposals, audit)
                self.assertEqual(proposals[0]["alternatives"][0]["value"], value)
                self.assertTrue(all(label == "O" for label in record.labels))
                self.assertTrue(audit["needs_review"])

    def test_context_rejects_exact_homonym_without_changing_source_words(self):
        record, audit = self.tag("Она пила воду.", make_frame("TOOL", "пила"))
        self.assertEqual(record.labels, ["O"] * 4)
        self.assertTrue(audit["context_conflicts"])
        record, audit = self.tag("Острая пила лежит.", make_frame("TOOL", "пила"))
        self.assertIn("B-TOOL", record.labels)

    def test_verb_synonym_forms_and_imperatives_work_in_generic_slots(self):
        record, audit = self.tag("Он купил книгу", make_frame("ACTION", "приобрести", ["купить"]))
        self.assertIn("B-ACTION", record.labels)
        self.assertEqual(audit["matches"][0]["values"], ["приобрести"])
        record, audit = self.tag("Расскажи о книге", make_frame("COMMAND", "описание", ["расскажи"]))
        self.assertEqual(record.labels[0], "B-COMMAND")
        self.assertEqual(audit["context_conflicts"], [])

    def test_punctuation_repeated_mentions_and_whitespace_preserve_offsets(self):
        text = "🦶 «ступне»,\t  ступнями!"
        record, audit = self.tag(text, make_frame("PART", "стопа", ["ступня"]))
        self.assertEqual(record.tokens, re.findall(r"\w+|[^\w\s]", text))
        self.assertEqual([row["text"] for row in audit["matches"]], ["ступне", "ступнями"])
        for row in audit["matches"]:
            self.assertEqual(text[row["start"]:row["end"]], row["text"])

    def test_known_names_are_not_replaced_by_vector_neighbours(self):
        frame = make_frame("GOODS", "автомобиль", ["машина"])
        record, audit = self.tag("машина", frame)
        self.assertEqual(record.labels, ["B-GOODS"])
        self.assertEqual(audit["semantic_suggestions"], [])

    def test_suggestions_use_only_current_frame_and_respect_fixed_value(self):
        entity = Entity("PART", values=[EntityValue("стопа"), EntityValue("локоть")])
        frame = Frame(slots=[SlotDescription(entity)], category=Category("EXAMPLE"),
                      slot_rules={"PART": {"fixed_value": "локоть"}})
        _, audit = self.tag("Боль в ступне", frame)
        options = [option for row in audit["semantic_suggestions"] for option in row["alternatives"]]
        self.assertTrue(all(option["value"] == "локоть" for option in options))
        _, empty = self.tag("Боль в ступне", Frame(slots=[], category=Category("OTHER")))
        self.assertEqual(empty["semantic_suggestions"], [])

    def test_unknown_word_does_not_receive_an_arbitrary_entity(self):
        record, audit = self.tag("абракадаброзавр", make_frame("ITEM", "автомобиль"))
        self.assertEqual(record.labels, ["O"])
        self.assertEqual(audit["semantic_suggestions"], [])
        self.assertTrue(audit["needs_review"])

    def test_single_word_is_not_a_semantic_match_for_a_qualified_phrase(self):
        _, audit = self.tag("платёж", make_frame("PAYMENT_STATE", "отсутствует", ["платежа больше нет"]))
        alternatives = [option for row in audit["semantic_suggestions"] for option in row["alternatives"]]
        self.assertFalse(any(option["alias"] == "платежа больше нет" for option in alternatives))

    def test_dictionary_compound_and_adverbial_states_survive_news_model_errors(self):
        record, audit = self.tag("Покажи фото ели сибирской летом", make_frame("PLANT", "ель сибирская", ["ели сибирской", "ели"]))
        self.assertEqual(record.labels[2:4], ["B-PLANT", "I-PLANT"])
        self.assertEqual(audit["context_conflicts"], [])
        for text in ["Справа", "Сидя", "Стоя", "Лёжа"]:
            with self.subTest(text=text):
                record, audit = self.tag(text, make_frame("STATE", text))
                self.assertEqual(record.labels, ["B-STATE"])

    def test_rare_name_and_different_hyphen_tokenization_keep_dictionary_fallback(self):
        text = "около Железногорска-Илимского"
        record, audit = self.tag(text, make_frame("PLACE", "Железногорск-Илимский"))
        self.assertEqual(record.labels, ["O", "B-PLACE", "I-PLACE", "I-PLACE"])
        self.assertEqual(audit["matches"][0]["text"], "Железногорска-Илимского")

    def test_unconfirmed_synonym_is_not_exported_for_training(self):
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, {"BIO_NLP_BACKEND": "spacy", "BIO_SPACY_MODEL": "ru_core_news_lg", "BIO_SEMANTIC_DIAGNOSTICS": "1"}):
            root = Path(temporary)
            schema = root / "schema.py"
            schema.write_text(
                "from domain.entities import Category, Entity, EntityValue, Frame, SlotDescription\n"
                "E = Entity('CUSTOM_SLOT', values=[EntityValue('стопа')])\n"
                "CLASS_SCHEMA = [Frame(slots=[SlotDescription(E)], category=Category('X', phrases=['стопа', 'ступня']))]\n",
                encoding="utf-8")
            summary = generate(root / "result", schema_path=schema)
            ready = json.loads((root / "result/dataset_CUSTOM_SLOT.json").read_text(encoding="utf-8"))
            self.assertEqual([row["text"] for row in ready], ["стопа"])
            self.assertEqual(summary["needs_review"], 1)
            report = json.loads((root / "result/annotation_report.json").read_text(encoding="utf-8"))
            self.assertTrue(report["records"][1]["semantic_suggestions"])
            self.assertEqual(report["nlp"]["backend"], "spacy")
            # После подтверждения связи те же слова попадают в готовый BIO.
            schema.write_text(schema.read_text(encoding="utf-8").replace("EntityValue('стопа')", "EntityValue('стопа', synonyms=['ступня'])"), encoding="utf-8")
            accepted = generate(root / "accepted", schema_path=schema)
            self.assertEqual(accepted["dictionary_checked"], 2)

    def test_missing_model_has_actionable_error_and_no_silent_fallback(self):
        with self.assertRaisesRegex(ValueError, "requirements.txt"):
            load_spacy("ru_nonexistent_bio_model")

    def test_backend_changes_invalidate_prepared_bio(self):
        with patch.dict(os.environ, {"BIO_NLP_BACKEND": "pymorphy3"}):
            baseline = pipeline_fingerprint()
            self.assertIsNone(get_bio_context())
        with patch.dict(os.environ, {"BIO_NLP_BACKEND": "spacy", "BIO_SPACY_MODEL": "ru_core_news_lg"}):
            self.assertNotEqual(baseline, pipeline_fingerprint())


if __name__ == "__main__":
    unittest.main()
