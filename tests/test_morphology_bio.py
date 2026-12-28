"""Контроль BIO без заранее перечисленных падежных синонимов."""
import re
import unittest

from framework_domain.entity_types import Category, Entity, EntityCode, EntityValue, Frame, SlotDescription
from infrastructure.name_normalization import get_morph
from tools.data_generation.domain.bio_tagger import BioTagger


def entity(name, value, synonyms=()):
    return Entity(name, values=[EntityValue(value, synonyms=list(synonyms))])


def frame(*entities):
    return Frame(slots=[SlotDescription(item) for item in entities], category=Category("test"))


class MorphologyBioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.morph = get_morph()

    def setUp(self):
        self.tagger = BioTagger(use_codes=False, morph_analyzer=self.morph)

    def test_compound_name_inflections_without_any_synonyms(self):
        species = entity("OBJECT_NAME", "байкальская нерпа")
        for text in ["байкальской нерпы", "байкальской нерпе", "байкальскую нерпу",
                     "байкальской нерпой", "байкальскими нерпами"]:
            with self.subTest(text=text):
                record, audit = self.tagger.tag_frame(text, frame(species))
                self.assertEqual(record.labels, ["B-OBJECT_NAME", "I-OBJECT_NAME"])
                self.assertEqual(record.tokens, text.split())
                self.assertEqual(audit["matches"][0]["method"], "morphology")
                self.assertFalse(audit["needs_review"])

    def test_inflected_short_alias_requires_real_synonym(self):
        species = entity("OBJECT_NAME", "байкальская нерпа")
        annotation, audit = self.tagger.tag_frame("нерпою", frame(species))
        self.assertEqual(annotation.labels, ["O"])
        self.assertTrue(audit["needs_review"])
        species.values[0].synonyms.append("нерпа")
        annotation, audit = BioTagger(use_codes=False, morph_analyzer=self.morph).tag_frame("нерпою", frame(species))
        self.assertEqual(annotation.labels, ["B-OBJECT_NAME"])
        self.assertEqual(audit["matches"][0]["values"], ["байкальская нерпа"])

    def test_morphology_of_modality_object_type_and_feature(self):
        cases = [
            ("информацию", entity("MODALITY", "текст", ["информация"])),
            ("животных", entity("OBJECT_TYPE", "фауна", ["животное"])),
            ("цветущего", entity("FEATURE", "цветение", ["цветущий"])),
        ]
        for text, item in cases:
            with self.subTest(text=text):
                record, audit = self.tagger.tag_frame(text, frame(item))
                self.assertEqual(record.labels, ["B-" + item.name])
                self.assertEqual(audit["matches"][0]["method"], "morphology")

    def test_unlisted_instrumental_and_hyphenated_place_keep_exact_offsets(self):
        location = entity("LOCATION", "Железногорск-Илимский")
        text = "около Железногорска-Илимского!"
        record, audit = self.tagger.tag_frame(text, frame(location))
        self.assertEqual(record.labels, ["O", "B-LOCATION", "I-LOCATION", "I-LOCATION", "O"])
        match = audit["matches"][0]
        self.assertEqual(text[match["start"]:match["end"]], "Железногорска-Илимского")

    def test_geographical_adjective_does_not_become_city(self):
        location = entity("LOCATION", "Байкальск", ["Байкальском"])
        for text in ["байкальская", "байкальской", "байкальскую", "байкальский"]:
            with self.subTest(text=text):
                record, audit = self.tagger.tag_frame(text, frame(location))
                self.assertEqual(record.labels, ["O"])
                self.assertFalse(audit["matches"])
        record, audit = self.tagger.tag_frame("Байкальском", frame(location))
        self.assertEqual(record.labels, ["B-LOCATION"])
        self.assertEqual(audit["matches"][0]["method"], "exact")

    def test_species_and_real_city_do_not_overlap(self):
        names = entity("OBJECT_NAME", "байкальская нерпа")
        places = entity("LOCATION", "Байкальск", ["Байкальском"])
        text = "байкальской нерпе около Байкальска"
        record, audit = self.tagger.tag_frame(text, frame(names, places))
        self.assertEqual(record.labels, ["B-OBJECT_NAME", "I-OBJECT_NAME", "O", "B-LOCATION"])
        self.assertEqual([match["text"] for match in audit["matches"]], ["байкальской нерпе", "Байкальска"])

    def test_long_morphological_name_wins_over_exact_short_alias(self):
        names = entity("OBJECT_NAME", "байкальская нерпа", ["нерпе"])
        record, audit = self.tagger.tag_frame("байкальской нерпе", frame(names))
        self.assertEqual(record.labels, ["B-OBJECT_NAME", "I-OBJECT_NAME"])
        self.assertEqual(len(audit["matches"]), 1)
        self.assertEqual(audit["matches"][0]["method"], "morphology")

    def test_exact_evidence_wins_over_morphology_for_same_interval(self):
        names = entity("OBJECT_NAME", "лиса")
        feature = entity("FEATURE", "лисы")
        record, audit = self.tagger.tag_frame("лисы", frame(names, feature))
        self.assertEqual(record.labels, ["B-FEATURE"])
        self.assertFalse(audit["ambiguities"])

    def test_cross_entity_morphological_ambiguity_requires_review(self):
        names = entity("OBJECT_NAME", "лиса")
        feature = entity("FEATURE", "лиса")
        record, audit = self.tagger.tag_frame("лисе", frame(names, feature))
        self.assertEqual(record.labels, ["O"])
        self.assertTrue(audit["ambiguities"])
        self.assertTrue(audit["needs_review"])

    def test_similar_spelling_and_unknown_species_are_not_guessed(self):
        names = entity("OBJECT_NAME", "байкальская нерпа", ["нерпа"])
        for text in ["байкальской выдре", "нерпочка", "омлет"]:
            with self.subTest(text=text):
                record, audit = self.tagger.tag_frame(text, frame(names))
                self.assertTrue(all(label == "O" for label in record.labels))
                self.assertTrue(audit["needs_review"])

    def test_source_text_punctuation_and_repeated_mentions_preserved(self):
        names = entity("OBJECT_NAME", "байкальская нерпа", ["нерпа"])
        text = "«байкальской нерпе», нерпой."
        record, audit = self.tagger.tag_frame(text, frame(names))
        self.assertEqual(record.tokens, re.findall(r"\w+|[^\w\s]", text))
        self.assertEqual(record.labels, ["O", "B-OBJECT_NAME", "I-OBJECT_NAME", "O", "O", "B-OBJECT_NAME", "O"])
        for match in audit["matches"]:
            self.assertEqual(text[match["start"]:match["end"]], match["text"])

    def test_request_words_stay_o_without_bogus_entities(self):
        names = entity("OBJECT_NAME", "нерпа")
        text = "Хочу узнать, чем питается нерпа"
        record, audit = self.tagger.tag_frame(text, frame(names))
        self.assertEqual(record.labels, ["O", "O", "O", "O", "O", "B-OBJECT_NAME"])
        self.assertFalse(audit["needs_review"])

    def test_rare_exact_names_are_not_replaced_by_morphological_guesses(self):
        names = entity("OBJECT_NAME", "шлемник байкальский")
        record, audit = self.tagger.tag_frame("шлемник байкальский", frame(names))
        self.assertEqual(record.labels, ["B-OBJECT_NAME", "I-OBJECT_NAME"])
        self.assertEqual(audit["matches"][0]["method"], "exact")

    def test_unlikely_noun_parse_does_not_turn_verb_into_entity(self):
        names = entity("OBJECT_NAME", "сталь")
        record, audit = self.tagger.tag_frame("они стали работать", frame(names))
        self.assertEqual(record.labels, ["O", "O", "O"])
        self.assertFalse(audit["matches"])

    def test_catalogue_fragment_does_not_absorb_leading_preposition(self):
        names = Entity("OBJECT_NAME", values=[EntityValue("байкальская нерпа"),
                                              EntityValue("о байкальской нерпе")])
        record, audit = self.tagger.tag_frame("о байкальской нерпе", frame(names))
        self.assertEqual(record.labels, ["O", "B-OBJECT_NAME", "I-OBJECT_NAME"])
        self.assertEqual(audit["matches"][0]["text"], "байкальской нерпе")

    def test_legacy_tag_and_value_codes_stay_compatible(self):
        names = Entity("OBJECT_NAME", values=[EntityValue("нерпа", EntityCode("NERPA"))])
        tagger = BioTagger({"OBJECT_NAME":names}, use_codes=True, morph_analyzer=self.morph)
        self.assertEqual(tagger.tag("нерпа", {"OBJECT_NAME":"нерпа"}).labels, ["B-OBJECT_NAME_NERPA"])


if __name__ == "__main__":
    unittest.main()
