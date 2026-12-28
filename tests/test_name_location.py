"""Regressions for biological names mistaken for geographical locations.

Run from va1: python -m unittest discover -s tests -p test_name_location.py -v
The tests use controlled NER predictions and the real catalogue/morphology.
"""
import unittest

from application.use_cases import AnalyzeTicketSchemaDrivenUseCase
from domain.entities import (
    Entity, EntityValue, SlotDescription, SlotValue,
    E_LOCATION, E_OBJECT_NAME, S_LOCATION, S_OBJECT_NAME,
)
from infrastructure.extractors import SmartEntityExtractor
from infrastructure.name_disambiguation import fallback_locations, filter_name_spans, location_input
from infrastructure.name_normalization import match_known_name
from infrastructure.schema_repository import InMemorySchemaRepository
from infrastructure.ecoassistant_postprocessor import EcoSlotPostprocessor, cleanup_slots, ecological_extraction_policies


def candidate(text, raw, description, score=0.9, occurrence=0):
    start = text.index(raw, occurrence)
    return SlotValue(raw, raw, description, score, start, start + len(raw))


class NameNormalizationTests(unittest.TestCase):
    def test_geographical_adjective_is_not_lake_or_city(self):
        locations = Entity("LOCATION", values=[EntityValue("Байкал"), EntityValue("Байкальск")])
        for word in ["байкальская", "байкальской", "байкальскую", "байкальский"]:
            with self.subTest(word=word):
                self.assertIsNone(match_known_name(word, locations))

    def test_real_city_and_lake_inflections_remain_distinct(self):
        locations = Entity("LOCATION", values=[EntityValue("Байкал"), EntityValue("Байкальск")])
        self.assertEqual(match_known_name("Байкальске", locations).value, "Байкальск")
        self.assertEqual(match_known_name("Байкале", locations).value, "Байкал")

    def test_species_inflection_is_normalized(self):
        self.assertEqual(match_known_name("байкальскую нерпу", E_OBJECT_NAME).value,
                         "байкальская нерпа")

    def test_uncommon_botanical_noun_is_not_lemmatized_as_a_verb(self):
        text = "Что известно о шлемнике байкальском?"
        masked = location_input(text)
        self.assertNotIn("шлемнике", masked)
        self.assertNotIn("байкальском", masked)
        self.assertEqual(len(masked), len(text))

    def test_unknown_species_is_not_replaced_with_similar_known_species(self):
        small_dictionary = Entity("OBJECT_NAME", values=[EntityValue("байкальская нерпа"), EntityValue("байкальский омуль")])
        self.assertIsNone(match_known_name("байкальский хариус", small_dictionary))

    def test_unknown_city_is_not_replaced_with_shorter_known_place(self):
        small_dictionary = Entity("LOCATION", values=[EntityValue("Байкал")])
        self.assertIsNone(match_known_name("Северобайкальск", small_dictionary))

    def test_second_normalization_does_not_restore_fuzzy_error(self):
        text = "Где находится Северобайкальск?"
        class Extractor:
            def extract(self, text, slot):
                value = candidate(text, "Северобайкальск", slot)
                value.text_value = "Байкал"  # Simulate an unsafe upstream normalization.
                return [value]
        result = SmartEntityExtractor(Extractor())(text, S_LOCATION)
        self.assertEqual(result[0].text_value, "Северобайкальск")


class SourceSpanTests(unittest.TestCase):
    def test_species_is_hidden_and_real_city_offsets_are_unchanged(self):
        text = "Байкальская нерпа встречается около Байкальска"
        masked = location_input(text)
        self.assertEqual(len(masked), len(text))
        self.assertNotIn("нерпа", masked)
        start = text.rindex("Байкальска")
        self.assertEqual(masked[start:], text[start:])

    def test_case_inflections_quotes_and_catalogue_names(self):
        for phrase in ["байкальскую нерпу", "БАЙКАЛЬСКОЙ НЕРПЫ", "фиалку иркутскую"]:
            text = f"Покажи «{phrase}» возле Иркутска"
            with self.subTest(text=text):
                self.assertNotIn(phrase, location_input(text))
                self.assertIn("Иркутска", location_input(text))

    def test_real_city_alone_is_not_hidden(self):
        for text in ["Какие животные в Байкальске?", "Покажи Байкал", "Что есть в Северобайкальске?"]:
            with self.subTest(text=text):
                self.assertEqual(location_input(text), text)

    def test_dictionary_synonym_is_protected(self):
        self.assertEqual(location_input("Покажи нерпу"), "Покажи      ")

    def test_location_inside_species_is_rejected_even_with_high_score(self):
        text = "Байкальская нерпа у Иркутска"
        slots = [candidate(text, "Байкальская", S_LOCATION, 0.999),
                 candidate(text, "Иркутска", S_LOCATION, 0.8)]
        self.assertEqual([s.raw_text for s in filter_name_spans(text, slots, "LOCATION")],
                         ["Иркутска"])

    def test_subword_city_inside_adjective_is_rejected(self):
        text = "байкальская нерпа"
        slot = candidate(text, "байкальск", S_LOCATION)
        self.assertEqual(filter_name_spans(text, [slot], "LOCATION"), [])

    def test_source_word_required_when_offsets_are_missing(self):
        slot = SlotValue("Байкальск", "байкальск", S_LOCATION, 0.99)
        self.assertEqual(filter_name_spans("байкальская нерпа", [slot], "LOCATION"), [])

    def test_offsets_must_match_original_words(self):
        slot = SlotValue("Байкальск", "Байкальск", S_LOCATION, 0.99, 0, 7)
        self.assertEqual(filter_name_spans("Иркутск", [slot], "LOCATION"), [])

    def test_repeated_word_outside_species_is_preserved(self):
        text = "Покажи фиалку иркутскую возле посёлка Иркутская"
        slots = [candidate(text, "иркутскую", S_LOCATION),
                 candidate(text, "Иркутская", S_LOCATION)]
        actual = filter_name_spans(text, slots, "LOCATION")
        self.assertEqual([s.raw_text for s in actual], ["Иркутская"])

    def test_unknown_geographical_name_is_not_blocked_by_whitelist(self):
        text = "Нерпа около Нового Места"
        actual = filter_name_spans(text, [candidate(text, "Нового Места", S_LOCATION)], "LOCATION")
        self.assertEqual(len(actual), 1)

    def test_known_place_is_not_an_object_name(self):
        text = "Какие растения на Ольхоне?"
        self.assertEqual(filter_name_spans(
            text, [candidate(text, "Ольхоне", S_OBJECT_NAME)], "OBJECT_NAME"), [])

    def test_missed_city_can_be_recovered_from_geographical_noun_and_preposition(self):
        text = "Какие растения встречаются в Иркутске?"
        actual = fallback_locations(text, S_LOCATION)
        self.assertEqual([s.raw_text for s in actual], ["Иркутске"])

    def test_fallback_does_not_turn_adjectives_or_species_into_locations(self):
        for text in ["Расскажи о шлемнике байкальском", "Покажи байкальскую нерпу",
                     "Расскажи о байкальской нерпе", "Что известно о байкальском?"]:
            with self.subTest(text=text):
                self.assertEqual(fallback_locations(text, S_LOCATION), [])


def eco_extractor(adapter):
    return SmartEntityExtractor(adapter, ecological_extraction_policies())


class PipelineTests(unittest.TestCase):
    def test_object_cleanup_keeps_value_and_offsets_consistent(self):
        text = "Покажи байкальскую  нерпу зимой"
        slot = candidate(text, "байкальскую  нерпу зимой", S_OBJECT_NAME)
        frame = InMemorySchemaRepository().get_frame("О3")
        actual = cleanup_slots(frame, [slot])
        obj = next(s for s in actual if s.description.entity.name == "OBJECT_NAME")
        self.assertEqual(obj.raw_text, "байкальскую  нерпу")
        self.assertEqual(obj.text_value, "байкальская нерпа")
        self.assertEqual(text[obj.start:obj.end], obj.raw_text)

    def test_o5_selects_real_place_after_rejecting_species_adjective(self):
        text = "Где встречается байкальская нерпа рядом с Иркутском?"
        class Classifier:
            def classify(self, text):
                return "О5", 1.0
        class Extractor:
            def extract(self, model_text, slot):
                if slot.entity.name == "OBJECT_NAME":
                    return [candidate(text, "байкальская нерпа", slot)]
                if slot.entity.name == "LOCATION":
                    return [candidate(text, "байкальская", slot, 0.99),
                            candidate(text, "Иркутском", slot, 0.8)]
                return []
        use_case = AnalyzeTicketSchemaDrivenUseCase(
            Classifier(), eco_extractor(Extractor()), InMemorySchemaRepository(),
            EcoSlotPostprocessor())
        result = use_case.execute(text)
        slots = {s.description.entity.name: s.text_value for s in result.specific_slots}
        self.assertEqual(slots["OBJECT_NAME"], "байкальская нерпа")
        self.assertEqual(slots["LOCATION"], "Иркутск")
        self.assertEqual(slots["MODALITY"], "гео")
        self.assertEqual(slots["OBJECT_TYPE"], "фауна")

    def test_species_protection_does_not_require_object_ner_success(self):
        text = "Байкальская нерпа"
        class Extractor:
            def extract(self, model_text, slot):
                return [candidate(text, "Байкальская", slot)]
        self.assertEqual(eco_extractor(Extractor())(text, S_LOCATION), [])


class BertAdapterTests(unittest.TestCase):
    def test_bert_normalization_does_not_replace_species_or_city(self):
        from infrastructure.ml.transformers_adapters import BertNerSlotExtractor
        adapter = BertNerSlotExtractor.__new__(BertNerSlotExtractor)
        self.assertEqual(adapter._normalize("байкальский хариус", E_OBJECT_NAME),
                         "байкальский хариус")
        self.assertEqual(adapter._normalize("Байкальске", E_LOCATION), "Байкальск")

    def test_original_offsets_prevent_tokenizer_from_inventing_city(self):
        from infrastructure.ml.transformers_adapters import BertNerSlotExtractor
        text = "байкальская нерпа"
        adapter = BertNerSlotExtractor.__new__(BertNerSlotExtractor)
        adapter.pipe = lambda _: [{"entity_group": "LOCATION", "word": "байкальск",
                                   "start": 0, "end": 9, "score": 0.99}]
        self.assertEqual(eco_extractor(adapter)(text, S_LOCATION), [])

    def test_location_model_receives_masked_text_but_returns_original_span(self):
        from infrastructure.ml.transformers_adapters import BertNerSlotExtractor
        text = "байкальская нерпа около Байкальска"
        adapter = BertNerSlotExtractor.__new__(BertNerSlotExtractor)
        inputs = []
        def predict(model_text):
            inputs.append(model_text)
            start = model_text.index("Байкальска")
            return [{"entity_group": "LOCATION", "word": "Байкальска",
                     "start": start, "end": start + len("Байкальска"), "score": 0.9}]
        adapter.pipe = predict
        actual = eco_extractor(adapter)(text, S_LOCATION)
        self.assertNotIn("нерпа", inputs[0])
        self.assertEqual(actual[0].raw_text, "Байкальска")
        self.assertEqual(actual[0].text_value, "Байкальск")
        self.assertEqual(text[actual[0].start:actual[0].end], "Байкальска")

    def test_gliner_preserves_unknown_name_instead_of_label_dictionary_value(self):
        from infrastructure.ml.transformers_adapters import GLiNERSlotExtractor
        class Model:
            def predict_entities(self, text, labels, threshold):
                return [{"text": text, "label": labels[0], "score": 0.9,
                         "start": 0, "end": len(text)}]
        adapter = GLiNERSlotExtractor.__new__(GLiNERSlotExtractor)
        adapter.model, adapter.threshold = Model(), 0.45
        actual = eco_extractor(adapter)("байкальский хариус", S_OBJECT_NAME)
        self.assertEqual(actual[0].text_value, "байкальский хариус")


if __name__ == "__main__":
    unittest.main()
