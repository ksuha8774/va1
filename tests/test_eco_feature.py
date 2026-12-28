"""EcoAssistant FEATURE regressions using real rules and controlled NER spans."""
from collections import Counter
import json
from pathlib import Path
import unittest

from application.slot_rules import FrameSlotPostprocessor
from application.training_data import training_phrase_key
from domain.postprocessor import EcoSlotPostprocessor, ecological_extraction_policies
from framework_domain.bio_conversion import from_bio
from framework_domain.entity_types import SlotValue
from infrastructure.active_domain import active_profile
from infrastructure.extractors import SmartEntityExtractor
from infrastructure.name_normalization import get_morph
from tools.data_generation.domain.frame_bio import MATCHED, FrameBioAnnotator, bio_row


class StaticNer:
    def __init__(self, fragments):
        self.fragments = fragments

    def extract(self, text, slot):
        spans = []
        for fragment in self.fragments:
            start = text.index(fragment)
            # Use an arbitrary upstream normalized value. The policy must inspect raw_text.
            spans.append(SlotValue("зима", fragment, slot, 0.99, start, start + len(fragment)))
        return spans


class EcoFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        frames, _, _ = active_profile(root).load()
        cls.frames = {frame.category.name: frame for frame in frames}
        cls.processor = FrameSlotPostprocessor(EcoSlotPostprocessor())
        cls.policies = ecological_extraction_policies()

    def feature_slot(self, category):
        frame = self.frames[category]
        return next(slot for slot in frame.slots if slot.entity.name == "FEATURE")

    def extract(self, text, category, *fragments):
        description = self.feature_slot(category)
        extractor = SmartEntityExtractor(StaticNer(fragments), self.policies)
        normalized = extractor(text, description)
        slots = self.processor.process(text, self.frames[category], normalized)
        return normalized, [slot for slot in slots if slot.description.entity.name == "FEATURE"]

    def assert_feature(self, text, slots, canonical, surface):
        start = text.index(surface)
        self.assertEqual([(s.text_value, s.raw_text, s.start, s.end) for s in slots],
                         [(canonical, surface, start, start + len(surface))])

    def test_partial_ner_is_replaced_with_complete_dictionary_span(self):
        text = "Хочу фотографию кабарги в зимний период."
        _, slots = self.extract(text, "О3", "зимний")
        self.assert_feature(text, slots, "зима", "в зимний период")

    def test_lone_preposition_cannot_be_normalized_as_winter(self):
        text = "Фото косули в пасмурную погоду."
        normalized, slots = self.extract(text, "О3", "в ", "погоду")
        self.assertEqual(normalized, [])
        self.assert_feature(text, slots, "пасмурная погода", "пасмурную погоду")

    def test_prefix_inside_unknown_word_is_rejected(self):
        text = "Есть снимок кабарги около лесничества?"
        normalized, slots = self.extract(text, "О3", "лес")
        self.assertEqual(normalized, [])
        self.assertEqual(slots, [])

    def test_discourse_marker_does_not_set_weather(self):
        text = "Ясно, покажи фото косули крупным планом."
        normalized, slots = self.extract(text, "О3", "Ясно")
        self.assertEqual(normalized, [])
        self.assertEqual(slots, [])

    def test_ner_and_dictionary_obey_selected_frames_allowed_values(self):
        for text, frame, surface in [
            ("Перечисли все места, открытые зимой.", "Г6", "зимой"),
            ("Нужен снимок косули рядом с музеем.", "О3", "музеем"),
        ]:
            with self.subTest(frame=frame):
                normalized, slots = self.extract(text, frame, surface)
                self.assertEqual(len(normalized), 1)
                self.assertEqual(slots, [])

    def test_dictionary_does_not_guess_one_of_two_different_values(self):
        _, slots = self.extract("Покажи фото косули зимой и осенью.", "О3")
        self.assertEqual(slots, [])

    def test_bio_and_runtime_agree_on_new_multiword_alias(self):
        text = "Перечисли особо охраняемые природные территории из реестра."
        canonical, surface = "природоохранные территории", "особо охраняемые природные территории"
        _, slots = self.extract(text, "Г6")
        self.assert_feature(text, slots, canonical, surface)
        frame = self.frames["Г6"]
        tokens, results, _ = FrameBioAnnotator(get_morph()).annotate(text, frame)
        entity = self.feature_slot("Г6").entity
        self.assertEqual(results["FEATURE"]["status"], MATCHED)
        self.assertEqual(results["FEATURE"]["matches"][0]["values"], [canonical])
        row = bio_row(text, "Г6", tokens, {"FEATURE": entity}, results, ["FEATURE"])
        self.assertEqual(row["labels"],
                         ["O", "B-FEATURE", "I-FEATURE", "I-FEATURE", "I-FEATURE", "O", "O", "O"])

    def test_feature_phrases_cover_all_values_in_each_applicable_frame(self):
        seasons = {"зима", "весна", "лето", "осень"}
        coverage = {}
        for category in ("О3", "О9", "Г4", "Г5", "Г6"):
            frame = self.frames[category]
            feature = self.feature_slot(category)
            counts = Counter()
            for text in frame.category.phrases:
                slots = self.processor.domain_processor.dictionary_features(text, frame, feature)
                self.assertEqual(len(slots), 1, (category, text))
                counts[slots[0].text_value] += 1
            with self.subTest(category=category):
                self.assertEqual(set(counts), set(frame.slot_rules["FEATURE"]["allowed_values"]))
                self.assertGreaterEqual(min(counts.values()), 2)
            coverage[category] = counts
        self.assertEqual(len(set().union(*coverage.values())), 29)
        self.assertEqual([sum(coverage[name][season] for season in seasons) for name in ("О3", "О9")],
                         [21, 24])

    def test_reviewed_negatives_are_existing_requests_and_keep_frame_slots(self):
        checked = Counter()
        for frame in self.frames.values():
            self.assertEqual(len(frame.category.phrases), 60)
            for phrase in frame.training_phrases:
                if "FEATURE" not in phrase.annotated_entities:
                    continue
                self.assertIn(phrase.text, frame.category.phrases)
                self.assertNotIn("FEATURE", {slot.entity.name for slot in frame.slots})
                self.assertEqual(phrase.mentions, [])
                self.assertEqual(phrase.annotated_entities, ["FEATURE"])
                self.assertIn("ecoassistant:reviewed_feature_absence", phrase.sources)
                checked[frame.category.name] += 1
        self.assertEqual(checked, {"О4": 6, "О10": 6, "Г1": 6, "Г3": 6, "У1": 6})

    def test_feature_holdout_covers_frame_value_pairs_without_training_duplicates(self):
        root = Path(__file__).resolve().parents[1]
        rows = json.loads((root / "data/dataset_FEATURE_independent_v1.json").read_bytes())
        feature = self.feature_slot("О3").entity
        training = {training_phrase_key(text) for frame in self.frames.values()
                    for text in frame.category.phrases}
        allowed = {name: set(frame.slot_rules.get("FEATURE", {}).get("allowed_values", ()))
                   for name, frame in self.frames.items()}
        seen = set()
        positives = Counter()
        negatives = 0
        for row in rows:
            key = training_phrase_key(row["text"])
            self.assertNotIn(key, training)
            self.assertNotIn(key, seen)
            seen.add(key)
            annotation = from_bio(row, {"FEATURE": feature}, row["annotated_entities"])
            gold = row["canonical_feature"]
            if gold is None:
                self.assertEqual(annotation.mentions, [])
                negatives += 1
            else:
                self.assertEqual(len(annotation.mentions), 1)
                self.assertIn(gold, allowed[row["class"]])
                positives[row["class"], gold] += 1
        self.assertEqual(positives, {(name, value): 1 for name, values in allowed.items() for value in values})
        self.assertEqual(negatives, 25)


if __name__ == "__main__":
    unittest.main()
