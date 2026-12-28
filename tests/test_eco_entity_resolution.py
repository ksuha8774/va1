"""EcoAssistant regression cases for competing slot candidates."""
from pathlib import Path
import unittest

from application.slot_rules import FrameSlotPostprocessor
from domain.postprocessor import EcoSlotPostprocessor, ecological_extraction_policies
from framework_domain.entity_types import SlotValue
from infrastructure.active_domain import active_profile
from infrastructure.extractors import SmartEntityExtractor
from infrastructure.name_normalization import get_morph
from tools.data_generation.domain.frame_bio import FrameBioAnnotator


class ControlledNer:
    def __init__(self, fragments):
        self.fragments = fragments

    def extract(self, text, slot):
        candidates = []
        for fragment in self.fragments.get(slot.entity.name, ()):
            start = text.index(fragment)
            candidates.append(SlotValue(fragment, fragment, slot, 0.99, start, start + len(fragment)))
        return candidates


class EcoEntityResolutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        frames, _, _ = active_profile(root).load()
        cls.frames = {frame.category.name: frame for frame in frames}
        cls.policies = ecological_extraction_policies()
        cls.processor = FrameSlotPostprocessor(EcoSlotPostprocessor())

    def extract(self, category, text, **fragments):
        frame = self.frames[category]
        extractor = SmartEntityExtractor(ControlledNer(fragments), self.policies)
        candidates = [s for slot in frame.slots for s in extractor(text, slot)]
        return self.processor.process(text, frame, candidates)

    def assert_slot(self, slots, name, text, span, value):
        start = text.index(span)
        actual = [(s.start, s.end, s.raw_text, s.text_value)
                  for s in slots if s.description.entity.name == name]
        self.assertEqual(actual, [(start, start + len(span), span, value)])

    def test_hyphenated_toponym_does_not_collapse_to_a_distinct_city(self):
        text = "Где можно наблюдать нерпу в Усть-Баргузине?"
        slots = self.extract("О5", text, LOCATION=["Баргузине"])
        self.assert_slot(slots, "LOCATION", text, "Усть-Баргузине", "Усть-Баргузин")

    def test_second_location_remains_after_object_name_takes_precedence(self):
        text = "Дай справку про остров Ольхон на Байкале."
        slots = self.extract("Г2", text, LOCATION=["остров Ольхон"])
        self.assert_slot(slots, "OBJECT_NAME", text, "остров Ольхон", "остров Ольхон")
        self.assert_slot(slots, "LOCATION", text, "Байкале", "Байкал")

    def test_full_multiword_location_wins_over_the_last_word_from_ner(self):
        text = "Какая растительность есть у Малого Голоустного?"
        slots = self.extract("О12", text, LOCATION=["Голоустного"])
        self.assert_slot(slots, "LOCATION", text, "Малого Голоустного", "Малое Голоустное")

    def test_property_is_not_extracted_from_the_prefix_of_a_species_name(self):
        text = "Объясни, что известно о рододендроне золотистом."
        slots = self.extract("О2", text, PROPERTY=["род"])
        self.assertFalse(any(s.description.entity.name == "PROPERTY" for s in slots))

    def test_property_recovers_the_complete_phrase(self):
        text = "Напомни, к какому роду относится обыкновенная щука."
        slots = self.extract("О2", text, PROPERTY=["роду"])
        self.assert_slot(slots, "PROPERTY", text, "к какому роду", "род")

    def test_verb_is_not_annotated_as_a_species(self):
        text = "Что ест байкальский омуль в природе?"
        _, results, _ = FrameBioAnnotator(get_morph()).annotate(text, self.frames["О2"])
        self.assertEqual([(m["text"], m["values"]) for m in results["OBJECT_NAME"]["matches"]],
                         [("байкальский омуль", ["байкальский омуль"])])

    def test_verified_location_absence_does_not_clear_named_venue(self):
        frame = self.frames["У2"]
        text = "Как оформить входной билет в Байкальском музее?"
        checked = [phrase for phrase in frame.training_phrases if phrase.text == text
                   and "LOCATION" in phrase.annotated_entities]
        self.assertEqual(len(checked), 1)
        self.assertEqual(checked[0].mentions, [])
        slots = self.extract("У2", text)
        self.assertTrue(any(s.description.entity.name == "OBJECT_NAME" and
                            s.text_value == "Байкальский музей" for s in slots))
        self.assertFalse(any(s.description.entity.name == "LOCATION" for s in slots))


if __name__ == "__main__":
    unittest.main()
