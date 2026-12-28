"""Короткие имена и словоформы: извлечение, каталог и словарная BIO-разметка."""
import unittest

from application.use_cases import AnalyzeTicketSchemaDrivenUseCase
from domain.entities import E_OBJECT_NAME, S_OBJECT_NAME, Entity, EntityValue, SlotDescription, SlotValue
from infrastructure.extractors import SmartEntityExtractor
from infrastructure.ecoassistant_postprocessor import EcoSlotPostprocessor, ecological_extraction_policies
from infrastructure.object_catalog import get_object_type
from infrastructure.schema_repository import InMemorySchemaRepository
from tools.data_generation.domain.bio_tagger import BioTagger


class EmptyNer:
    def extract(self, text, slot):
        return []


class SpeciesAliasTests(unittest.TestCase):
    def setUp(self):
        self.extractor = SmartEntityExtractor(EmptyNer(), ecological_extraction_policies())

    def test_short_names_are_found_even_when_ner_misses_them(self):
        for text, raw, name in [
            ('Расскажи про нерпу', 'нерпу', 'байкальская нерпа'),
            ('Где обитает нерпа?', 'нерпа', 'байкальская нерпа'),
            ('Что известно об омуле?', 'омуле', 'байкальский омуль'),
            ('Покажи ОМУЛЯ!', 'ОМУЛЯ', 'байкальский омуль'),
        ]:
            with self.subTest(text=text):
                found = self.extractor(text, S_OBJECT_NAME)
                self.assertEqual([(s.raw_text,s.text_value) for s in found], [(raw,name)])
                self.assertEqual(text[found[0].start:found[0].end], raw)

    def test_new_botanical_forms_work_for_inference_and_bio(self):
        schema = InMemorySchemaRepository()
        for raw, name in [
            ('дендрантему монгольскую', 'дендрантема монгольская'),
            ('дендрантемы завадского', 'дендрантема завадского'),
            ('скерду откушенную', 'скерда откушенная'),
            ('бодягом съедобным', 'бодяг съедобный'),
            ('хамомиллы пахучей', 'хамомилла пахучая'),
        ]:
            with self.subTest(raw=raw):
                found = self.extractor(raw, S_OBJECT_NAME)
                self.assertEqual(found[0].text_value, name)
                annotation, _ = BioTagger(use_codes=False).tag_frame(raw, schema.get_frame('О1'))
                self.assertEqual(annotation.labels, ['B-OBJECT_NAME','I-OBJECT_NAME'])

    def test_full_names_replace_partial_ner_without_duplicate_mentions(self):
        class PartialNer:
            def extract(self, text, slot):
                a = text.index('нерпу')
                return [SlotValue('нерпу','нерпу',slot,0.95,a,a+5)]
        text = 'Покажи байкальскую нерпу'
        result = SmartEntityExtractor(PartialNer(), ecological_extraction_policies())(text,S_OBJECT_NAME)
        self.assertEqual([(s.raw_text,s.text_value) for s in result],
                         [('байкальскую нерпу','байкальская нерпа')])

    def test_whole_word_matching_and_ambiguous_genus(self):
        for text in ['нерпочка', 'омулевый', 'полынь', 'чай']:
            with self.subTest(text=text):
                self.assertEqual(self.extractor(text,S_OBJECT_NAME), [])
        slot = SlotDescription(Entity('OBJECT_NAME', values=[
            EntityValue('вид первый',synonyms=['общий вид']),
            EntityValue('вид второй',synonyms=['общий вид'])]))
        self.assertEqual(self.extractor('общий вид',slot), [])

    def test_yo_equivalent_catalogue_rows_do_not_create_false_ambiguity(self):
        slot = SlotDescription(Entity('OBJECT_NAME', values=[
            EntityValue('даурский ёж',synonyms=['даурского ежа']),
            EntityValue('даурский еж',synonyms=['даурского ежа'])]))
        result = self.extractor('даурского ежа',slot)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0].text_value,'даурский ёж')

    def test_catalogue_accepts_entity_aliases_and_full_pipeline_preserves_them(self):
        class Classifier:
            def classify(self, text):
                return 'О5',1.0
        case = AnalyzeTicketSchemaDrivenUseCase(Classifier(), self.extractor, InMemorySchemaRepository(),
                                               EcoSlotPostprocessor())
        for name in ['нерпа','нерпы','омуль','омуля','омулем']:
            with self.subTest(name=name):
                self.assertEqual(get_object_type(name),'фауна')
                text = f'Где обитает {name}?'
                slots = {s.description.entity.name:s for s in case.execute(text).specific_slots}
                self.assertEqual(slots['OBJECT_NAME'].raw_text,name)
                self.assertEqual(slots['OBJECT_TYPE'].text_value,'фауна')


if __name__ == '__main__':
    unittest.main()
