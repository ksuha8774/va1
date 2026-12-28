"""Проверки словарной разметки фреймов. Модели не загружаются и не обучаются."""
import json
from pathlib import Path
import tempfile
import unittest

from framework_domain.entity_types import Category, Entity, EntityValue, Frame, SlotDescription
from infrastructure.json_domain_loader import JsonDomainLoader
from infrastructure.name_normalization import match_known_name, nominal_alias
from tools.data_generation.domain.bio_tagger import BioTagger
from scripts.generate_frame_bio import generate


def frame_for(*entities):
    return Frame(slots=[SlotDescription(entity) for entity in entities], category=Category("О5"))


class FrameDictionaryTests(unittest.TestCase):
    def setUp(self):
        self.names = Entity("OBJECT_NAME", values=[
            EntityValue("байкальская нерпа", synonyms=["нерпа", "байкальскую нерпу"]),
            EntityValue("байкальский омуль", synonyms=["омуль"]),
        ])
        self.places = Entity("LOCATION", values=[EntityValue("Ольхон", synonyms=["Ольхона"])])
        self.tagger = BioTagger(use_codes=False)

    def test_full_name_wins_over_short_name(self):
        annotation, _ = self.tagger.tag_frame("байкальская нерпа", frame_for(self.names))
        self.assertEqual(annotation.labels, ["B-OBJECT_NAME", "I-OBJECT_NAME"])

    def test_names_and_places_keep_separate_spans_and_punctuation(self):
        text = "«байкальская нерпа» около Ольхона!"
        annotation, audit = self.tagger.tag_frame(text, frame_for(self.names, self.places))
        self.assertEqual(annotation.labels,
                         ["O", "B-OBJECT_NAME", "I-OBJECT_NAME", "O", "O", "B-LOCATION", "O"])
        self.assertFalse(audit["needs_review"])
        for match in audit["matches"]:
            self.assertEqual(text[match["start"]:match["end"]], match["text"])

    def test_repeated_and_different_values_in_one_phrase_are_all_tagged(self):
        annotation, _ = self.tagger.tag_frame("нерпа и омуль, нерпа", frame_for(self.names))
        self.assertEqual(annotation.labels, ["B-OBJECT_NAME", "O", "B-OBJECT_NAME", "O", "B-OBJECT_NAME"])

    def test_substrings_and_similar_spellings_are_not_matches(self):
        places = Entity("LOCATION", values=[EntityValue("Иркутск")])
        annotation, audit = self.tagger.tag_frame("Иркутская нерпочка", frame_for(self.names, places))
        self.assertEqual(annotation.labels, ["O", "O"])
        self.assertTrue(audit["needs_review"])

    def test_entity_not_in_frame_is_not_used(self):
        self.tagger.entity_index = {"OBJECT_NAME":self.names, "LOCATION":self.places}
        annotation, audit = self.tagger.tag_frame("нерпа", frame_for(self.places))
        self.assertEqual(annotation.labels, ["O"])
        self.assertTrue(audit["unmatched_words"])

    def test_same_words_with_different_entity_types_require_review(self):
        feature = Entity("FEATURE", values=[EntityValue("нерпа")])
        annotation, audit = self.tagger.tag_frame("нерпа", frame_for(self.names, feature))
        self.assertEqual(annotation.labels, ["O"])
        self.assertTrue(audit["ambiguities"])

    def test_long_species_name_protects_its_geographical_adjective(self):
        misleading = Entity("LOCATION", values=[EntityValue("байкальская")])
        annotation, _ = self.tagger.tag_frame("байкальская нерпа", frame_for(self.names, misleading))
        self.assertEqual(annotation.labels, ["B-OBJECT_NAME", "I-OBJECT_NAME"])

    def test_value_codes_do_not_become_ner_labels(self):
        from framework_domain.entity_types import EntityCode
        self.names.values[0].entity_code = EntityCode("NERPA")
        annotation, _ = self.tagger.tag_frame("нерпа", frame_for(self.names))
        self.assertEqual(annotation.labels, ["B-OBJECT_NAME"])

    def test_fixed_value_rule_never_invents_absent_words(self):
        modality = Entity("MODALITY", values=[EntityValue("гео", synonyms=["на карте"])])
        frame = frame_for(self.names, modality)
        frame.slot_rules = {"MODALITY":{"fixed_value":"гео"}}
        annotation, _ = self.tagger.tag_frame("нерпа", frame)
        self.assertEqual(annotation.labels, ["B-OBJECT_NAME"])

    def test_hyphenated_place_and_yo_variants_are_supported(self):
        place = Entity("LOCATION", values=[EntityValue("Улан-Удэ")])
        name = Entity("OBJECT_NAME", values=[EntityValue("даурский ёж")])
        annotation, _ = self.tagger.tag_frame("даурский еж, Улан-Удэ", frame_for(name, place))
        self.assertEqual(annotation.labels,
                         ["B-OBJECT_NAME", "I-OBJECT_NAME", "O", "B-LOCATION", "I-LOCATION", "I-LOCATION"])

    def test_exact_city_form_does_not_turn_adjective_into_city(self):
        city = Entity("LOCATION", values=[EntityValue("Байкальск", synonyms=["Байкальском"])])
        self.assertEqual(match_known_name("Байкальском", city, alias_allowed=nominal_alias).value, "Байкальск")
        self.assertIsNone(match_known_name("байкальская", city, alias_allowed=nominal_alias))

    def test_new_frame_format_and_legacy_name_format(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "frames.json"
            for field in ["category", "name"]:
                path.write_text(json.dumps([{field:"О5", "phrases":["нерпа"], "slots":["OBJECT_NAME"]}]),encoding="utf-8")
                loader = JsonDomainLoader(str(path), strict=True)
                self.assertEqual(loader.frames[0].category.name,"О5")
                self.assertEqual(loader.frames[0].category.phrases,["нерпа"])

    def test_unknown_slot_and_per_phrase_objects_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "frames.json"
            for record in [
                {"category":"О5","phrases":["нерпа"],"slots":["UNKNOWN_SLOT"]},
                {"category":"О5","phrases":[{"text":"нерпа","entities":{}}],"slots":["OBJECT_NAME"]},
            ]:
                path.write_text(json.dumps([record]),encoding="utf-8")
                with self.assertRaises(ValueError):
                    JsonDomainLoader(str(path), strict=True)

    def test_repository_export_filter_is_optional_and_keeps_full_records(self):
        from framework_domain.entity_types import DataRecord, SlotAnnotation
        from tools.data_generation.infrastructure.json_repository import JsonDatasetRepository
        records = [DataRecord(text="покажи животное", class_name="О3",
                   annotation=SlotAnnotation(tokens=["покажи", "животное"], labels=["B-MODALITY", "B-OBJECT_TYPE"]))]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original, filtered = root/"original", root/"filtered"
            original.mkdir(); filtered.mkdir()
            JsonDatasetRepository(original/"dataset.json").save(records)
            JsonDatasetRepository(filtered/"dataset.json", export_entities=[]).save(records)
            for entity in ["OBJECT_TYPE", "MODALITY"]:
                self.assertTrue((original/f"dataset_{entity}.json").is_file())
                self.assertFalse((filtered/f"dataset_{entity}.json").exists())
            self.assertEqual((original/"dataset.json").read_bytes(), (filtered/"dataset.json").read_bytes())

    def test_generation_uses_native_records_and_separates_review_without_splitting(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            frames = root / "schema.py"
            source = Path(__file__).resolve().parents[1] / "domain/entities.py"
            (root / "entities.py").write_bytes(source.read_bytes())
            frames.write_text(
                'from domain.entities import Category, Frame, S_OBJECT_NAME, S_OBJECT_TYPE, S_MODALITY\n'
                'FRAME_O1 = Frame(category=Category(name="О1", phrases=["Расскажи про нерпу", "Расскажи про абракадабру"]), '
                'slots=[S_OBJECT_NAME,S_OBJECT_TYPE,S_MODALITY], slot_rules={"MODALITY":{"fixed_value":"текст"}})\n'
                'CLASS_SCHEMA = [FRAME_O1]\n'
                'NER_ENTITIES = ["OBJECT_NAME"]\n'
                'OBJECT_TYPE_RESOLVER = "infrastructure.object_catalog:get_object_type"\n'
                'OBJECT_TYPE_SOURCE_ENTITY = "OBJECT_NAME"\n',encoding="utf-8")
            summary = generate(root / "bio",schema_path=frames)
            self.assertEqual(summary["dictionary_checked"],1)
            self.assertEqual(summary["needs_review"],1)
            self.assertFalse(summary["train_test_split"])
            self.assertFalse(summary["training_started"])
            self.assertTrue((root/"bio/dataset_OBJECT_NAME.json").is_file())
            self.assertFalse((root/"bio/dataset_OBJECT_TYPE.json").exists())
            self.assertFalse((root/"bio/dataset_MODALITY.json").exists())
            rows = json.loads((root/"bio/dataset.json").read_text(encoding="utf-8"))
            self.assertEqual(rows[0]["class"],"О1")
            # The compatibility dataset only includes configured NER targets.
            self.assertEqual(rows[0]["labels"],["O","O","B-OBJECT_NAME"])
            self.assertNotIn("B-OBJECT_TYPE",rows[0]["labels"])
            report = json.loads((root/"bio/annotation_report.json").read_text(encoding="utf-8"))
            statuses = report["records"][0]["entity_results"]
            self.assertEqual(statuses["MODALITY"]["matches"][0]["text"], "Расскажи")
            self.assertFalse(statuses["MODALITY"]["included"])
            self.assertEqual(statuses["OBJECT_TYPE"]["status"], "UNKNOWN")
            self.assertEqual(report["records"][0]["inferred_object_types"], [])
            with self.assertRaises(FileExistsError):
                generate(root/"bio",schema_path=frames)


if __name__ == "__main__":
    unittest.main()
