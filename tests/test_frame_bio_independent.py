import json
import os
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from framework_domain.bio_conversion import from_bio
from framework_domain.entity_types import Category, Entity, EntityCode, EntityValue, Frame, SlotDescription
from infrastructure.bio_provenance import classification_fingerprint
from infrastructure.bio_review_export import excluded_records
from infrastructure.data.json_repositories import JsonNerRepository
from infrastructure.name_normalization import get_morph
from scripts.generate_frame_bio import generate
from tools.data_generation.domain.frame_bio import FrameBioAnnotator, bio_row, type_conflicts


def make_frame(*entities, rules=None):
    return Frame([SlotDescription(entity) for entity in entities], Category("BOOK_INFO"), rules or {})


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class IndependentMatcherTests(unittest.TestCase):
    def setUp(self):
        self.matcher = FrameBioAnnotator(get_morph())

    def test_dictionary_matches_preserve_boundaries_and_ordinary_o_tokens(self):
        title = Entity("BOOK_TITLE", [EntityValue("зелёный луч", EntityCode("GREEN"),
                                                 synonyms=["Зелёная вспышка"])])
        text = "Покажите «ЗЕЛЕНЫЙ  ЛУЧ», зелёному лучу и Зелёную вспышку!"
        tokens, results, _ = self.matcher.annotate(text, make_frame(title))
        result = results[title.name]
        self.assertEqual(result["status"], "MATCHED")
        self.assertEqual([(m["text"], m["method"]) for m in result["matches"]],
                         [("ЗЕЛЕНЫЙ  ЛУЧ", "exact"), ("зелёному лучу", "morphology"),
                          ("Зелёную вспышку", "morphology")])
        for match in result["matches"]:
            self.assertEqual(text[match["start"]:match["end"]], match["text"])
        record = bio_row(text, "BOOK_INFO", tokens, {title.name: title}, results, [title.name])
        self.assertEqual(record["labels"], ["O", "O", "B-BOOK_TITLE", "I-BOOK_TITLE", "O", "O",
                                            "B-BOOK_TITLE", "I-BOOK_TITLE", "O",
                                            "B-BOOK_TITLE", "I-BOOK_TITLE", "O"])
        from_bio(record, {title.name: title})
        _, alias, _ = self.matcher.annotate("Зеленая вспышка", make_frame(title))
        self.assertEqual(alias[title.name]["matches"][0]["method"], "synonym")

    def test_compounds_punctuation_numbers_and_repeated_spans(self):
        author = Entity("AUTHOR", [EntityValue("Римский-Корсаков"), EntityValue("М. Горький")])
        year = Entity("PUBLICATION_YEAR", [EntityValue("девятнадцатый век", patterns=[r"18\d{2}"])],
                      regex=[r"20\d{2}"])
        frame = make_frame(author, year)
        text = "М. Горький; Римский‑Корсаков — 1899, 2024, 2024."
        tokens, results, _ = self.matcher.annotate(text, frame)
        self.assertIn("Римский‑Корсаков", tokens)
        self.assertEqual([m["text"] for m in results["AUTHOR"]["matches"]], ["М. Горький", "Римский‑Корсаков"])
        self.assertEqual([(m["text"], m["method"]) for m in results["PUBLICATION_YEAR"]["matches"]],
                         [("1899", "value_regex"), ("2024", "entity_regex"), ("2024", "entity_regex")])
        match = results["PUBLICATION_YEAR"]["matches"][1]
        self.assertIsNone(match["candidates"][0]["canonical_value"])
        self.assertEqual(self.matcher.annotate("12024", frame)[1]["PUBLICATION_YEAR"]["status"], "AMBIGUOUS")

    def test_inflected_compounds_and_prepositional_aliases_keep_entity_boundaries(self):
        title = Entity("TITLE", [EntityValue("Белый шум", synonyms=["о белом шуме"])])
        author = Entity("AUTHOR", [EntityValue("Римский-Корсаков")])
        frame = make_frame(title, author)
        text = "О белом шуме Римского-Корсакова"
        _, result, _ = self.matcher.annotate(text, frame)
        self.assertEqual([item["text"] for item in result["TITLE"]["matches"]], ["белом шуме"])
        self.assertEqual([item["text"] for item in result["AUTHOR"]["matches"]], ["Римского-Корсакова"])

    def test_semantic_suggestion_does_not_change_positive_or_negative_status(self):
        class DiagnosticContext:
            def analyze(self, text, spans, morphology):
                return None, [morphology.keys(span.group()) for span in spans]

            def suggest(self, *args):
                return [{"text": "возможный синоним"}]

        matcher = FrameBioAnnotator(get_morph(), DiagnosticContext(), semantic_diagnostics=True)
        entity = Entity("PART", [EntityValue("стопа")])
        frame = make_frame(entity, rules={"PART": {"closed_dictionary": True}})
        for text, status in (("стопа и ступня", "MATCHED"), ("ступня", "ABSENT")):
            _, result, suggestions = matcher.annotate(text, frame)
            self.assertEqual(result["PART"]["status"], status)
            self.assertTrue(suggestions)

    def test_proper_name_can_have_an_adjectival_homonym(self):
        class AdjectivalContext:
            def analyze(self, text, spans, morphology):
                return None, [frozenset({("толстый", "ADJF")}) for _ in spans]

        matcher = FrameBioAnnotator(get_morph(), AdjectivalContext())
        entity = Entity("AUTHOR", [EntityValue("Толстой", synonyms=["Толстого"])])
        frame = make_frame(entity)
        _, result, _ = matcher.annotate("Найди Толстого", frame)
        self.assertEqual([item["text"] for item in result["AUTHOR"]["matches"]], ["Толстого"])
        _, result, _ = matcher.annotate("Найди толстого кота", frame)
        self.assertEqual(result["AUTHOR"]["status"], "UNKNOWN")

    def test_invalid_patterns_are_configuration_errors(self):
        for entity in (Entity("YEAR", regex=["["]), Entity("YEAR", [EntityValue("value", patterns=["["])])):
            with self.subTest(entity=entity), self.assertRaisesRegex(ValueError, "YEAR.*регулярн|регулярн.*YEAR"):
                self.matcher.validate([make_frame(entity)])

    def test_conflict_between_bounds_and_between_values(self):
        name = Entity("TITLE", [EntityValue("белый шум"), EntityValue("шум моря")])
        data = self.matcher.annotate("белый шум моря", make_frame(name))[1]["TITLE"]
        self.assertEqual(data["status"], "AMBIGUOUS")
        self.assertEqual(len(data["boundary_conflicts"]), 2)
        values = Entity("TITLE_ALIAS", [EntityValue("альфа", synonyms=["Код"]),
                                       EntityValue("бета", synonyms=["Код"])])
        data = self.matcher.annotate("Код", make_frame(values))[1]["TITLE_ALIAS"]
        self.assertEqual(data["status"], "MATCHED")
        self.assertEqual(data["normalization_ambiguities"][0]["values"], ["альфа", "бета"])

    def test_declared_priority_and_value_constraints(self):
        name = Entity("TITLE", [EntityValue("белый шум", priority=2), EntityValue("шум моря", priority=1)])
        frame = make_frame(name)
        matches = self.matcher.annotate("белый шум моря", frame)[1]["TITLE"]["matches"]
        self.assertEqual([row["text"] for row in matches], ["шум моря"])
        frame = make_frame(name, rules={"TITLE": {"fixed_value": "белый шум"}})
        data = self.matcher.annotate("шум моря", frame)[1]["TITLE"]
        self.assertEqual(data["status"], "AMBIGUOUS")
        self.assertFalse(data["matches"])
        self.assertEqual(self.matcher.annotate("Привет", frame)[1]["TITLE"]["status"], "UNKNOWN")
        frame = make_frame(name, rules={"TITLE": {"allowed_values": ["шум моря"], "single": True}})
        self.assertEqual(self.matcher.annotate("шум моря", frame)[1]["TITLE"]["status"], "MATCHED")
        frame = make_frame(name, rules={"TITLE": {"single": True}})
        self.assertEqual(self.matcher.annotate("белый шум и шум моря", frame)[1]["TITLE"]["reasons"],
                         ["single_value_conflict"])

    def test_closed_dictionary_independent_matching_and_renaming(self):
        for name in ("BOOK_TITLE", "ARBITRARY_42"):
            title = Entity(name, [EntityValue("Белый шум")])
            sound = Entity("EXPRESSION", [EntityValue("шум")])
            frame = make_frame(title, sound, title, rules={name: {"closed_dictionary": True}})
            original = deepcopy(frame)
            _, results, _ = self.matcher.annotate("Ищи белый шум", frame)
            self.assertEqual(set(results), {name, "EXPRESSION"})
            self.assertEqual({r["status"] for r in results.values()}, {"MATCHED"})
            self.assertEqual(results[name]["matches"][0]["text"], "белый шум")
            self.assertEqual(results["EXPRESSION"]["matches"][0]["text"], "шум")
            self.assertEqual(frame, original)
            _, results, _ = self.matcher.annotate("Покажи другое", frame)
            self.assertEqual(results[name]["status"], "ABSENT")
            self.assertEqual(results["EXPRESSION"]["status"], "UNKNOWN")
            frame.slot_rules[name]["exclusive_with"] = ["EXPRESSION"]
            _, results, _ = self.matcher.annotate("белый шум", frame)
            type_conflicts(frame, results)
            self.assertEqual({r["status"] for r in results.values()}, {"AMBIGUOUS"})


LIBRARY_SCHEMA = """from domain.entities import Category, Entity, EntityValue, Frame, SlotDescription
from framework_domain.bio_conversion import from_spans

book = Entity('BOOK_TITLE', [EntityValue('белый шум')])
expression = Entity('EXPRESSION', [EntityValue('шум')])
year = Entity('PUBLICATION_YEAR', regex=[r'[12][0-9]{3}'])
author = Entity('AUTHOR', [EntityValue('Римский-Корсаков')])
action = Entity('ACTION', [EntityValue('показать', synonyms=['покажи'])])
known_negative = from_spans('Имя автора уточняется', [], {'AUTHOR': author}, ['AUTHOR'])
known_positive = from_spans('Неизвестный автор', [{'entity':'AUTHOR','start':0,'end':11}], {'AUTHOR':author}, ['AUTHOR'])
CLASS_SCHEMA = [
    Frame([SlotDescription(e) for e in (book, expression, year, action)],
          Category('BOOK', ['Покажи белый шум 2024', 'Покажи белый шум', 'Просто сообщение'])),
    Frame([SlotDescription(author)], Category('AUTHOR', ['Имя автора уточняется', 'Неизвестный автор', 'Пока неизвестно'],
          training_phrases=[known_negative, known_positive])),
    Frame([], Category('OTHER', ['Обычный текст'])),
]
NER_ENTITIES = ['BOOK_TITLE', 'EXPRESSION', 'PUBLICATION_YEAR', 'AUTHOR']
"""


class IndependentExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.schema = self.root / "schema.py"
        self.schema.write_text(LIBRARY_SCHEMA, encoding="utf-8")
        settings = patch.dict(os.environ, {"BIO_NLP_BACKEND": "pymorphy3"})
        settings.start()
        self.addCleanup(settings.stop)

    def test_independent_files_and_manual_negatives_do_not_mix(self):
        output = self.root / "output"
        summary = generate(output, schema_path=self.schema)
        report = read(output / "annotation_report.json")
        self.assertEqual(summary["combined_statuses"], {"unrepresentable": 1, "incomplete": 3,
                                                        "complete": 2, "not_applicable": 1})
        self.assertEqual(summary["per_entity"]["AUTHOR"]["negative"], 1)
        authors = read(output / "dataset_AUTHOR.json")
        self.assertEqual([row["text"] for row in authors], ["Имя автора уточняется", "Неизвестный автор"])
        self.assertEqual(authors[0]["labels"], ["O", "O", "O"])
        self.assertEqual(authors[1]["labels"], ["B-AUTHOR", "O"])
        self.assertEqual(JsonNerRepository(str(output / "dataset_AUTHOR.json"), "AUTHOR").load_data(), authors)
        self.assertEqual(len(read(output / "dataset_BOOK_TITLE.json")), 2)
        self.assertEqual(len(read(output / "dataset_EXPRESSION.json")), 2)
        self.assertEqual(len(read(output / "dataset_PUBLICATION_YEAR.json")), 1)
        self.assertFalse((output / "dataset_ACTION.json").exists())
        self.assertFalse(any(row["class"] == "OTHER" for row in read(output / "dataset.json")))
        exports = excluded_records(report)
        self.assertTrue(any(row["text"] == "Покажи белый шум" and
                            any("Сохранена для:" in reason for reason in row["reasons"]) for row in exports))
        self.assertFalse(any(row["text"] == "Покажи белый шум 2024" for row in exports))
        self.assertEqual((output / "schema.py").read_bytes(), self.schema.read_bytes())

    def test_reviewed_scope_can_add_layers_outside_frame_without_assuming_absence(self):
        addition = """
known_negative = from_spans('Ищи другую книгу', [], {'AUTHOR': author}, ['AUTHOR'])
known_positive = from_spans('Ищи А. Блока', [{'entity':'AUTHOR','start':4,'end':12}],
                            {'AUTHOR': author}, ['AUTHOR'])
CLASS_SCHEMA[0].category.phrases.append(known_negative.text)
CLASS_SCHEMA[0].category.training_phrases.extend([known_negative, known_positive])
"""
        self.schema.write_text(LIBRARY_SCHEMA + addition, encoding="utf-8")
        output = self.root / "reviewed"
        summary = generate(output, schema_path=self.schema)
        self.assertEqual(summary["per_entity"]["AUTHOR"]["positive"], 2)
        self.assertEqual(summary["per_entity"]["AUTHOR"]["negative"], 2)
        rows = {row["text"]: row for row in read(output / "dataset_AUTHOR.json")}
        self.assertEqual(rows["Ищи другую книгу"]["labels"], ["O", "O", "O"])
        self.assertEqual(rows["Ищи А. Блока"]["labels"], ["O", "B-AUTHOR", "I-AUTHOR", "I-AUTHOR"])
        self.assertNotIn("Покажи белый шум", rows)
        self.assertNotIn("Пока неизвестно", rows)
        records = {row["text"]: row for row in read(output / "annotation_report.json")["records"]}
        positive = records["Ищи А. Блока"]["entity_results"]["AUTHOR"]
        self.assertEqual((positive["status"], positive["source"], positive["matches"][0]["text"]),
                         ("MATCHED", "reviewed", "А. Блока"))
        self.assertEqual(records["Пока неизвестно"]["entity_results"]["AUTHOR"]["status"], "UNKNOWN")
        self.assertNotIn("AUTHOR", records["Обычный текст"]["entity_results"])

    def test_reference_uses_offsets_and_excludes_only_mismatched_target(self):
        reference = self.root / "reference.json"
        reference.write_text(json.dumps([{"category": "BOOK", "text": "Покажи белый шум 2024", "entities": {
            "BOOK_TITLE": [],
            "PUBLICATION_YEAR": [{"start": 17, "end": 21, "text": "2024"}],
        }}]), encoding="utf-8")
        output = self.root / "controlled"
        generate(output, reference, self.schema)
        report = read(output / "annotation_report.json")
        results = report["records"][0]["entity_results"]
        self.assertEqual(results["BOOK_TITLE"]["reference_mismatches"][0]["reason"], "extra_span")
        self.assertFalse(results["BOOK_TITLE"]["included"])
        self.assertTrue(results["PUBLICATION_YEAR"]["included"])
        self.assertTrue(results["EXPRESSION"]["included"])
        self.assertEqual(len(read(output / "dataset_BOOK_TITLE.json")), 1)

    def test_backend_fallback_and_reproducibility(self):
        with patch.dict(os.environ, {"BIO_NLP_BACKEND": "spacy", "BIO_SPACY_MODEL": "missing_bio_model_for_test"}):
            first = generate(self.root / "first", schema_path=self.schema)
            second = generate(self.root / "second", schema_path=self.schema)
        self.assertEqual(first, second)
        self.assertEqual(first["nlp"]["backend"], "pymorphy3")
        self.assertIn("fallback_reason", first["nlp"])
        for path in (self.root / "first").iterdir():
            self.assertEqual(path.read_bytes(), (self.root / "second" / path.name).read_bytes(), path.name)

    def test_classification_fingerprint_tracks_loader_but_not_bio(self):
        project = Path(__file__).resolve().parents[1]
        for name in ("scripts/generate_frame_classification.py", "application/prepare_classification.py",
                     "infrastructure/schema_source.py", "infrastructure/schema_loader.py",
                     "framework_domain/entity_types.py",
                     "tools/data_generation/infrastructure/json_cross_encoder_repository.py"):
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((project / name).read_bytes())
        original = classification_fingerprint()
        self.assertEqual(classification_fingerprint(self.root), original)
        bio = self.root / "scripts/generate_frame_bio.py"
        bio.write_text("# changed BIO generator", encoding="utf-8")
        self.assertEqual(classification_fingerprint(self.root), original)
        loader = self.root / "infrastructure/schema_loader.py"
        loader.write_bytes(loader.read_bytes() + b"\n# changed schema loader\n")
        self.assertNotEqual(classification_fingerprint(self.root), original)
