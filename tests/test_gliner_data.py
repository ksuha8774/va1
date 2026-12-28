import re
import unittest

from framework_domain.entity_types import Category, Entity, Frame, InstructionDescription, TrainingMention, TrainingPhrase
from tools.data_generation.domain.gliner_data import accepted_phrase, intent_examples, span_example


def word_offsets(text):
    for match in re.finditer(r"\w+|[^\w\s]", text):
        yield match.group(), match.start(), match.end()


class GLiNERDataTests(unittest.TestCase):
    def test_only_accepted_types_are_active_and_crossing_spans_are_preserved(self):
        text = "один два три!"
        entities = {name: Entity(name) for name in ("LEFT", "RIGHT", "INNER", "NO", "UNKNOWN", "AMBIGUOUS", "OUTSIDE")}

        def result(status, start=None, end=None):
            spans = [{"start": start, "end": end, "text": text[start:end], "codes": []}] if start is not None else []
            return {"status": status, "matches": spans}

        results = {"LEFT": result("MATCHED", 0, 8), "RIGHT": result("MATCHED", 5, 12),
                   "INNER": result("MATCHED", 5, 8), "NO": result("ABSENT"),
                   "UNKNOWN": result("UNKNOWN"), "AMBIGUOUS": result("AMBIGUOUS", 5, 8)}
        phrase = accepted_phrase(text, ["один", "два", "три", "!"], entities, results)
        row, excluded, problem = span_example(
            phrase, word_offsets, max_len=768, max_types=30)
        self.assertEqual(row, {"tokenized_text": ["один", "два", "три", "!"],
                               "ner": [[0, 1, "LEFT"], [1, 1, "INNER"], [1, 2, "RIGHT"]],
                               "negatives": ["NO"]})
        self.assertEqual(excluded, {})
        self.assertIsNone(problem)

    def test_invalid_span_excludes_the_whole_type_and_negative_only_is_valid(self):
        text = "№ 115"
        num = Entity("NUM")
        phrase = TrainingPhrase(text, ["№", "115"], [TrainingMention(num, 2, 5), TrainingMention(num, 3, 5)],
                                ["NUM", "DATE"])
        row, excluded, problem = span_example(
            phrase, word_offsets, max_len=768, max_types=30)
        self.assertEqual(row, {"tokenized_text": ["№", "115"], "ner": [], "negatives": ["DATE"]})
        self.assertEqual(excluded, {"NUM": "span_not_aligned_to_gliner_tokens"})
        self.assertIsNone(problem)

    def test_labels_use_entity_names_with_multiple_shared_or_missing_instructions(self):
        first = Entity("FIRST", description=[InstructionDescription("Общая", 3), InstructionDescription("Другая")])
        second = Entity("SECOND", description=[InstructionDescription("Общая")])
        third = Entity("THIRD")
        phrase = TrainingPhrase("а б в", ["а", "б", "в"],
                                [TrainingMention(first, 0, 1), TrainingMention(third, 4, 5)],
                                [first.name, second.name, third.name])
        row, excluded, problem = span_example(phrase, word_offsets, max_len=768, max_types=30)
        self.assertEqual(row, {"tokenized_text": ["а", "б", "в"], "ner": [[0, 0, "FIRST"], [2, 2, "THIRD"]],
                               "negatives": ["SECOND"]})
        self.assertEqual(excluded, {})
        self.assertIsNone(problem)

    def test_intents_use_full_spans_and_exclude_holdout_and_ambiguous_phrases(self):
        frames = [Frame([], Category("A", ["Найди № 10", "Найди № 10", "Ёж", "Общее"], "Поиск номера")),
                  Frame([], Category("B", ["общее", "Найди вчера!"], "Поиск даты"))]
        rows, audit = intent_examples(frames, word_offsets, {"еж"}, max_len=768, max_types=30)
        self.assertEqual(rows, [
            {"tokenized_text": ["Найди", "№", "10"], "ner": [[0, 2, "Поиск номера"]], "negatives": ["Поиск даты"]},
            {"tokenized_text": ["Найди", "вчера", "!"], "ner": [[0, 2, "Поиск даты"]], "negatives": ["Поиск номера"]},
        ])
        self.assertEqual({row["text"]: row["excluded"] for row in audit if "excluded" in row},
                         {"Ёж": "independent_test", "Общее": "conflicting_categories"})
