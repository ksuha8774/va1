"""Независимые ожидаемые фрагменты на живых сущностях схемы, включая отрицательные примеры."""
import re
import unittest
from unittest.mock import patch

from domain.schema import CLASS_SCHEMA
from infrastructure.name_normalization import get_morph
from infrastructure.spacy_bio import frame_nlp
from tools.data_generation.domain.bio_tagger import BioTagger
from tools.data_generation.domain.frame_bio import FrameBioAnnotator


# Ожидаемые фрагменты заданы вручную, не получены от проверяемого разметчика.
GOLD = [
    ("О1", "🦭 Расскажи о байкальской нерпе!",
     [("MODALITY", "Расскажи"), ("OBJECT_NAME", "байкальской нерпе")]),
    ("О1", "Расскажи о байкальской нерпе.",
     [("MODALITY", "Расскажи"), ("OBJECT_NAME", "байкальской нерпе")]),
    ("О1", "Дай информацию о голомянке",
     [("MODALITY", "информацию"), ("OBJECT_NAME", "голомянке")]),
    ("О1", "Мне нужна информация о нерпах",
     [("MODALITY", "информация"), ("OBJECT_NAME", "нерпах")]),
    ("О1", "Хочу узнать, чем питается нерпа", [("OBJECT_NAME", "нерпа")]),
    ("О1", "БАЙКАЛЬСКОЙ НЕРПЕ", [("OBJECT_NAME", "БАЙКАЛЬСКОЙ НЕРПЕ")]),
    ("О1", "Что известно о дендрантеме монгольской?",
     [("MODALITY", "Что известно"), ("OBJECT_NAME", "дендрантеме монгольской")]),
    ("О1", "Расскажи о шлемнике байкальском",
     [("MODALITY", "Расскажи"), ("OBJECT_NAME", "шлемнике байкальском")]),
    ("О1", "Про голомянку можно подробнее?", [("OBJECT_NAME", "голомянку")]),
    ("О3", "Мне нужна фотография цветущего даурского рододендрона.",
     [("MODALITY", "фотография"), ("FEATURE", "цветущего"), ("OBJECT_NAME", "даурского рододендрона")]),
    ("О3", "Покажи фото с байкальскою нерпою зимой",
     [("MODALITY", "Покажи фото"), ("OBJECT_NAME", "байкальскою нерпою"), ("FEATURE", "зимой")]),
    ("О3", "Как выглядит омуль летом?",
     [("MODALITY", "Как выглядит"), ("OBJECT_NAME", "омуль"), ("FEATURE", "летом")]),
    ("О3", "Покажи нерпу в зимний период",
     [("MODALITY", "Покажи"), ("OBJECT_NAME", "нерпу"), ("FEATURE", "в зимний период")]),
    ("О3", "Найди фотографию рододендрона золотистого осенью",
     [("MODALITY", "фотографию"), ("OBJECT_NAME", "рододендрона золотистого"), ("FEATURE", "осенью")]),
    ("О5", "Где у Иркутска встречается байкальская нерпа?",
     [("MODALITY", "Где"), ("LOCATION", "Иркутска"), ("OBJECT_NAME", "байкальская нерпа")]),
    ("О5", "Где встречается шлемник байкальский возле Байкальска?",
     [("MODALITY", "Где встречается"), ("OBJECT_NAME", "шлемник байкальский"), ("LOCATION", "Байкальска")]),
    ("О5", "Где встречается байкальская нерпа?",
     [("MODALITY", "Где встречается"), ("OBJECT_NAME", "байкальская нерпа")]),
    ("О5", "Где возле Иркутска живёт байкальский марсианин?",
     [("MODALITY", "Где"), ("LOCATION", "Иркутска")]),
    ("О12", "Каких животных можно найти около Листвянки?",
     [("OBJECT_TYPE", "животных"), ("LOCATION", "Листвянки")]),
    ("О12", "Дай информацию о фауне Байкальска",
     [("OBJECT_TYPE", "фауне"), ("LOCATION", "Байкальска")]),
    ("О12", "В Железногорске-Илимском какие растения встречаются?",
     [("LOCATION", "Железногорске-Илимском"), ("OBJECT_TYPE", "растения")]),
    ("О12", "Иркутская нерпочка", []),
    ("О1", "Расскажи про омлет", [("MODALITY", "Расскажи")]),
    ("О5", "Где нерпочка около Ольхона?", [("MODALITY", "Где"), ("LOCATION", "Ольхона")]),
]


class GoldExamplesTests(unittest.TestCase):
    def test_contextual_baikalsk_alias_in_active_bio(self):
        frames = {frame.category.name: frame for frame in CLASS_SCHEMA}
        annotator = FrameBioAnnotator(get_morph())
        _, ecological, _ = annotator.annotate(
            "В Байкальском где встречается байкальская нерпа?", frames["О5"])
        self.assertEqual({name: [match["text"] for match in ecological[name]["matches"]]
                          for name in ("LOCATION", "MODALITY", "OBJECT_NAME")},
                         {"LOCATION": ["Байкальском"], "MODALITY": ["где встречается"],
                          "OBJECT_NAME": ["байкальская нерпа"]})
    def test_named_museum_is_not_also_a_city_in_spacy_bio(self):
        frame = next(frame for frame in CLASS_SCHEMA if frame.category.name == "У2")
        with patch.dict("os.environ", {"BIO_NLP_BACKEND": "spacy"}):
            _, context = frame_nlp()
        if context is None:
            self.skipTest("Russian spaCy model is unavailable")
        annotator = FrameBioAnnotator(get_morph(), context)
        _, service, _ = annotator.annotate(
            "Как оформить билет в Байкальском музее?", frame)
        self.assertEqual(service["LOCATION"]["matches"], [])
        self.assertEqual([match["text"] for match in service["OBJECT_NAME"]["matches"]],
                         ["билет", "Байкальском музее"])

    def test_manually_labeled_examples_match_complete_source_spans(self):
        frames = {frame.category.name:frame for frame in CLASS_SCHEMA}
        tagger = BioTagger(use_codes=False, morph_analyzer=get_morph())
        for category, text, expected in GOLD:
            with self.subTest(category=category, text=text):
                annotation, audit = tagger.tag_frame(text, frames[category])
                tokens = list(re.finditer(r"\w+|[^\w\s]", text))
                labels = ["O"] * len(tokens)
                spans = []
                for entity, fragment in expected:
                    start = text.index(fragment)
                    end = start + len(fragment)
                    indexes = [i for i, token in enumerate(tokens) if start <= token.start() and token.end() <= end]
                    self.assertTrue(indexes)
                    self.assertEqual(tokens[indexes[0]].start(), start)
                    self.assertEqual(tokens[indexes[-1]].end(), end)
                    labels[indexes[0]] = "B-"+entity
                    for i in indexes[1:]:
                        labels[i] = "I-"+entity
                    spans.append((entity, start, end))
                self.assertEqual(annotation.tokens, [token.group() for token in tokens])
                self.assertEqual(annotation.labels, labels)
                self.assertEqual(sorted((m["entity"],m["start"],m["end"]) for m in audit["matches"]), sorted(spans))


if __name__ == "__main__":
    unittest.main()
