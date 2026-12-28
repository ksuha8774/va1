"""Проверки общих контрактов и совместимости экологической области."""
import ast
import inspect
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from application.interfaces import ITicketClassifier, ISlotPostprocessor
from application.use_cases import AnalyzeTicketSchemaDrivenUseCase
from application.use_cases_train import TrainClassifierUseCase, TrainNerUseCase
from framework_domain.entity_types import Category, Entity, EntityValue, Frame, SlotDescription, SlotValue
from infrastructure.data.json_repositories import JsonClassificationRepository, JsonNerRepository
from infrastructure.schema_repository import InMemorySchemaRepository


class FrameworkIntegrationTests(unittest.TestCase):
    def test_same_scenario_accepts_an_unrelated_domain_without_eco_rules(self):
        slot = SlotDescription(Entity("DOCUMENT"))
        frame = Frame([slot], Category("Документ"))
        schema = InMemorySchemaRepository([frame])
        classifier = Mock(spec=ITicketClassifier)
        classifier.classify.return_value = ("Документ", .9)
        value = SlotValue("акт", "акт", slot, .8)
        extractor = Mock(return_value=[value])
        result = AnalyzeTicketSchemaDrivenUseCase(classifier, extractor, schema).execute("  акт  ")
        classifier.classify.assert_called_once_with("акт")
        extractor.assert_called_once_with(text="акт", frame=slot)
        self.assertEqual(result.category.name, "Документ")
        self.assertEqual(result.specific_slots, [value])
        self.assertIsNone(schema.postprocessor)

    def test_postprocessor_is_a_replaceable_dependency(self):
        frame = Frame([], Category("test"))
        classifier = Mock(spec=ITicketClassifier)
        classifier.classify.return_value = ("test", 1.)
        processor = Mock(spec=ISlotPostprocessor)
        processor.process.return_value = []
        case = AnalyzeTicketSchemaDrivenUseCase(classifier, Mock(),
            InMemorySchemaRepository([frame]), postprocessor=processor)
        case.execute("query")
        processor.process.assert_called_once_with("query", frame, [])

    def test_application_layer_does_not_import_infrastructure(self):
        import application.use_cases as module
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        self.assertFalse(any(isinstance(node, ast.ImportFrom) and
                            (node.module or "").startswith("infrastructure") for node in list(tree.body) + list(ast.walk(next(node for node in tree.body
                            if isinstance(node, ast.ClassDef) and node.name == "AnalyzeTicketSchemaDrivenUseCase")))))

    def test_training_uses_existing_contracts_and_keeps_source_unchanged(self):
        rows = [{"text":"нерпа у Ольхона", "category":"О5",
                 "entities":{"OBJECT_NAME":["нерпа"], "LOCATION":["Ольхона"]}}]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "data.json"
            before = json.dumps(rows, ensure_ascii=False).encode("utf-8")
            path.write_bytes(before)
            trainer = Mock()
            TrainClassifierUseCase(JsonClassificationRepository(str(path)), trainer).execute("new-model")
            trainer.train.assert_called_once_with(texts=["нерпа у Ольхона"], labels=["О5"], output_dir="new-model")
            trainer.reset_mock()
            TrainNerUseCase(trainer, JsonNerRepository(str(path), entity="LOCATION")).execute("new-ner")
            records = trainer.train.call_args.kwargs["dataset_records"]
            self.assertEqual(records[0]["labels"], ["O", "O", "B-LOCATION"])
            self.assertEqual(path.read_bytes(), before)

    def test_ready_bio_preserves_full_entity_names(self):
        rows = [{"tokens":["нерпа", "Ольхон"], "labels":["B-OBJECT_NAME", "B-LOCATION"]}]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "data.json"
            path.write_text(json.dumps(rows), encoding="utf-8")
            self.assertEqual(JsonNerRepository(str(path), "OBJECT_NAME").load_data()[0]["labels"],
                             ["B-OBJECT_NAME", "O"])

    def test_original_generation_classes_and_value_codes_are_consistent(self):
        from tools.data_generation.application.use_cases import GenerateCrossEncoderDataUseCase, GenerateSynonymsUseCase
        from tools.data_generation.domain.bio_tagger import BioTagger
        self.assertIn("n_per_value", inspect.signature(GenerateCrossEncoderDataUseCase.execute).parameters)
        self.assertIsNotNone(GenerateSynonymsUseCase)
        from framework_domain.entity_types import EntityCode
        entity = Entity("OBJECT_NAME", [EntityValue("нерпа", EntityCode("NERPA"))])
        self.assertEqual(BioTagger({"OBJECT_NAME":entity}).tag("нерпа", {"OBJECT_NAME":"нерпа"}).labels,
                         ["B-OBJECT_NAME_NERPA"])


if __name__ == "__main__":
    unittest.main()
