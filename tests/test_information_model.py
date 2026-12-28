import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile
from contextlib import contextmanager

from application.information_model_training import ImportBioPhrasesUseCase, ExportInformationModelBioUseCase, discover_bio_files
from application.use_cases_train import TrainNerUseCase
from framework_domain.bio_conversion import from_bio, from_spans, to_bio
from framework_domain.entity_types import Category, Entity, Frame, SlotDescription, TrainingPhrase
from framework_domain.training_model import InformationModel
from infrastructure.data.information_model_repository import (
    JsonInformationModelRepository, InformationModelNerRepository, InformationModelClassificationRepository,
    model_from_dict, model_to_dict, ner_records,
)


def fixture():
    entities = {name: Entity(name) for name in ["OBJECT_NAME", "LOCATION", "ORDER_MAIN", "DOCUMENT"]}
    slots = [SlotDescription(entity) for entity in entities.values()]
    frames = [Frame(slots, Category("О5")), Frame([slots[0]], Category("О1"))]
    return entities, slots, frames


def row(labels=None, category="О5"):
    result = {"text": "Нерпа у Иркутска", "tokens": ["Нерпа", "у", "Иркутска"],
              "labels": labels or ["B-OBJECT_NAME", "O", "B-LOCATION"]}
    if category is not None:
        result["class"] = category
    return result


class BioConversionTests(unittest.TestCase):
    def setUp(self):
        self.entities, self.slots, self.frames = fixture()

    def test_exact_bio_roundtrip_keeps_text_tokens_and_boundaries(self):
        original = {"text":"🦭\tБайкальская нерпа, нерпа!", "tokens":["🦭","Байкальская","нерпа",",","нерпа","!"],
                    "labels":["O","B-OBJECT_NAME","I-OBJECT_NAME","O","B-OBJECT_NAME","O"]}
        phrase = from_bio(original,self.entities)
        self.assertEqual(to_bio(phrase),original)
        self.assertEqual([phrase.text[m.start:m.end] for m in phrase.mentions],["Байкальская нерпа","нерпа"])

    def test_preserves_original_hyphen_tokenization(self):
        original = {"text":"счет-фактура", "tokens":["счет","-","фактура"],
                    "labels":["B-DOCUMENT_SF","I-DOCUMENT_SF","I-DOCUMENT_SF"]}
        phrase = from_bio(original,self.entities)
        self.assertEqual(to_bio(phrase),original)
        self.assertEqual(phrase.mentions[0].entity_code.code,"SF")
        self.assertEqual(to_bio(phrase,use_codes=False)["labels"],["B-DOCUMENT","I-DOCUMENT","I-DOCUMENT"])

    def test_entity_with_underscores_is_resolved_before_value_code(self):
        phrase = from_bio({"text":"заказ", "tokens":["заказ"], "labels":["B-ORDER_MAIN_MAIN"]},self.entities)
        self.assertIs(phrase.mentions[0].entity,self.entities["ORDER_MAIN"])
        self.assertEqual(phrase.mentions[0].entity_code.code,"MAIN")

    def test_rejects_invalid_bio_instead_of_silently_fixing_it(self):
        for labels in [["I-OBJECT_NAME","O","O"], ["B-OBJECT_NAME","I-LOCATION","O"],
                       ["B-NOT_A_KNOWN_ENTITY","O","O"], ["B-LOCATION_","O","O"], ["O"]]:
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                from_bio(row(labels),self.entities)

    def test_rejects_tokens_missing_source_characters(self):
        source = row()
        source["tokens"] = ["Нерпа","Иркутска"]
        source["labels"] = ["B-OBJECT_NAME","B-LOCATION"]
        with self.assertRaises(ValueError):
            from_bio(source,self.entities)

    def test_unknown_annotation_cannot_become_negative_example(self):
        phrase = from_bio(row(["B-OBJECT_NAME","O","O"]),self.entities)
        with self.assertRaises(ValueError):
            to_bio(phrase,entity="LOCATION")
        negative = from_bio(row(["O","O","O"]),self.entities,["LOCATION"])
        self.assertEqual(to_bio(negative,entity="LOCATION")["labels"],["O","O","O"])

    def test_rejects_overlaps_and_partial_token_boundaries(self):
        for spans in [[{"entity":"LOCATION","start":1,"end":5}],
                      [{"entity":"LOCATION","start":0,"end":5},{"entity":"OBJECT_NAME","start":0,"end":5}]]:
            with self.subTest(spans=spans), self.assertRaises(ValueError):
                from_spans("Нерпа",spans,self.entities,self.entities)


class InformationModelTests(unittest.TestCase):
    def setUp(self):
        self.entities,self.slots,self.frames = fixture()
        scratch = Path(__file__).resolve().parents[1] / ".tmp"
        scratch.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=scratch)
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def write(self,name,records):
        path = self.root / name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(records,ensure_ascii=False),encoding="utf-8")
        return path

    def migrate(self,paths,**kwargs):
        return ImportBioPhrasesUseCase(self.frames,self.slots,kwargs.pop("aliases",None)).execute(paths,self.root,**kwargs)

    def test_import_attaches_phrase_to_category_frame_and_entity(self):
        model,report = self.migrate([self.write("dataset.json",[row()])])
        frame = model.get_frame("О5")
        self.assertEqual(len(frame.training_phrases),1)
        self.assertIs(frame.training_phrases,frame.category.training_phrases)
        self.assertIn(row()["text"],frame.category.phrases)
        phrase = frame.training_phrases[0]
        self.assertIs(phrase.mentions[0].entity,model.entities["OBJECT_NAME"])
        example = model.entities["OBJECT_NAME"].training_phrases[0]
        self.assertEqual(example.category_name,"О5")
        self.assertEqual(example.text[example.start:example.end],"Нерпа")
        model.rebuild_indexes()
        self.assertEqual(len(model.entities["OBJECT_NAME"].training_phrases),1)
        self.assertEqual(self.frames[0].training_phrases,[])
        self.assertEqual(report["accounted_bio_rows"],1)

    def test_missing_category_uses_only_unique_exact_text(self):
        explicit = self.write("dataset.json",[row(["B-OBJECT_NAME","O","O"])])
        partial = self.write("dataset_LOCATION.json",[row(["O","O","B-LOCATION"],None)])
        model,_ = self.migrate([explicit,partial])
        phrase = model.get_frame("О5").training_phrases[0]
        self.assertEqual({m.entity.name for m in phrase.mentions},{"LOCATION","OBJECT_NAME"})
        self.assertEqual(model.pending,[])
        self.assertEqual(set(phrase.annotated_entities),{"LOCATION","OBJECT_NAME"})

    def test_no_category_is_not_guessed_from_sentence_meaning(self):
        model,_ = self.migrate([self.write("dataset_OBJECT_NAME.json",[row(["B-OBJECT_NAME","O","O"],None)])])
        self.assertEqual(model.statistics()["training_phrases"],0)
        self.assertEqual(model.pending[0]["reason"],"missing_category")
        self.assertEqual(model.pending[0]["record"]["labels"],["B-OBJECT_NAME","O","O"])

    def test_explicit_old_category_is_preserved_without_fuzzy_mapping(self):
        model,_ = self.migrate([self.write("dataset.json",[row(category="Старая точная категория")])])
        self.assertIsNotNone(model.get_frame("Старая точная категория"))
        self.assertEqual(model.get_frame("О5").training_phrases,[])

    def test_checked_alias_and_idempotent_migration(self):
        path = self.write("dataset.json",[row(category="old"),row(category="old")])
        first,_ = self.migrate([path],aliases={"old":"О5"})
        second,_ = self.migrate([path],aliases={"old":"О5"})
        self.assertEqual(first.statistics(),second.statistics())
        self.assertEqual(len(first.get_frame("О5").training_phrases),1)
        self.assertEqual(len(first.get_frame("О5").training_phrases[0].sources),2)
        self.assertIsNone(first.get_frame("old"))

    def test_global_partial_layers_merge_without_false_negative_conflicts(self):
        path = self.write("dataset.json",[row(["B-OBJECT_NAME","O","O"]),row(["O","O","B-LOCATION"])])
        model,_ = self.migrate([path])
        self.assertEqual(model.pending,[])
        self.assertEqual(to_bio(model.get_frame("О5").training_phrases[0])["labels"],row()["labels"])
        self.assertEqual(list(ner_records(model,"DOCUMENT")),[])

    def test_conflicting_categories_are_all_queued(self):
        model,_ = self.migrate([self.write("dataset.json",[row(category="О1"),row(category="О5")])])
        self.assertEqual(model.statistics()["training_phrases"],0)
        self.assertEqual({item["reason"] for item in model.pending},{"category_conflict"})
        self.assertEqual(len(model.pending),2)

    def test_conflicting_annotations_are_all_queued(self):
        path = self.write("dataset_LOCATION.json",[row(["O","O","B-LOCATION"]),row(["O","O","O"])])
        model,_ = self.migrate([path])
        self.assertEqual(model.statistics()["training_phrases"],0)
        self.assertEqual({item["reason"] for item in model.pending},{"annotation_conflict"})

    def test_invalid_source_is_preserved_in_review_queue(self):
        source = row(["B-NOT_KNOWN","O","O"])
        model,report = self.migrate([self.write("dataset.json",[source])])
        self.assertEqual(model.pending[0]["record"],source)
        self.assertEqual(report["pending_reasons"],{"invalid_bio":1})

    def test_holdout_cannot_leak_into_training(self):
        path = self.write("tools/data_generation/runs/test/dataset_OBJECT_NAME_holdout.json",[row()])
        self.assertEqual(discover_bio_files(self.root),[])
        with self.assertRaises(ValueError):
            self.migrate([path])

    def test_json_roundtrip_restores_shared_entities_and_indexes(self):
        model,_ = self.migrate([self.write("dataset.json",[row()])])
        repository = JsonInformationModelRepository(self.root / "model.json")
        repository.save(model)
        loaded = JsonInformationModelRepository(repository.path).load()
        self.assertEqual(loaded.statistics(),model.statistics())
        self.assertIs(loaded.get_frame("О5").training_phrases[0].mentions[0].entity,loaded.entities["OBJECT_NAME"])
        self.assertEqual(model_to_dict(loaded),model_to_dict(model))

    def test_plain_seed_phrases_never_generate_fake_all_O_ner_rows(self):
        model = InformationModel.from_schema(self.frames,self.slots)
        model.get_frame("О5").category.phrases.append("Фраза без разметки")
        self.assertEqual(list(ner_records(model,"LOCATION")),[])

    def test_export_is_consumed_by_existing_ner_use_case(self):
        model,_ = self.migrate([self.write("dataset.json",[row()])])
        model_path = self.root / "model.json"
        JsonInformationModelRepository(model_path).save(model)
        counts = ExportInformationModelBioUseCase().execute(model,self.root / "export")
        self.assertEqual(counts["dataset_LOCATION.json"],1)
        self.assertEqual(counts["dataset_DOCUMENT.json"],0)
        self.assertEqual(counts["dataset.json"],0)  # Неизвестна полная разметка всех четырёх сущностей.
        trainer = Mock()
        repository = InformationModelNerRepository(model_path,entity="LOCATION")
        TrainNerUseCase(trainer,repository).execute(str(self.root / "weights"))
        actual = trainer.train.call_args.kwargs["dataset_records"][0]
        self.assertEqual(actual["class"],"О5")
        self.assertEqual(actual["labels"],["O","O","B-LOCATION"])
        texts,labels = InformationModelClassificationRepository(model_path).load_data()
        self.assertEqual((texts,labels),([row()["text"]],["О5"]))

    def test_reviewed_override_replaces_old_label_and_removes_pending(self):
        source = self.write("dataset_OBJECT_NAME.json",[row(["B-OBJECT_NAME","O","O"],None)])
        model,_ = self.migrate([source])
        repository = JsonInformationModelRepository(self.root / "model.json")
        repository.save(model)
        repository.approve({"text":row()["text"],"category":"О5","reviewed":True,"id":"reviewed",
                            "spans":[{"entity":"OBJECT_NAME","start":0,"end":5},
                                     {"entity":"LOCATION","start":8,"end":16}]},model.pending[0]["id"])
        updated = repository.load()
        self.assertEqual(updated.pending,[])
        self.assertEqual(updated.get_frame("О5").training_phrases[0].category_origin,"reviewed")
        self.assertEqual(len(list(ner_records(updated))),1)

    def test_invalid_model_version_is_rejected(self):
        with self.assertRaises(ValueError):
            model_from_dict({"format_version":999})

    @contextmanager
    def api_for(self,model):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from infrastructure.web_workspace import AnnotationStore, TrainingWorkspace
        import web_workspace_api as api
        path = self.root / "data" / "information_model.json"
        JsonInformationModelRepository(path).save(model)
        store = AnnotationStore(self.root,["О1","О5"],self.entities)
        training = TrainingWorkspace(self.root,store)
        app = FastAPI()
        app.include_router(api.router)
        with patch.object(api,"annotations",store), patch.object(api,"training",training):
            yield TestClient(app),training

    def test_web_review_moves_pending_phrase_into_model(self):
        model,_ = self.migrate([self.write("dataset_OBJECT_NAME.json",[row(["B-OBJECT_NAME","O","O"],None)])])
        with self.api_for(model) as (client,_):
            pending = client.get("/api/information-model/pending").json()
            self.assertEqual(pending["count"],1)
            self.assertEqual(pending["item"]["category"],"")
            response = client.post("/api/annotations",json={"text":row()["text"],"category":"О5","reviewed":True,
                "pending_id":pending["item"]["id"],"spans":[{"entity":"OBJECT_NAME","start":0,"end":5},
                    {"entity":"LOCATION","start":8,"end":16}]})
            self.assertEqual(response.status_code,200,response.text)
            self.assertTrue(response.json()["information_model_updated"])
            self.assertEqual(client.get("/api/information-model/pending").json()["count"],0)
            exported = client.get("/api/information-model/export")
            with zipfile.ZipFile(io.BytesIO(exported.content)) as archive:
                actual = json.loads(archive.read("dataset_LOCATION.json"))[0]
                self.assertEqual(actual["class"],"О5")
                self.assertEqual(actual["labels"],["O","O","B-LOCATION"])

    def test_web_training_takes_snapshot_directly_from_information_model(self):
        rows = [{"text":f"Нерпа у Иркутска {i}","tokens":["Нерпа","у","Иркутска",str(i)],
                 "labels":["B-OBJECT_NAME","O","B-LOCATION_CITY","O"],"class":"О5"} for i in range(10)]
        model,_ = self.migrate([self.write("dataset.json",rows)])
        with self.api_for(model) as (client,training):
            with patch.object(training,"missing_dependencies",return_value=[]), patch("infrastructure.web_workspace.Thread") as thread:
                response = client.post("/api/training",json={"task":"LOCATION","dataset_id":"model:LOCATION","epochs":2,"source":"base"})
                self.assertEqual(response.status_code,200,response.text)
                cmd = thread.call_args.kwargs["args"][1]
                dataset = Path(cmd[cmd.index("--dataset")+1])
                records = json.loads(dataset.read_text(encoding="utf-8"))
                self.assertEqual(len(records),10)
                self.assertEqual(records[0]["labels"],["O","O","B-LOCATION","O"])


if __name__ == "__main__":
    unittest.main()
