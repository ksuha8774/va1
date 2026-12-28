"""Три независимые разметки из одной Python-схемы и выбор соответствующего обучения."""
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from application.prepare_classification import PrepareFrameClassificationUseCase
from application.training_data import split_classification, training_phrase_key
from framework_domain.entity_types import Category,Frame
from domain.schema import CLASS_SCHEMA
from infrastructure.schema_source import describe_frames, read_schema_details
from infrastructure.schema_repository import InMemorySchemaRepository
from infrastructure.ml.cross_encoder_trainer import split_pairs
from scripts.generate_frame_classification import generate, phrase_groups
import test_eco_data_workflow as workflow


PHRASE_COUNT = sum(len(frame.category.phrases) for frame in CLASS_SCHEMA)
PAIR_COUNT = PHRASE_COUNT * len(CLASS_SCHEMA)


class PreparationTests(unittest.TestCase):
    def test_one_positive_and_all_other_frames_as_negatives_per_phrase(self):
        rows=PrepareFrameClassificationUseCase(InMemorySchemaRepository(CLASS_SCHEMA)).execute('cross_encoder')
        frames = {frame.category.name: frame for frame in CLASS_SCHEMA}
        self.assertEqual(set(frames), {f'О{i}' for i in range(1, 13)} | {f'Г{i}' for i in range(1, 8)}
                         | {f'У{i}' for i in range(1, 4)})
        self.assertEqual(len(rows), PAIR_COUNT)
        grouped={}
        for row in rows:grouped.setdefault(row['query'],[]).append(row)
        self.assertEqual(len(grouped), PHRASE_COUNT)
        for group in grouped.values():
            self.assertEqual(sum(row['label'] for row in group),1)
            self.assertEqual({row['candidate_category'] for row in group}, set(frames))
            for row in group:
                self.assertEqual(row['label'],int(row['category']==row['candidate_category']))
                frame = frames[row['candidate_category']]
                self.assertEqual(row['candidate'],frame.category.description)
    def test_duplicate_phrase_with_conflicting_category_is_rejected(self):
        frames=[Frame([],Category('A',phrases=['нерпа'])),Frame([],Category('B',phrases=['НЕРПА']))]
        with self.assertRaisesRegex(ValueError,'разным категориям'):
            PrepareFrameClassificationUseCase(InMemorySchemaRepository(frames)).execute('classifier')
    def test_empty_or_duplicate_frame_descriptions_are_rejected(self):
        for descriptions in [('', 'other'),('same','SAME')]:
            frames=[Frame([],Category('A',phrases=['нерпа'],description=descriptions[0])),
                    Frame([],Category('B',phrases=['омуль'],description=descriptions[1]))]
            with self.subTest(descriptions=descriptions),self.assertRaises(ValueError):
                PrepareFrameClassificationUseCase(InMemorySchemaRepository(frames)).execute('cross_encoder')
    def test_cross_encoder_train_validation_queries_are_disjoint(self):
        rows=PrepareFrameClassificationUseCase(InMemorySchemaRepository(CLASS_SCHEMA)).execute('cross_encoder')
        train,val,train_queries,val_queries=split_pairs(rows)
        self.assertFalse(set(train_queries)&set(val_queries))
        self.assertEqual(len(train)+len(val), PAIR_COUNT)
        self.assertFalse({row['query'] for row in train}&{row['query'] for row in val})

    def test_declared_phrase_variants_share_a_partition_in_both_preparations(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            schema = root / "schema.py"
            schema.write_text(
                "from framework_domain.entity_types import Category, Frame\n"
                "MODEL_SOURCE_FILES = ('classification_groups.py',)\n"
                "CLASS_SCHEMA = [Frame([], Category('A', ['Лес рядом', 'Лес поблизости', 'Целиком'], 'Лес')), "
                "Frame([], Category('B', ['Берег', 'Причал', 'Гавань'], 'Берег'))]\n",
                encoding="utf-8",
            )
            (root / "classification_groups.py").write_text(
                "CLASSIFICATION_GROUPS = {'локальный поиск': ['Лес рядом', 'Лес поблизости']}\n",
                encoding="utf-8",
            )
            for kind, filename, text_key, split in [
                ("classifier", "dataset_classifier.json", "text", split_classification),
                ("cross_encoder", "cross_encoder_dataset.json", "query", split_pairs),
            ]:
                with self.subTest(kind=kind):
                    target = root / kind
                    generate(kind, target, schema)
                    rows = json.loads((target / filename).read_bytes())
                    grouped = {row[text_key] for row in rows if row.get("group_id") == "template/локальный поиск"}
                    self.assertEqual(grouped, {"Лес рядом", "Лес поблизости"})
                    train, validation = split(rows)[:2]
                    self.assertTrue(any(grouped <= {row[text_key] for row in part} for part in (train, validation)))
                    self.assertFalse({r.get("group_id") for r in train if r.get("group_id")}
                                     & {r.get("group_id") for r in validation if r.get("group_id")})

    def test_variant_groups_reject_phrases_missing_from_the_schema(self):
        frames = [Frame([], Category("A", ["Лес рядом", "Лес поблизости"], "Лес"))]
        content = 'CLASSIFICATION_GROUPS = {"a": ["Лес рядом", "Удалённый пример"]}'.encode()
        with self.assertRaisesRegex(ValueError, "отсутствует в схеме"):
            phrase_groups({"classification_groups.py": content}, frames)

    def test_reserved_intent_holdout_covers_each_frame_and_is_disjoint(self):
        root = Path(__file__).resolve().parents[1]
        data = root / "data" / "joint_training"
        holdout = json.loads((data / "intent_independent_stage03_v1.json").read_bytes())
        diagnostic = json.loads((data / "external_checks.json").read_bytes())
        counts = {frame.category.name: 0 for frame in CLASS_SCHEMA}
        training = {training_phrase_key(text) for frame in CLASS_SCHEMA for text in frame.category.phrases}
        already_seen = training | {training_phrase_key(row["text"]) for row in diagnostic}
        for row in holdout:
            key = training_phrase_key(row["text"])
            self.assertNotIn(key, already_seen)
            already_seen.add(key)
            counts[row["class"]] += 1
        self.assertEqual(set(counts.values()), {4})


class ThreePreparationWebTests(unittest.TestCase):
    setUp=workflow.EcoWorkflowTests.setUp
    tearDown=workflow.EcoWorkflowTests.tearDown
    set_frames=workflow.EcoWorkflowTests.set_frames

    def prepare(self,kind):
        response=self.client.post('/api/eco/preparations',json={'kind':kind})
        self.assertEqual(response.status_code,200,response.text)
        job_id=response.json()['id'];deadline=time.monotonic()+45
        while time.monotonic()<deadline:
            job=self.client.get('/api/eco/preparations/'+job_id).json()
            if job['status'] in {'done','error'}:
                self.assertEqual(job['status'],'done',job)
                return job
            time.sleep(.1)
        self.fail('Подготовка не завершилась')
    def test_three_independent_outputs_and_training_catalog(self):
        self.set_frames(describe_frames(CLASS_SCHEMA))
        ner=self.prepare('ner');bert=self.prepare('classifier');cross=self.prepare('cross_encoder')
        self.assertEqual(ner['records'], PHRASE_COUNT)
        self.assertEqual((bert['ready_records'],cross['ready_records']), (PHRASE_COUNT, PAIR_COUNT))
        self.assertEqual((cross['summary']['positives'],cross['summary']['negatives']),
                         (PHRASE_COUNT, PAIR_COUNT - PHRASE_COUNT))
        self.assertNotIn('dataset_classifier.json',self.data.available_artifacts(ner['id']))
        self.assertEqual(set(self.data.available_artifacts(bert['id'])),{'schema.py','entities.py','manifest.json','dataset_classifier.json'})
        self.assertEqual(set(self.data.available_artifacts(cross['id'])),{'schema.py','entities.py','manifest.json','cross_encoder_dataset.json'})
        catalog=self.training.catalog()
        self.assertEqual({row['task'] for row in catalog},{'classifier','cross_encoder','OBJECT_NAME','LOCATION','FEATURE'})
        self.assertEqual(next(row['count'] for row in catalog if row['task']=='classifier'), PHRASE_COUNT)
        self.assertEqual(next(row['count'] for row in catalog if row['task']=='cross_encoder'), PAIR_COUNT)
        self.assertEqual(self.client.get(f"/api/eco/preparations/{ner['id']}/files/dataset_classifier.json").status_code,404)
    def test_classification_does_not_require_ner_matches(self):
        frames=describe_frames(CLASS_SCHEMA)
        frames[0]['phrases']=['Расскажи про абракадабру']
        self.set_frames(frames)
        job=self.prepare('classifier')
        self.assertEqual(job['needs_review'],0)
        records=json.loads(self.data.artifact(job['id'],'dataset_classifier.json').read_text(encoding='utf-8'))
        self.assertIn({'text':'Расскажи про абракадабру','class':'О1'},records)

    def test_declared_model_sources_are_snapshotted_and_invalidate_previous_preparation(self):
        self.set_frames(describe_frames(CLASS_SCHEMA))
        helper = self.source.with_name("sample_phrases.py")
        before = 'PHRASE = "Контрольный запрос 1"\n'.encode("utf-8")
        after = 'PHRASE = "Контрольный запрос 2"\n'.encode("utf-8")
        helper.write_bytes(before)
        with self.source.open("a", encoding="utf-8") as source:
            source.write('\nfrom .sample_phrases import PHRASE\n'
                         'MODEL_SOURCE_FILES = ("sample_phrases.py",)\n'
                         'CLASS_SCHEMA[0].category.phrases[0] = PHRASE\n')

        job = self.prepare("cross_encoder")
        job_id = job["id"]
        self.assertIn(helper.name, self.data.available_artifacts(job_id))
        response = self.client.get(f"/api/eco/preparations/{job_id}/download")
        self.assertEqual(response.status_code, 200)
        with ZipFile(io.BytesIO(response.content)) as archive:
            self.assertEqual(archive.read(helper.name), before)
        snapshot = self.data.artifact(job_id, "schema.py")
        self.assertEqual(read_schema_details(snapshot)[0][0].category.phrases[0], "Контрольный запрос 1")
        entry = next(row for row in self.training.catalog() if row["task"] == "cross_encoder")
        with patch.object(self.training, "missing_dependencies", return_value=[]), patch("infrastructure.schema_workspace.Thread"):
            result = self.training.start("cross_encoder", entry["id"], 1, "base")
        training_source = (self.root / result["output"]).parent / "source"
        self.assertEqual((training_source / helper.name).read_bytes(), before)

        stamp = helper.stat()
        helper.write_bytes(after)
        os.utime(helper, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        self.assertTrue(self.data.job(job_id)["stale_source"])
        self.assertEqual(self.training.catalog(), [])
        self.assertEqual(read_schema_details(self.source)[0][0].category.phrases[0], "Контрольный запрос 2")
        self.assertEqual(read_schema_details(snapshot)[0][0].category.phrases[0], "Контрольный запрос 1")

    def test_wrong_dataset_kind_cannot_start_training(self):
        self.set_frames(describe_frames(CLASS_SCHEMA));job=self.prepare('cross_encoder')
        cross=next(row for row in self.training.catalog() if row['task']=='cross_encoder')
        with patch.object(self.training,'missing_dependencies',return_value=[]),patch('infrastructure.schema_workspace.Thread') as thread:
            response=self.client.post('/api/eco/training',json={'task':'classifier','dataset_id':cross['id'],'source':'base'})
            self.assertEqual(response.status_code,422);thread.assert_not_called()
            response=self.client.post('/api/eco/training',json={'task':'cross_encoder','dataset_id':cross['id'],'source':'base','epochs':2,'device':'cpu'})
            self.assertEqual(response.status_code,200,response.text)
            command=thread.call_args.kwargs['args'][1]
            self.assertTrue(command[2].endswith('train_cross_encoder.py'))
            self.assertEqual(command[command.index('--epochs')+1],'2')
            self.assertEqual(len(json.loads(Path(command[command.index('--dataset')+1]).read_text(encoding='utf-8'))), PAIR_COUNT)
    def test_classification_does_not_become_stale_when_ner_dictionary_changes(self):
        self.set_frames(describe_frames(CLASS_SCHEMA));job=self.prepare('classifier')
        from infrastructure.schema_workspace import sha256
        def changed(path):return 'changed' if Path(path).name=='entities.py' else sha256(path)
        with patch('infrastructure.schema_workspace.sha256',side_effect=changed):
            self.assertFalse(self.data.job(job['id'])['stale_dictionary'])
            self.assertTrue(self.training.catalog())
    def test_three_buttons_and_cross_encoder_training_option(self):
        html=self.client.get('/').text
        for marker in ['id="create-bio"','id="prepare-classifier"','id="prepare-cross-encoder"','value="cross_encoder"']:
            self.assertIn(marker,html)
        self.assertEqual(self.client.post('/api/eco/preparations',json={'kind':'wrong'}).status_code,422)


if __name__=='__main__':unittest.main()
