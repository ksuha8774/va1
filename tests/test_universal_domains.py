"""Две независимые области с одинаковыми именами сущностей: данные, веса и API."""
import io,json,shutil,sys,tempfile,time,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
import schema_web_app as server
from active_fixture import install
from infrastructure.domain_profiles import DomainRegistry
from infrastructure.schema_source import read_schema_details
from infrastructure.schema_workspace import SchemaDataWorkspace,SchemaTrainingWorkspace,TrainingCoordinator
from scripts.generate_frame_bio import generate

ROOT=Path(__file__).resolve().parents[1]

class UniversalDomainsTests(unittest.TestCase):
    def setUp(self):
        (ROOT/'.tmp').mkdir(exist_ok=True)
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'.tmp');self.root=Path(self.tmp.name)
        for name in ['library','other']:
            folder=self.root/'domains'/name;folder.mkdir(parents=True)
            for filename in ['schema.py','entities.py']:shutil.copyfile(ROOT/'tests/fixtures/library'/filename,folder/filename)
            schema=folder/'schema.py';schema.write_text(schema.read_text(encoding='utf-8').replace('Учебный пример: библиотека',name),encoding='utf-8')
        install(self.root, self.root / "domains/library", "library")
        self.registry=DomainRegistry(self.root);self.coordinator=TrainingCoordinator()
        self.patches=[patch.object(server,'ROOT',self.root),
                      patch.object(server,'workspaces',{}),patch.object(server,'adapters',{}),patch.object(server,'coordinator',self.coordinator)]
        for p in self.patches:p.start()
        self.client=TestClient(server.app)
    def tearDown(self):
        for p in self.patches:p.stop()
        self.tmp.cleanup()
    def prepare(self,domain,kind):
        response=self.client.post('/api/preparations',json={'domain_id':domain,'kind':kind})
        self.assertEqual(response.status_code,200,response.text);job_id=response.json()['id']
        end=time.monotonic()+45
        while time.monotonic()<end:
            result=self.client.get(f'/api/preparations/{job_id}',params={'domain_id':domain}).json()
            if result['status'] in {'done','error'}:
                self.assertEqual(result['status'],'done',result);return result
            time.sleep(.1)
        self.fail('Подготовка не завершилась')
    def test_catalog_only_exposes_the_active_unregistered_model(self):
        rows=self.client.get('/api/domains').json()['domains']
        self.assertEqual({row['id'] for row in rows},{'library'})
        workspace=self.client.get('/api/workspace?domain_id=library').json()
        self.assertEqual(workspace['ner_entities'],['AUTHOR','BOOK_TITLE'])
        self.assertEqual(set(workspace['categories']),{'BOOK_INFO','BOOK_FIND'})
        self.assertEqual(workspace['current_models'],{})
        status=self.client.get('/api/status?domain_id=library').json()
        self.assertFalse(status['analysis_available']);self.assertEqual(status['modes'],[])
        self.assertIn('classifier',status['model_errors'])
    def test_fresh_entities_and_same_name_in_other_domain_are_isolated(self):
        path=self.root/'domains/library/entities.py'
        path.write_text(path.read_text(encoding='utf-8').replace("value='толстой'","value='другой автор'"),encoding='utf-8')
        a=read_schema_details(self.root/'domains/library/schema.py')[0]
        b=read_schema_details(self.root/'domains/other/schema.py')[0]
        self.assertEqual(a[0].slots[1].entity.values[0].value,'другой автор')
        self.assertEqual(b[0].slots[1].entity.values[0].value,'толстой')
        # Также принимается привычный from domain.entities import S_...,
        # но только внутри выбранной схемы, без глобальной замены модуля.
        source=self.root/'domains/library/schema.py'
        source.write_text(source.read_text(encoding='utf-8').replace('from .entities import','from domain.entities import'),encoding='utf-8')
        self.assertEqual(read_schema_details(source)[0][0].slots[1].entity.values[0].value,'другой автор')
    def test_default_ner_selection_comes_from_slots(self):
        path=self.root/'domains/library/schema.py'
        path.write_text(path.read_text(encoding='utf-8').replace("NER_ENTITIES=['BOOK_TITLE','AUTHOR']",''),encoding='utf-8')
        self.assertEqual(read_schema_details(path)[2]['ner_entities'],['AUTHOR','BOOK_TITLE'])
    def test_main_dictionary_refresh_reuses_framework_classes_without_global_mutation(self):
        from framework_domain.entity_types import Frame,Entity
        core=sys.modules[Frame.__module__]
        folder=self.root/'main_source';folder.mkdir()
        dictionary=folder/'entities.py';shutil.copyfile(ROOT/'domain/entities.py',dictionary)
        with dictionary.open('a',encoding='utf-8') as stream:
            stream.write("\nE_NEW_SLOT=Entity('NEW_SLOT',values=[EntityValue('новое значение')])\nS_NEW_SLOT=SlotDescription(E_NEW_SLOT)\n")
        schema=folder/'schema.py';schema.write_text("from domain.entities import Category,Frame,S_NEW_SLOT\nCLASS_SCHEMA=[Frame(category=Category('X',phrases=['новое значение']),slots=[S_NEW_SLOT])]\n",encoding='utf-8')
        with patch.object(core,'__file__',str(dictionary)):
            frames,_,_=read_schema_details(schema)
        self.assertIs(type(frames[0]),Frame)
        self.assertIs(type(frames[0].slots[0].entity),Entity)
        self.assertEqual(frames[0].slots[0].entity.name,'NEW_SLOT')
        self.assertFalse(hasattr(core,'S_NEW_SLOT'))
    def test_unsafe_names_and_invalid_ner_configuration_are_rejected(self):
        path=self.root/'domains/library/entities.py'
        path.write_text(path.read_text(encoding='utf-8').replace("name='AUTHOR'","name='../AUTHOR'"),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'имя сущности'):self.registry.get('library').load()
        with self.assertRaises(ValueError):self.registry.get('../other')
    def test_invalid_domain_does_not_prevent_other_domain_from_loading(self):
        (self.root/'domains/other/schema.py').write_text('FRAME = (',encoding='utf-8')
        catalog=self.client.get('/api/domains').json()['domains']
        self.assertEqual([row['id'] for row in catalog], ['library'])
        self.assertEqual(self.client.get('/api/workspace?domain_id=library').status_code,200)
    def test_generic_bio_exports_full_entity_names_and_dictionary_snapshot(self):
        job=self.prepare('library','ner')
        # Every phrase has a title OR author. The second layer is not reviewed;
        # formerly it was exported as an implicit all-O negative.
        self.assertEqual((job['ready_records'],job['needs_review']),(0,24))
        self.assertEqual((job['entity_examples'],job['ready_entity_phrases']),(24,24))
        self.assertTrue(job['preview'])
        self.assertEqual(set(job['counts']),{'dataset.json','dataset_AUTHOR.json','dataset_BOOK_TITLE.json'})
        response=self.client.get(f"/api/preparations/{job['id']}/download?domain_id=library")
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            self.assertIn('entities.py',archive.namelist())
            self.assertNotIn('dataset_OBJECT_NAME.json',archive.namelist())
            rows=json.loads(archive.read('dataset_BOOK_TITLE.json'))
            self.assertEqual(len(rows),12)
            self.assertEqual(len(json.loads(archive.read('dataset_AUTHOR.json'))),12)
            self.assertTrue(any('B-BOOK_TITLE' in row['labels'] for row in rows))
            self.assertTrue(all(set(row['labels'])<={'O','B-BOOK_TITLE','I-BOOK_TITLE'} for row in rows))
    def test_classifier_and_pairs_use_only_selected_frames(self):
        classifier=self.prepare('library','classifier');pairs=self.prepare('library','cross_encoder')
        self.assertEqual(classifier['ready_records'],24)
        self.assertEqual(pairs['ready_records'],48)
        self.assertEqual((pairs['summary']['positives'],pairs['summary']['negatives']),(24,24))
        self.assertEqual(self.client.get('/api/workspace?domain_id=other').status_code,422)
        self.assertEqual(self.client.get(f"/api/preparations/{pairs['id']}?domain_id=other").status_code,404)
    def test_cross_domain_training_and_artifact_access_are_rejected(self):
        job=self.prepare('library','classifier')
        with patch('infrastructure.schema_workspace.Thread') as thread:
            response=self.client.post('/api/training',json={'domain_id':'other','task':'classifier','dataset_id':job['id']+':classifier','source':'base'})
            self.assertEqual(response.status_code,422);thread.assert_not_called()
        self.assertEqual(self.client.get(f"/api/preparations/{job['id']}/files/dataset_classifier.json?domain_id=other").status_code,404)
    def test_only_selected_dictionary_invalidates_ner_and_classification_stays_independent(self):
        a=self.prepare('library','ner');c=self.prepare('library','classifier')
        path=self.root/'domain/entities.py';path.write_text(path.read_text(encoding='utf-8')+'\n# Изменение словаря\n',encoding='utf-8')
        self.assertTrue(server.selected('library')[0].job(a['id'])['stale_dictionary'])
        self.assertEqual(self.client.get('/api/workspace?domain_id=other').status_code,422)
        self.assertFalse(server.selected('library')[0].job(c['id'])['stale_dictionary'])
    def test_training_uses_domain_path_and_records_source_provenance(self):
        job=self.prepare('library','cross_encoder')
        with patch('infrastructure.schema_workspace.Thread') as thread:
            response=self.client.post('/api/training',json={'domain_id':'library','task':'cross_encoder','dataset_id':job['id']+':cross_encoder','source':'base','epochs':2,'device':'cpu'})
            self.assertEqual(response.status_code,200,response.text)
            result=response.json();command=thread.call_args.kwargs['args'][1]
            self.assertIn('models/domains/library/runs/',result['output'].replace('\\','/'))
            self.assertEqual(command[command.index('--base-model')+1],'DeepPavlov/rubert-base-cased')
            output=self.root/result['output'];self.assertTrue((output.parent/'source/entities.py').is_file())
            saved=json.loads((output.parent/'run.json').read_text(encoding='utf-8'))
            self.assertEqual(saved['domain_id'],'library');self.assertTrue(saved['dataset_sha256'])
            self.assertEqual(len(json.loads((output.parent/'dataset.json').read_text(encoding='utf-8'))),48)
    def test_current_weights_never_fall_back_to_another_domain(self):
        job=self.prepare('library','classifier')
        response=self.client.post('/api/training',json={'domain_id':'library','task':'classifier','dataset_id':job['id']+':classifier','source':'current'})
        self.assertEqual(response.status_code,422);self.assertIn('нет обученной модели',response.json()['detail'])
        folder=self.root/'models/domains/other/runs/20260101/model';folder.mkdir(parents=True);(folder/'config.json').write_text('{}')
        (folder/'model.safetensors').touch()
        (folder.parent/'run.json').write_text(json.dumps({'id':'20260101','domain_id':'other','task':'classifier','status':'done'}))
        self.assertEqual(server.selected('library')[1].current_models(),{})
        self.assertIn('classifier',self.registry.get('other').current_models())
        self.assertEqual(self.client.get('/api/status?domain_id=other').status_code,422)
    def test_current_model_configuration_cannot_point_to_another_domain(self):
        path=self.root/'domains/library/schema.py'
        path.write_text(path.read_text(encoding='utf-8')+"\nCURRENT_MODELS={'classifier':'models/domains/other/model'}\n",encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'CURRENT_MODELS'):self.registry.get('library').configured_models()
    def test_one_training_coordinator_prevents_simultaneous_cross_domain_training(self):
        a=self.prepare('library','classifier')
        with patch('infrastructure.schema_workspace.Thread'):
            first=self.client.post('/api/training',json={'domain_id':'library','task':'classifier','dataset_id':a['id']+':classifier','source':'base','device':'cpu'})
            self.assertEqual(first.status_code,200)
            second=self.client.post('/api/training',json={'domain_id':'library','task':'classifier','dataset_id':a['id']+':classifier','source':'base','device':'cpu'})
            self.assertEqual(second.status_code,422);self.assertIn('уже выполняется',second.json()['detail'])
        self.assertEqual(self.client.get('/api/training/'+first.json()['id']+'?domain_id=other').status_code,404)

    def test_unavailable_cuda_rejects_start_and_ready_cuda_uses_separate_python(self):
        job=self.prepare('library','classifier')
        body={'domain_id':'library','task':'classifier','dataset_id':job['id']+':classifier'}
        gpu_python=self.root/'cuda'/'python.exe'
        with patch('infrastructure.schema_workspace.runtime') as runtime, \
                patch('infrastructure.schema_workspace.probe_cuda') as probe, \
                patch('infrastructure.schema_workspace.Thread') as thread:
            runtime.return_value.python=gpu_python
            probe.return_value={'ready':False,'error':'CUDA недоступна'}
            rejected=self.client.post('/api/training',json=body)
            self.assertEqual(rejected.status_code,422,rejected.text)
            self.assertIn('CUDA',rejected.json()['detail'])
            thread.assert_not_called()
            self.assertFalse((self.root/'models').exists())
            probe.return_value={'ready':True,'device_name':'RTX fixture'}
            response=self.client.post('/api/training',json=body)
            self.assertEqual(response.status_code,200,response.text)
            result=response.json()
            command=thread.call_args.kwargs['args'][1]
            self.assertEqual(command[0],str(gpu_python))
            self.assertEqual(command[command.index('--device')+1],'cuda')
            self.assertEqual((result['device'],result['device_name']),('cuda','RTX fixture'))
            runtime.return_value.reserve_gpu.assert_called_once()
    def test_classification_only_schema_can_have_empty_slots(self):
        path=self.root/'domain/schema.py';path.write_text(path.read_text(encoding='utf-8').replace('slots=[S_BOOK_TITLE,S_AUTHOR]','slots=[]').replace("NER_ENTITIES=['BOOK_TITLE','AUTHOR']","NER_ENTITIES=[]"),encoding='utf-8')
        response=self.client.post('/api/preparations',json={'domain_id':'library','kind':'ner'})
        self.assertEqual(response.status_code,422)
        self.assertEqual(self.prepare('library','classifier')['ready_records'],24)

if __name__=='__main__':unittest.main()
