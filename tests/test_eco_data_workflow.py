"""schema.py → словарный BIO → наборы для обучения. Модели не обучаются."""
import io,json,tempfile,time,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
import schema_web_app as eco_web_app
from domain.schema import CLASS_SCHEMA
from infrastructure.eco_workspace import EcoDataWorkspace,EcoTrainingWorkspace
from infrastructure.domain_profiles import DomainProfile
from infrastructure.schema_source import SCHEMA_FORMAT,describe_frames
ROOT=Path(__file__).resolve().parents[1]

def sample():
    return [{"category":"О5","phrases":["Где встречается байкальская нерпа около Ольхона"],
             "slots":["OBJECT_NAME","LOCATION","MODALITY","OBJECT_TYPE"]}]

class EcoWorkflowTests(unittest.TestCase):
    def setUp(self):
        (ROOT/'.tmp').mkdir(exist_ok=True)
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'.tmp');self.root=Path(self.tmp.name)
        self.source=self.root/'domain/schema.py';self.source.parent.mkdir()
        self.source.with_name('entities.py').write_bytes((ROOT/'domain/entities.py').read_bytes())
        self.set_frames(sample())
        self.data=EcoDataWorkspace(self.root,DomainProfile(self.root,'project',self.source))
        self.training=EcoTrainingWorkspace(self.root,self.data)
        self.patches=[patch.object(eco_web_app,'selected',return_value=(self.data,self.training))]
        for item in self.patches:item.start()
        self.client=TestClient(eco_web_app.app)
    def tearDown(self):
        for item in self.patches:item.stop()
        self.tmp.cleanup()
    def set_frames(self,frames):
        slots={slot for row in frames for slot in row['slots']}
        lines=['from domain.entities import Category, Frame, '+', '.join('S_'+name for name in sorted(slots))]
        names=[]
        for row in frames:
            name='FRAME_'+row['category'].translate(str.maketrans('ОГУ','OGU'));names.append(name)
            configured=next(frame for frame in CLASS_SCHEMA if frame.category.name==row['category'])
            lines += [f"{name} = Frame(category=Category(name={row['category']!r}, phrases={row['phrases']!r}, description={configured.category.description!r}),",
                      '    slots=['+', '.join('S_'+slot for slot in row['slots'])+'],',
                      f'    slot_rules={configured.slot_rules!r})']
        lines.append('NER_ENTITIES = '+repr(sorted(slots & {'OBJECT_NAME','LOCATION','FEATURE'})))
        lines.append('CLASS_SCHEMA = ['+', '.join(names)+']')
        self.source.write_text('\n'.join(lines),encoding='utf-8')
    def generate(self,frames=None):
        if frames is not None:self.set_frames(frames)
        response=self.client.post('/api/eco/bio',json={})
        self.assertEqual(response.status_code,200,response.text);job_id=response.json()['id']
        deadline=time.monotonic()+45
        while time.monotonic()<deadline:
            response=self.client.get(f'/api/eco/bio/{job_id}');self.assertEqual(response.status_code,200,response.text)
            job=response.json()
            if job['status'] in {'done','error'}:
                self.assertEqual(job['status'],'done',job);return job
            time.sleep(.1)
        self.fail('BIO не завершилось за 45 секунд')
    def test_source_is_schema_without_general_json(self):
        self.assertFalse((self.root/'data/ecoassistant_frames.json').exists())
        data=self.client.get('/api/eco/workspace').json()
        self.assertEqual(data['format'],SCHEMA_FORMAT);self.assertEqual(data['datasets'][0]['records'],1)
        self.assertEqual(self.client.get('/api/eco/datasets/project').json()['frame_data'],sample())
        download=self.client.get('/api/eco/datasets/project/download')
        self.assertEqual(download.content,self.source.read_bytes());self.assertIn('schema.py',download.headers['content-disposition'])
    def test_uploads_and_other_sources_cannot_launch_bio(self):
        response=self.client.post('/api/eco/datasets',json={'name':'frames.json','records':sample()})
        self.assertEqual(response.status_code,410)
        with patch('infrastructure.schema_workspace.Thread') as thread:
            response=self.client.post('/api/eco/bio',json={'dataset_id':'0'*32})
            self.assertEqual(response.status_code,422);thread.assert_not_called()
    def test_bio_preserves_slots_rules_and_exact_source_snapshot(self):
        job=self.generate();self.assertEqual((job['ready_records'],job['needs_review']),(1,0))
        self.assertEqual(job['summary']['source_kind'],'python_schema')
        self.assertEqual(job['preview'][0]['labels'],['O','O','B-OBJECT_NAME','I-OBJECT_NAME','O','B-LOCATION'])
        response=self.client.get(f"/api/eco/bio/{job['id']}/download");self.assertEqual(response.status_code,200)
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            self.assertEqual(archive.read('schema.py'),self.source.read_bytes())
            for name in ['frames.json','dataset_OBJECT_TYPE.json','dataset_MODALITY.json']:self.assertNotIn(name,archive.namelist())
            summary=json.loads(archive.read('manifest.json'));self.assertFalse(summary['training_started']);self.assertFalse(summary['train_test_split'])
    def test_changes_are_read_without_restart_and_old_bio_becomes_stale(self):
        job=self.generate();changed=sample();changed[0]['phrases']=['Где встречается омуль около Ольхона'];self.set_frames(changed)
        self.assertEqual(self.client.get('/api/eco/datasets/project').json()['frame_data'],changed)
        self.assertTrue(self.data.job(job['id'])['stale_source']);self.assertEqual(self.training.catalog(),[])
        second=self.generate();self.assertEqual(second['preview'][0]['text'],changed[0]['phrases'][0]);self.assertFalse(second['stale_source'])
    def test_unknown_entities_stay_in_report_outside_training(self):
        frames=sample();frames[0]['phrases'].append('Где встречается абракадабра')
        job=self.generate(frames);self.assertEqual((job['ready_records'],job['needs_review']),(1,1))
        report=self.client.get(f"/api/eco/bio/{job['id']}/report").json()
        status=report['records'][1]['entity_results']['OBJECT_NAME']
        self.assertEqual(status['status'],'UNKNOWN')
        self.assertFalse(status['included'])
        self.assertIn('no_evidence',status['reasons'])
    def test_all_schema_phrases_create_classifier_and_only_three_ner_sets(self):
        frames=describe_frames(CLASS_SCHEMA)
        expected=sum(len(frame['phrases']) for frame in frames)
        job=self.generate(frames)
        self.assertEqual(job['records'],expected)
        self.assertEqual(job['ready_records']+job['needs_review'],expected)
        catalog=self.training.catalog()
        self.assertEqual({row['task'] for row in catalog},{'OBJECT_NAME','LOCATION','FEATURE'})
        self.assertFalse((self.data.bio_dir/job['id']/'result/dataset_classifier.json').exists())
        location_rows=json.loads(self.data.artifact(job['id'],'dataset_LOCATION.json').read_text(encoding='utf-8'))
        self.assertEqual(next(row['count'] for row in catalog if row['task']=='LOCATION'),len(location_rows))
        location_frames = {frame['category'] for frame in frames if 'LOCATION' in frame['slots']}
        self.assertTrue({row['class'] for row in location_rows} <= location_frames)
        self.assertTrue(all(label in {'O','B-LOCATION','I-LOCATION'} for row in location_rows for label in row['labels']))
    def test_old_runs_preserved_but_not_offered_for_training(self):
        folder=self.data.bio_dir/('a'*32);folder.mkdir(parents=True);source=folder/'job.json'
        source.write_text(json.dumps({'format':'category/phrases/slots-v1','status':'done'}),encoding='utf-8');before=source.read_bytes()
        self.assertEqual(self.data.jobs(),[]);self.assertEqual(self.training.catalog(),[]);self.assertEqual(source.read_bytes(),before)
    def test_previous_annotation_algorithm_is_stale_even_with_same_schema(self):
        job=self.generate()
        path=self.data.bio_dir/job['id']/'job.json'
        metadata=json.loads(path.read_text(encoding='utf-8'))
        metadata['summary'].pop('pipeline_sha256')
        path.write_text(json.dumps(metadata,ensure_ascii=False),encoding='utf-8')
        result=self.data.job(job['id'])
        self.assertTrue(result['stale_pipeline'])
        self.assertFalse(result['stale_source'])
        self.assertFalse(result['stale_dictionary'])
        self.assertEqual(self.training.catalog(),[])
    def test_changed_algorithm_is_excluded_from_training(self):
        job=self.generate()
        with patch('infrastructure.schema_workspace.pipeline_fingerprint',return_value='changed'):
            self.assertTrue(self.data.job(job['id'])['stale_pipeline'])
            self.assertEqual(self.training.catalog(),[])
    def test_invalid_schema_has_clear_error(self):
        self.source.write_text('FRAME_O1 = Frame(',encoding='utf-8');response=self.client.get('/api/eco/workspace')
        self.assertEqual(response.status_code,422);self.assertIn('schema.py',response.json()['detail'])
    def test_ui_shows_schema_instead_of_upload(self):
        html=self.client.get('/').text;self.assertIn('Источник фраз — schema.py',html)
        self.assertNotIn('id="dataset-file"',html);self.assertNotIn('Загрузить свои фреймы',html)
        self.assertIn('id="review-records"',html);self.assertIn('FRAME_O5',self.client.get('/api/eco/example').text)

if __name__=='__main__':unittest.main()
