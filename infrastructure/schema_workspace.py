"""Общая подготовка разметки и обучение по выбранной предметной области."""
from datetime import datetime,timezone
import hashlib,json,os,re,subprocess,sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock,Thread
from types import SimpleNamespace
from uuid import uuid4
from infrastructure.schema_source import SCHEMA_FORMAT, describe_frames, is_extra_model_source, model_source_hash
from infrastructure.domain_profiles import DomainRegistry, PAIR_TRAINING_TASKS, SLOT_RANKING_TASK
from infrastructure.bio_provenance import pipeline_fingerprint,classification_fingerprint,morphology_versions
from infrastructure.gliner_runtime import DATASETS,GLINER_TASKS,preparation_inputs,read_json,runtime
from infrastructure.web_workspace import TrainingWorkspace,log_tail,write_json
from infrastructure.training_inputs import validate_training_rows
from infrastructure.training_device import probe_cuda
from application.additional_examples import EXAMPLE_MODES

CODE_ROOT=Path(__file__).resolve().parents[1]
PREPARATION_KINDS={'ner':'BIO для BERT-NER','classifier':'Разметка BERT-классификатора','cross_encoder':'Пары для Cross-Encoder','gliner':'Разметка GLiNER'}
def now():return datetime.now(timezone.utc).isoformat()
def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class SchemaDataWorkspace:
    def __init__(self,root,profile=None):
        self.root=Path(root).resolve()
        self.profile=profile or DomainRegistry(self.root).get()
        self.bio_dir=self.profile.preparation_dir
        self.lock=RLock();self.running=set()
    @staticmethod
    def valid_id(value):
        if not isinstance(value,str) or not re.fullmatch(r'[0-9a-f]{32}',value):raise ValueError('Некорректный идентификатор запуска')
        return value
    def source(self,dataset_id='project'):
        if dataset_id!='project':raise ValueError('Источник разметки — schema.py выбранной области')
        return self.profile.schema
    def dataset(self,dataset_id='project'):
        source=self.source(dataset_id)
        source_hash=self.profile.source_hash()
        frames,_,settings=self.profile.load()
        if self.profile.source_hash()!=source_hash:
            raise ValueError('Схема изменилась во время чтения. Повторите запрос')
        entities=sorted({s.entity.name for f in frames for s in f.slots})
        return {'id':'project','name':settings['name'],'domain_id':self.profile.id,'project':'schema-assistant','format':SCHEMA_FORMAT,
                'source':source.relative_to(self.root).as_posix(),'builtin':self.profile.id=='project',
                'frames':len(frames),'records':sum(len(f.category.phrases) for f in frames),
                'categories':{f.category.name:len(f.category.phrases) for f in frames},
                'category_descriptions':{f.category.name:f.category.description for f in frames},
                'entities':entities,'ner_entities':settings['ner_entities'],'duplicates':0,'created_at':now(),
                'sha256':source_hash,'frame_data':describe_frames(frames)}
    def datasets(self):return [self.dataset()]
    def artifacts_for(self,job):
        additional = job.get('summary', {}).get('model_source_files', ())
        common={'schema.py','entities.py','manifest.json',
                *(name for name in additional if is_extra_model_source(name))}
        if job.get('examples_mode'):
            common.add('additional_examples_report.json')
        if job.get('kind','ner')=='classifier':return common|{'dataset_classifier.json'}
        if job['kind']=='cross_encoder':return common|{'cross_encoder_dataset.json'}
        if job['kind']=='gliner':return common|{'report.json',*DATASETS}
        return common|{'dataset.json','candidate_dataset.json','annotation_report.json',
                      *{f'dataset_{name}.json' for name in job.get('ner_entities',[])}}
    def preparation_script(self, kind):
        return 'scripts/generate_frame_bio.py' if kind=='ner' else 'scripts/generate_frame_classification.py'
    def preparation_arguments(self, kind):
        return [] if kind=='ner' else ['--kind',kind]
    def fingerprint(self, kind):
        if kind=='gliner':
            return hashlib.sha256((pipeline_fingerprint(CODE_ROOT)+classification_fingerprint(CODE_ROOT)).encode()
                 + (CODE_ROOT/'scripts/generate_gliner_data.py').read_bytes()
                 + (CODE_ROOT/'tools/data_generation/domain/gliner_data.py').read_bytes()).hexdigest()
        return pipeline_fingerprint(CODE_ROOT) if kind=='ner' else classification_fingerprint(CODE_ROOT)
    def tracks_dictionary(self, kind):
        return kind in {'ner','gliner'}

    def gliner_inputs(self):
        return preparation_inputs(self.profile)
    def job(self,job_id):
        with self.lock:return self._job(job_id)
    def _job(self,job_id,*,include_logs=True):
        folder=self.bio_dir/self.valid_id(job_id)
        try:row=read_json(folder/'job.json')
        except FileNotFoundError as exc:raise ValueError('Запуск разметки не найден в выбранной области') from exc
        except (OSError,ValueError):
            return self._damaged_job(job_id, folder, 'Повреждён job.json', include_logs)
        if not isinstance(row,dict):
            return self._damaged_job(job_id, folder, 'Некорректный job.json', include_logs)
        if row.get('domain_id')!=self.profile.id or row.get('format')!=SCHEMA_FORMAT:raise ValueError('Запуск относится к другому источнику')
        if (row.get('id')!=job_id or row.get('status') not in {'queued','running','done','error'}
                or not isinstance(row.get('created_at'),str)):
            return self._damaged_job(job_id, folder, 'Некорректные поля job.json', include_logs, row)
        if row['status'] in {'queued','running'} and job_id not in self.running:row={**row,'status':'error','error':'Сервер был перезапущен. Повторите подготовку'}
        if row['status']=='done':
            kind=row.get('kind','ner')
            summary=row.get('summary')
            legacy=kind!='gliner' and isinstance(summary,dict) and 'pipeline_sha256' not in summary
            try:
                try:
                    manifest = read_json(folder/'result/manifest.json')
                except FileNotFoundError:
                    if not legacy:
                        raise
                    manifest = {}
                if legacy:
                    row.setdefault('counts',{})
                if (kind not in PREPARATION_KINDS or not isinstance(manifest,dict)
                        or not isinstance(summary,dict) or not isinstance(row.get('counts'),dict)
                        or 'source_sha256' not in row
                        or any(name in manifest and name in summary and manifest[name] != summary[name]
                               for name in ('kind', 'input_sha256', 'pipeline_sha256', 'sets'))):
                    raise ValueError('Некорректные метаданные подготовки')
                if kind=='gliner' and not isinstance(row['summary'].get('inputs'),dict):
                    raise ValueError('Отсутствуют исходные отпечатки GLiNER')
            except (OSError,ValueError):
                return self._damaged_job(job_id, folder, 'Повреждён manifest.json подготовки', include_logs, row)
            # Совместимы только точные пары отпечатков до и после обновления
            # подсказки установки spaCy и зависимостей ONNX у GLiNER.
            previous = {
                "24b6e2fa2d49825010abea5fd1d68466c9a25d40e2fdb7cf1a3fe860b82e6d31":
                    "45437998566862ffc1172222b92c5657522c359f9ad63e222e1bf195338f343a",
                "e60b48f7f0b4158c52b60b8821d52a8203f01f132e0fe4beab7c12c3fbd4512b":
                    "7a81d97bd8f8a1e00f41fe943bdae546836ede99832d0579529000627be12565",
            }
            current = self.fingerprint(kind)
            row['stale_pipeline'] = row['summary'].get('pipeline_sha256') not in {current, previous.get(current, current)}
            if row.get('examples_mode'):
                row['stale_pipeline'] |= row['summary'].get('additional_pipeline_sha256') != sha256(
                    CODE_ROOT/'application/additional_examples.py')
            try:
                row['stale_source']=not self.profile.matches_source(row['source_sha256'])
            except (OSError, ValueError, SyntaxError):
                row['stale_source']=True
            row['stale_dictionary']=(self.tracks_dictionary(kind)
                                     and row.get('dictionary_sha256')!=self.profile.dictionary_hash()
                                     and not (row.get('dictionary_sha256') and self.profile.matches_source(
                                         row['source_sha256'],row['dictionary_sha256'])))
            if kind=='gliner':
                try:
                    row['stale_source'] |= row['summary']['inputs'] != {
                        key:sha256(path) for key,path in self.gliner_inputs().items()}
                except (OSError,ValueError):
                    row['stale_source']=True
            elif row.get('examples_mode'):
                try:
                    row['stale_source'] |= row['summary'].get('additional_holdouts') != {
                        key:sha256(path) for key,path in self.gliner_inputs().items()
                        if key.startswith('holdout_')}
                except (OSError,ValueError):
                    row['stale_source']=True
        if include_logs:
            row['logs']=log_tail(folder/'script.log')[-50000:]
        return row

    def _damaged_job(self,job_id,folder,reason,include_logs,row=None):
        row = dict(row or {})
        row.update(id=job_id, domain_id=self.profile.id, format=SCHEMA_FORMAT, status='error', error=reason)
        if not isinstance(row.get('created_at'),str):
            row['created_at'] = datetime.fromtimestamp((folder/'job.json').stat().st_mtime, timezone.utc).isoformat()
        if include_logs:
            row['logs']=log_tail(folder/'script.log')[-50000:]
        return row

    def jobs(self,kind=None):
        with self.lock:return self._jobs(kind)
    def _jobs(self,kind=None):
        rows=[]
        for path in self.bio_dir.glob('*/job.json'):
            try:
                row=self._job(path.parent.name,include_logs=False)
            except (ValueError,FileNotFoundError):
                continue
            if kind is None or row.get('kind','ner')==kind:
                rows.append(row)
        return sorted(rows,key=lambda row:row['created_at'],reverse=True)
    def start_bio(self,dataset_id='project'):return self.start_preparation('ner',dataset_id)
    def start_preparation(self,kind,dataset_id='project',*,gliner_tasks=None,intent_label_mode='name',
                          additional_examples=None,examples_mode=None):
        if kind not in PREPARATION_KINDS:raise ValueError('Неизвестный вид разметки')
        dataset=self.dataset(dataset_id)
        if kind=='ner' and not dataset['ner_entities']:raise ValueError('В схеме не выбраны NER-сущности')
        if additional_examples is not None:
            if kind not in {'classifier','cross_encoder','gliner'} or examples_mode not in EXAMPLE_MODES:
                raise ValueError('Для дополнительных фраз выберите классификационный набор и режим использования')
            additional_examples=[{'text':text,'class':category} for text,category in additional_examples]
            if kind=='gliner' and gliner_tasks is None:
                gliner_tasks=('intents',)
        elif examples_mode is not None:
            raise ValueError('Для режима дополнительных фраз нужен набор примеров')
        if kind=='gliner':
            gliner_tasks=tuple(dict.fromkeys(gliner_tasks if gliner_tasks is not None else ('intents','slots')))
            if not gliner_tasks or set(gliner_tasks)-{'intents','slots'} or intent_label_mode not in {'name','description'}:
                raise ValueError('Выберите задачи GLiNER и режим меток намерений')
            if additional_examples is not None and 'intents' not in gliner_tasks:
                raise ValueError('Дополнительные классификационные примеры требуют подготовки намерений')
        with self.lock:
            if self.running:raise ValueError('Подготовка уже выполняется. Дождитесь завершения')
            job_id=uuid4().hex;folder=self.bio_dir/job_id;folder.mkdir(parents=True)
            row={'id':job_id,'domain_id':self.profile.id,'dataset_id':dataset_id,'name':dataset['name'],
                 'project':'schema-assistant','format':SCHEMA_FORMAT,'kind':kind,'kind_label':PREPARATION_KINDS[kind],
                 'status':'queued','created_at':now(),'records':dataset['records'],'phrases':dataset['records'],'frames':dataset['frames'],
                 'source_sha256':dataset['sha256'],'dictionary_sha256':self.profile.dictionary_hash(),'ner_entities':dataset['ner_entities'],
                 'script':self.preparation_script(kind)}
            if kind=='gliner':
                row.update(script='scripts/generate_gliner_data.py',gliner_tasks=gliner_tasks,
                           intent_label_mode=intent_label_mode,pipeline_sha256=self.fingerprint(kind))
            if additional_examples is not None:
                snapshot=folder/'additional_examples.json'
                write_json(snapshot,additional_examples)
                row.update(examples_mode=examples_mode,additional_examples_sha256=sha256(snapshot))
            write_json(folder/'job.json',row);self.running.add(job_id)
            Thread(target=self._run_preparation,args=(row,self.source(),folder),daemon=True).start()
            return row
    def _run_preparation(self,row,source,folder):
        row={**row,'status':'running'}
        output=folder/'result';kind=row['kind']
        command=[sys.executable,'-B','-u',str(CODE_ROOT/row['script']),'--schema',str(source),'--output',str(output)]
        command+=self.preparation_arguments(kind)
        try:
            with self.lock:write_json(folder/'job.json',row)
            if kind=='gliner':
                self._prepare_gliner(row,source,folder,output)
                return
            holdouts=[]
            if row.get('examples_mode'):
                command.extend(self._additional_arguments(row,folder))
                for name,path in sorted(self.gliner_inputs().items()):
                    if name.startswith('holdout_'):
                        captured=folder/'inputs'/name
                        captured.parent.mkdir(exist_ok=True)
                        captured.write_bytes(path.read_bytes())
                        holdouts.append(captured)
                        command.extend(('--holdout',str(captured)))
            with (folder/'script.log').open('w',encoding='utf-8') as log:
                completed=subprocess.run(command,cwd=self.root,stdout=log,stderr=subprocess.STDOUT,
                    env={**os.environ,'PYTHONUTF8':'1','PYTHONUNBUFFERED':'1'},timeout=300)
            if completed.returncode:raise ValueError('Не удалось подготовить разметку. Подробности — в журнале')
            manifest=json.loads((output/'manifest.json').read_text(encoding='utf-8'))
            if row.get('examples_mode'):
                audit=read_json(output/'additional_examples_report.json')
                self._verify_additional_snapshot(row,folder,audit,holdouts)
                manifest['additional_pipeline_sha256']=sha256(CODE_ROOT/'application/additional_examples.py')
                manifest['additional_holdouts']={path.name:sha256(path) for path in holdouts}
            if (manifest['input_sha256']!=row['source_sha256']
                    or self.profile.source_hash()!=row['source_sha256']
                    or self.profile.dictionary_hash()!=row['dictionary_sha256']):
                raise ValueError('Схема или сущности изменились во время подготовки. Повторите запуск')
            if 'negative_sha256' in manifest and manifest['negative_sha256']!=row['dictionary_sha256']:
                raise ValueError('Отрицательные примеры изменились во время подготовки. Повторите запуск')
            counts={name:len(json.loads((output/name).read_text(encoding='utf-8'))) for name in self.artifacts_for(row)
                    if (name.startswith('dataset') or name=='cross_encoder_dataset.json') and (output/name).is_file()}
            manifest.update(domain_id=self.profile.id,source=source.relative_to(self.root).as_posix())
            write_json(output/'manifest.json',manifest)
            row.update(status='done',summary=manifest,counts=counts,records=manifest.get('records',manifest['phrases']),
                ready_records=manifest['dictionary_checked'],needs_review=manifest['needs_review'],completed_at=now())
            if kind=='ner' and manifest.get('report_version',1)>=2:
                row.update(entity_examples=manifest['entity_examples'],ready_entity_phrases=manifest['ready_entity_phrases'],
                           entity_review_phrases=manifest['entity_review_phrases'])
        except Exception as exc:row.update(status='error',error=str(exc),completed_at=now())
        finally:
            with self.lock:
                try:
                    write_json(folder/'job.json',row)
                finally:
                    self.running.discard(row['id'])

    def _prepare_gliner(self,row,source,folder,output):
        gliner=runtime(self.root)
        snapshot=folder/'source'
        snapshot.mkdir()
        for name,path in self.profile.sources().items():
            (snapshot/name).write_bytes(path.read_bytes())
        auxiliary=folder/'inputs'
        auxiliary.mkdir()
        inputs={}
        for key,path in self.gliner_inputs().items():
            filename=key if key.startswith('holdout_') else key+'.json'
            captured=auxiliary/filename
            captured.write_bytes(path.read_bytes())
            inputs[key]=sha256(captured)
        command=gliner.command('generate_gliner_data.py','--schema',snapshot/'schema.py',
                               '--snapshot',gliner.snapshot,'--output',output,'--strict-nlp',
                               '--intent-label-mode',row['intent_label_mode'])
        for task in row['gliner_tasks']:
            command.extend(('--task',task))
        command.extend(self._additional_arguments(row,folder))
        holdouts=sorted(auxiliary.glob('holdout_*'))
        for path in holdouts:
            command.extend(('--holdout',str(path)))
        if (auxiliary/'reviewed.json').is_file():
            command.extend(('--reviewed',str(auxiliary/'reviewed.json')))
        with (folder/'script.log').open('w',encoding='utf-8') as log:
            completed=subprocess.run(command,cwd=self.root,stdout=log,stderr=subprocess.STDOUT,
                                     env=gliner.env(),timeout=300)
        if completed.returncode:
            raise ValueError('Не удалось подготовить GLiNER. Подробности в журнале.')
        report=read_json(output/'report.json')
        if row.get('examples_mode') and report.get('additional_examples'):
            self._verify_additional_snapshot(row,folder,read_json(output/'additional_examples_report.json'),holdouts)
        if report['schema_sha256']!=row['source_sha256'] or self.profile.source_hash()!=row['source_sha256']:
            raise ValueError('Схема изменилась во время подготовки')
        dictionary=snapshot/'entities.py'
        if ((sha256(dictionary) if dictionary.is_file() else None)!=row['dictionary_sha256']
                or self.profile.dictionary_hash()!=row['dictionary_sha256']
                or inputs!={key:sha256(path) for key,path in self.gliner_inputs().items()}):
            raise ValueError('Словари или дополнительные входные данные изменились во время подготовки')
        if report['spans'] and (report.get('morphology')!=morphology_versions()
                                or report['nlp'].get('fallback_reason')):
            # Keep a successful intents result even if the Span backend differs.
            report['errors']['slots']='NLP-бэкенд Span-разметки не совпадает с основным окружением BIO'
            for name in ('span_automatic.json','span_reviewed.json'):
                (output/name).unlink(missing_ok=True)
            report['spans']={}
            write_json(output/'report.json',report)
        sources={path.name:path.read_bytes() for path in snapshot.iterdir()}
        for name,content in sources.items():
            (output/name).write_bytes(content)
        entries={}
        for name,summary in [('intents.json',report['intents']),
                             *((f'span_{key}.json',value) for key,value in report['spans'].items())]:
            if summary is not None:
                entries[name]={key:value for key,value in summary.items() if key!='records'}
                entries[name]['source_rows']=len(summary['records'])
        manifest={'domain_id':self.profile.id,'kind':'gliner','input_sha256':row['source_sha256'],
                  'dictionary_sha256':row['dictionary_sha256'],'pipeline_sha256':row['pipeline_sha256'],
                  'source':source.relative_to(self.root).as_posix(),'model_source_files':sorted(sources),
                  'inputs':inputs,'artifacts':{name:sha256(output/name) for name in [*entries,'report.json']},
                  'sets':entries,'errors':report['errors'],'nlp':report['nlp']}
        if report.get('additional_examples'):
            manifest['additional_examples']=report['additional_examples']
            manifest['additional_pipeline_sha256']=sha256(CODE_ROOT/'application/additional_examples.py')
            manifest['artifacts']['additional_examples_report.json']=sha256(output/'additional_examples_report.json')
        write_json(output/'manifest.json',manifest)
        row.update(status='done' if entries else 'error',summary=manifest,
                   counts={name:summary['rows'] for name,summary in entries.items()},
                   ready_records=sum(summary['rows'] for summary in entries.values()),completed_at=now())
        if not entries:
            row['error']='; '.join(manifest['errors'].values()) or 'Наборы GLiNER не сформированы'

    @staticmethod
    def _additional_arguments(row,folder):
        if not row.get('examples_mode'):
            return []
        return ['--additional-examples',str(folder/'additional_examples.json'),'--examples-mode',row['examples_mode']]

    @staticmethod
    def _verify_additional_snapshot(row,folder,audit,holdouts):
        if (audit['input_sha256']!=row['additional_examples_sha256']
                or sha256(folder/'additional_examples.json')!=row['additional_examples_sha256']
                or [item['sha256'] for item in audit['holdouts']]!=[sha256(path) for path in holdouts]):
            raise ValueError('Дополнительные примеры или независимые выборки изменились во время подготовки')
    def available_artifacts(self,job_id):
        with self.lock:
            job=self._job(job_id,include_logs=False)
        if job['status']!='done':raise ValueError('Разметка ещё не готова')
        return sorted(name for name in self.artifacts_for(job) if (self.bio_dir/job_id/'result'/name).is_file())
    def artifact(self,job_id,filename):
        with self.lock:
            job=self._job(job_id,include_logs=False)
        if job['status']!='done' or filename not in self.artifacts_for(job):raise ValueError('Файл недоступен для этого запуска')
        path=self.bio_dir/job_id/'result'/filename
        if not path.is_file():raise ValueError('Файл не найден')
        return path

class TrainingCoordinator:
    def __init__(self):self.lock=RLock();self.jobs={};self.processes={}

class SchemaTrainingWorkspace(TrainingWorkspace):
    def __init__(self,root,data_workspace,coordinator=None):
        super().__init__(root,SimpleNamespace(entities=[]));self.data_workspace=data_workspace;self.profile=data_workspace.profile
        coordinator=coordinator or TrainingCoordinator()
        self.lock=coordinator.lock;self.jobs=coordinator.jobs;self.processes=coordinator.processes
    def missing_dependencies(self,task=None):return super().missing_dependencies('classifier' if task in PAIR_TRAINING_TASKS else task)
    def catalog(self,jobs=None):
        items=[]
        for job in self.data_workspace.jobs() if jobs is None else jobs:
            if job['status']!='done' or any(job.get(key) for key in ['stale_dictionary','stale_source','stale_pipeline']):continue
            if job['kind']=='gliner':
                for name,part in job['summary']['sets'].items():
                    if not part['rows']:
                        continue
                    task=DATASETS[name]
                    title={'intents.json':'Намерения GLiNER', 'span_automatic.json':'Span · автоматически',
                           'span_reviewed.json':'Span · проверенные слои'}[name]
                    if part.get('label_mode'):
                        title+=f" · Category.{part['label_mode']}"
                    try:
                        path=self.data_workspace.artifact(job['id'],name)
                    except ValueError:
                        continue
                    items.append({'id':f"{job['id']}:{name}",'task':task,'kind':'gliner','domain_id':self.profile.id,
                                  'label':path.relative_to(self.root).as_posix(),
                                  'filename':name,'bio_id':job['id'],'preparation_id':job['id'],'name':title,
                                  'count':part['rows'],'source_records':part['source_rows'],
                                  'needs_review':sum(part['excluded_rows'].values()),
                                  'negative_examples':part.get('negative_labels')})
                continue
            tasks=job['ner_entities'] if job['kind']=='ner' else [job['kind']]
            for task in tasks:
                filename='dataset_classifier.json' if task=='classifier' else 'cross_encoder_dataset.json' if task=='cross_encoder' else f'dataset_{task}.json'
                count=job['counts'].get(filename,0)
                if count:
                    try:
                        path=self.data_workspace.artifact(job['id'],filename)
                    except ValueError:
                        continue
                    stats=job['summary'].get('per_entity',{}).get(task,{})
                    items.append({'id':f"{job['id']}:{task}",'task':task,'kind':job['kind'],'domain_id':self.profile.id,
                        'label':path.relative_to(self.root).as_posix(),'bio_id':job['id'],'preparation_id':job['id'],
                        'name':PREPARATION_KINDS[job['kind']],'count':count,
                        'needs_review':stats['ambiguous']+stats['unknown'] if stats else job['needs_review'],
                        'source_records':stats['processed'] if stats else job['phrases'],
                        **({'positive_examples':stats['positive'],'negative_examples':stats['negative']} if stats else {})})
        ranking = self._ranking_catalog_item()
        if ranking is not None:
            items.append(ranking)
        return items

    def _ranking_catalog_item(self):
        try:
            source = self.profile.slot_ranking_sources().get("cross_encoder_dataset.json")
            if source is None:
                return None
            rows = json.loads(source.read_text(encoding="utf-8-sig"))
            if not isinstance(rows, list) or not rows or any(
                not isinstance(row, dict) or row.get("candidate_type") != "slot" for row in rows
            ):
                return None
        except (OSError, ValueError):
            return None
        return {"id": f"{self.profile.id}:provided:{SLOT_RANKING_TASK}",
                "task": SLOT_RANKING_TASK, "kind": SLOT_RANKING_TASK, "domain_id": self.profile.id,
                "label": source.relative_to(self.root).as_posix(),
                "name": "Пары запроса и значения слота", "count": len(rows), "needs_review": 0}

    def _snapshot_ranking(self, output, selected):
        from infrastructure.ml.cross_encoder_trainer import split_pairs

        try:
            inputs = {name: path.read_bytes() for name, path in self.profile.slot_ranking_sources().items()}
            data = inputs["cross_encoder_dataset.json"]
            rows = json.loads(data.decode("utf-8-sig"))
            split = inputs.get("validation_split.json")
            groups = json.loads(split.decode("utf-8-sig"))["validation_queries"] if split is not None else None
            known = {phrase: (frame["category"], set(frame["slots"]))
                     for frame in selected["frame_data"] for phrase in frame["phrases"]}
            for row in rows:
                category, slots = known.get(row["query"], (None, ()))
                if (row.get("candidate_type") != "slot" or category != row.get("category")
                        or row.get("entity_name") not in slots):
                    raise ValueError("Пары ранжирования должны соответствовать слотам и обучающим фразам этой области")
            split_pairs(rows, groups, categories=selected["category_descriptions"])
            sources = {name: path.read_bytes() for name, path in self.profile.sources().items()}
        except (OSError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"Не удалось прочитать подготовленные пары ранжирования: {exc}") from exc
        source_hash = model_source_hash(sources)
        if source_hash != selected["sha256"]:
            raise ValueError("Схема изменилась во время подготовки. Повторите запуск")
        folder = output / "source"
        folder.mkdir(parents=True, exist_ok=False)
        for name, content in sources.items():
            (folder / name).write_bytes(content)
        dataset = output / "dataset.json"
        dataset.write_bytes(data)
        validation_split = folder / "validation_split.json" if split is not None else None
        if validation_split is not None:
            validation_split.write_bytes(split)
        write_json(folder / "manifest.json", {
            "domain_id": self.profile.id, "kind": SLOT_RANKING_TASK, "records": len(rows),
            "schema_sha256": source_hash, "dataset_sha256": sha256(dataset),
            "source": selected["source"], "fixed_validation_groups": split is not None,
        })
        return dataset, validation_split, source_hash
    def current_models(self):
        with self.lock:return self._current_models()
    def _current_models(self):
        return self.profile.current_models()
    def start(self,task,dataset_id,epochs,source,*,gliner_options=None,device=None):
        if device not in (None,'cuda','cpu'):
            raise ValueError('Выберите GPU (CUDA) или CPU')
        if task in GLINER_TASKS:
            return self._start_gliner(task,dataset_id,epochs,source,gliner_options or {},device or 'cuda')
        device=device or 'cpu'
        selected=self.data_workspace.dataset()
        if task not in {'classifier',*PAIR_TRAINING_TASKS,*selected['ner_entities']}:raise ValueError('Выберите модель или NER-сущность выбранной схемы')
        if source not in {'current','base'} or not 1<=epochs<=30:raise ValueError('Выберите исходные веса и число эпох от 1 до 30')
        if device=='cpu':
            missing=self.missing_dependencies(task)
            if missing:raise ValueError('Не установлены зависимости обучения: '+', '.join(missing))
        with self.lock:
            if any(job['status'] in {'queued','running'} for job in self.jobs.values()):raise ValueError('Обучение уже выполняется. Дождитесь завершения')
            # Проверка области и типа набора до создания папки результата.
            item=next((row for row in self.catalog() if row['id']==dataset_id and row['task']==task),None)
            if item is None:raise ValueError('Выберите датасет, подходящий для этой модели и предметной области')
            base='cointegrated/rubert-tiny2' if task=='classifier' else 'DeepPavlov/rubert-base-cased'
            if source=='current':
                current=self.current_models().get(task)
                if current is None:raise ValueError('Для этой области ещё нет обученной модели. Выберите базовую модель')
                base=str(current)
            gliner=runtime(self.root) if device=='cuda' else None
            python=gliner.python if gliner else sys.executable
            device_name='CPU'
            if gliner:
                health=probe_cuda(python,refresh=True)
                if not health['ready']:
                    raise ValueError(health['error'])
                device_name=health['device_name']
            job_id=datetime.now().strftime('%Y%m%d-%H%M%S-')+uuid4().hex[:6]
            output=self.profile.training_dir_for(task)/job_id
            if task == SLOT_RANKING_TASK:
                dataset, validation_split, source_hash = self._snapshot_ranking(output, selected)
            else:
                preparation=self.data_workspace.job(item['preparation_id'])
                source_hash=preparation['source_sha256']
                snapshots = {
                    filename: self.data_workspace.artifact(preparation['id'], filename).read_bytes()
                    for filename in self.data_workspace.available_artifacts(preparation['id'])
                    if filename in {'schema.py','entities.py','manifest.json','negatives.py',
                                    'validation_split.json','additional_examples_report.json'}
                    or is_extra_model_source(filename)
                }
                groups = None
                if 'validation_split.json' in snapshots:
                    split = json.loads(snapshots['validation_split.json'].decode('utf-8-sig'))
                    if not isinstance(split, dict) or not isinstance(split.get('validation_queries'), list):
                        raise ValueError('Некорректный validation_split.json: нужны проверочные группы')
                    groups = split['validation_queries']
                rows = self._dataset_rows(dataset_id, task, item)
                validate_training_rows(rows, task, base, categories=selected['category_descriptions'],
                                       validation_groups=groups,
                                       negative_category='DOMAIN' if selected.get('scope')=='small_talk' else None)
                if task not in PAIR_TRAINING_TASKS and 'schema.py' not in snapshots:
                    raise ValueError('В подготовке отсутствует снимок schema.py')
                dataset = output/'dataset.json'
                write_json(dataset, rows)
                source_dir = output/'source'
                source_dir.mkdir()
                for filename, content in snapshots.items():
                    (source_dir/filename).write_bytes(content)
                validation_split = source_dir/'validation_split.json' if groups is not None else None
            command=[str(python),'-u',str(CODE_ROOT/'scripts'/('train_cross_encoder.py' if task in PAIR_TRAINING_TASKS else 'train_from_web.py'))]
            if task not in PAIR_TRAINING_TASKS:
                command+=['--task',task,'--schema',str(output/'source/schema.py')]
            command+=['--base-model',base,'--dataset',str(dataset),'--output',str(output/'model'),'--epochs',str(epochs),'--device',device]
            if task in PAIR_TRAINING_TASKS and validation_split is not None:
                command+=['--validation-split',str(validation_split)]
            job={'id':job_id,'project':'schema-assistant','domain_id':self.profile.id,'domain_name':selected['name'],
                 'status':'queued','task':task,'epochs':epochs,'source':source,'base_model':base,'dataset_id':dataset_id,
                 'device':device,'device_name':device_name,'python':str(python),
                 'dataset_sha256':sha256(dataset),'source_sha256':source_hash,
                 'output':str((output/'model').relative_to(self.root)),'logs':['Подготовлен снимок данных выбранной области. Запускаю обучение…'],'returncode':None}
            if gliner:
                gliner.reserve_gpu()
            try:
                return self._queue_training(job,command,output)
            except Exception:
                if gliner:
                    gliner.finish_training()
                raise

    def _queue_training(self,job,command,output):
        job_id=job['id']
        job['logs'].insert(0,f"Выбранное устройство: {job['device_name']}. Python: {job['python']}")
        write_json(output/'run.json',{key:value for key,value in job.items() if key!='logs'})
        self.jobs[job_id]=job
        try:
            Thread(target=self._run,args=(job_id,command,output),daemon=True).start()
        except RuntimeError as exc:
            job.update(status='error',error=str(exc),completed_at=now())
            write_json(output/'run.json',{key:value for key,value in job.items() if key!='logs'})
            raise ValueError(f'Не удалось запустить рабочий процесс обучения: {exc}') from exc
        return self._snapshot(job)

    def _start_gliner(self,task,dataset_id,epochs,source,options,device):
        if source!='base':
            raise ValueError('Обе задачи GLiNER начинаются с исходного чекпойнта')
        with self.lock:
            if any(job['status'] in {'queued','running'} for job in self.jobs.values()):
                raise ValueError('Обучение уже выполняется. Дождитесь завершения')
            item=next((row for row in self.catalog() if row['id']==dataset_id and row['task']==task),None)
            if item is None:
                raise ValueError('Выберите актуальный набор GLiNER для задачи и выбранной области')
            gliner=runtime(self.root)
            try:
                return self._launch_gliner(gliner,item,epochs,options,device=device)
            except Exception:
                gliner.finish_training()
                raise

    def _launch_gliner(self,gliner,item,epochs,options,*,device='cuda'):
        if device=='cpu':
            options={'precision':'fp32',**options}
            if options['precision']!='fp32':
                raise ValueError('Для обучения GLiNER на CPU выберите FP32')
        preparation=self.data_workspace.job(item['preparation_id'])
        from infrastructure.gliner_runtime import MODEL_ID,MODEL_REVISION
        job_id=datetime.now().strftime('%Y%m%d-%H%M%S-')+uuid4().hex[:6]
        output=self.profile.training_dir/job_id
        source=output/'source'
        name,task=item['filename'],item['task']
        artifacts = {
            filename: self.data_workspace.artifact(preparation['id'], filename)
            for filename in self.data_workspace.available_artifacts(preparation['id'])
            if filename in {name,'report.json','schema.py','entities.py','manifest.json',
                            'additional_examples_report.json'} or is_extra_model_source(filename)
        }
        files = {filename: path.read_bytes() for filename, path in artifacts.items()}
        if not {name, 'report.json', 'manifest.json', 'schema.py'} <= files.keys():
            raise ValueError('В подготовке GLiNER отсутствует датасет, отчёт или снимок схемы')
        manifest = json.loads(files['manifest.json'].decode('utf-8-sig'))
        for filename in (name,'report.json','additional_examples_report.json'):
            if filename in {name, 'report.json'} or filename in manifest['artifacts']:
                digest = hashlib.sha256(files.get(filename, b'')).hexdigest()
                if digest == manifest['artifacts'].get(filename):
                    continue
                raise ValueError(f'Артефакт {filename} изменился после подготовки')
        input_files={}
        for key,digest in manifest['inputs'].items():
            filename=key if key.startswith('holdout_') else key+'.json'
            original=self.data_workspace.bio_dir/preparation['id']/'inputs'/filename
            content = original.read_bytes()
            if hashlib.sha256(content).hexdigest()!=digest:
                raise ValueError(f'Вход {filename} изменился после подготовки')
            if key!='reviewed':
                input_files[filename] = content
        staged=output/'trainer'
        options_args=['--mode',GLINER_TASKS[task],'--snapshot',gliner.snapshot,'--epochs',epochs,
                      '--device',device,'--web-progress']
        if task=='gliner-slots':
            options_args.extend(('--span-source',Path(name).stem.removeprefix('span_')))
        for key,value in options.items():
            if key!='smoke':
                options_args.extend(('--'+key.replace('_','-'),str(value)))
        if options.get('smoke'):
            options_args.append('--smoke')

        def trainer_command(folder, inputs):
            command = gliner.command('train_gliner.py', *options_args, '--schema', folder/'schema.py',
                                     '--data-dir', folder, '--output', staged)
            for file in inputs:
                command.extend(('--validation-split' if file.name=='validation_split.json' else '--holdout', str(file)))
            return command

        with TemporaryDirectory(prefix='gliner-validation-') as temporary:
            validation = Path(temporary)
            for filename, content in (files | input_files).items():
                (validation/filename).write_bytes(content)
            try:
                result = subprocess.run(
                    trainer_command(validation, [validation/file for file in input_files]) + ['--validate-only'],
                    cwd=self.root, env=gliner.env(), capture_output=True,
                    text=True, encoding='utf-8', timeout=120,
                )
            except subprocess.TimeoutExpired as exc:
                raise ValueError('Истекло время проверки набора GLiNER до обучения') from exc
            if result.returncode:
                details = (result.stderr or result.stdout).strip().splitlines()
                raise ValueError('Набор GLiNER не прошёл проверку: ' + (details[-1] if details else 'неизвестная ошибка'))
        if device=='cuda':
            health=gliner.start_training(options.get('precision','bf16'))
            device_name=health['gpu']
        else:
            gliner.require()
            device_name='CPU'
        source.mkdir(parents=True,exist_ok=False)
        for filename, content in (files | input_files).items():
            (source/filename).write_bytes(content)
        command = trainer_command(source, [source/file for file in input_files])
        job={'id':job_id,'project':'schema-assistant','domain_id':self.profile.id,'status':'queued','task':task,
             'epochs':epochs,'source':'base','base_model':MODEL_ID,'base_revision':MODEL_REVISION,
             'device':device,'device_name':device_name,'python':str(gliner.python),
             'dataset_id':item['id'],'dataset_file':name,'dataset_sha256':manifest['artifacts'][name],
             'source_sha256':manifest['input_sha256'],'dictionary_sha256':manifest['dictionary_sha256'],
             'output':str((output/'model').relative_to(self.root)),'progress':{},'history':[],
             'smoke':bool(options.get('smoke')),
             'logs':['Подготовлен снимок данных выбранной области.'],'returncode':None}
        return self._queue_training(job,command,output)

    def _training_line(self,job,line):
        if job['task'] in GLINER_TASKS and line.startswith('GLINER_PROGRESS '):
            try:
                event=json.loads(line.removeprefix('GLINER_PROGRESS '))
            except json.JSONDecodeError:
                return
            with self.lock:
                job['progress']={**job['progress'],**event}
                if 'epoch' in event:
                    job['history']=[*job['history'],event]

    def _publish_training(self,job,output):
        if job['task'] not in GLINER_TASKS:
            return
        from infrastructure.model_metadata import gliner_checkpoint
        staged=output/'trainer'
        report=read_json(staged/'run.json')
        split=read_json(staged/'split.json')
        if (report['dataset_sha256']!=job['dataset_sha256'] or not report['history']
                or report['best_epoch'] not in {epoch['epoch'] for epoch in report['history']}
                or not split['train_rows'] or not split['validation_rows']
                or set(split['train_queries'])&set(split['validation_queries'])):
            raise ValueError('Отчёт тренера не соответствует заданию GLiNER')
        _,digest=gliner_checkpoint(job['task'],staged/'model',report)
        (staged/'run.json').replace(output/'trainer_report.json')
        (staged/'split.json').replace(output/'split.json')
        (staged/'model').replace(output/'model')
        staged.rmdir()
        with self.lock:
            job.update({key:value for key,value in report.items()
                        if key in {'mode','smoke','model_id','revision','gliner','base_weights_sha256','parameters',
                                   'criterion','best_epoch','history','intent_label_mode','intent_labels',
                                   'slot_label_mode','entity_labels'}})
            job.update(weights_sha256=digest,validation_split='split.json',
                       config_sha256=sha256(output/'model/gliner_config.json'),
                       split={key:split[key] for key in ('train_rows','validation_rows','fixed','seed')})

    def _run(self,job_id,command,output):
        try:
            super()._run(job_id,command,output)
        finally:
            with self.lock:
                replacement = any(key!=job_id and job.get('device')=='cuda'
                                  and job['status'] in {'queued','running'} for key,job in self.jobs.items())
                if self.jobs[job_id].get('device')=='cuda' and not replacement:
                    runtime(self.root).finish_training()

    def status(self,job_id):
        try:
            row=super().status(job_id)
        except KeyError:
            if not re.fullmatch(r'\d{8}-\d{6}-[0-9a-f]{6}',job_id):
                raise
            for directory in (self.profile.training_dir, self.profile.training_dir_for(SLOT_RANKING_TASK)):
                folder = directory / job_id
                if not (folder/'run.json').is_file():
                    continue
                try:
                    saved=read_json(folder/'run.json')
                except (OSError,ValueError):
                    saved=None
                if not isinstance(saved,dict):
                    row={'id':job_id,'domain_id':self.profile.id,'status':'error',
                         'error':'Повреждён run.json обучения'}
                elif saved.get('domain_id')!=self.profile.id:
                    continue
                elif saved.get('id')!=job_id or saved.get('status') not in {'queued','running','done','error'}:
                    row={'id':job_id,'domain_id':self.profile.id,'status':'error',
                         'error':'Некорректные поля run.json обучения'}
                else:
                    row=dict(saved)
                row['logs']=log_tail(folder/'training.log').splitlines()[-2000:]
                if row.get('error'):
                    row['logs'].append(row['error'])
                break
            else:
                raise
            if row['status'] in {'queued','running'}:
                row.update(status='error',logs=[*row['logs'],'Сервер перезапущен во время обучения.'])
        if row.get('domain_id')!=self.profile.id:raise KeyError(job_id)
        return row

    def log_path(self,job_id):
        row=self.status(job_id)
        if not re.fullmatch(r'\d{8}-\d{6}-[0-9a-f]{6}',job_id):
            raise KeyError(job_id)
        task=row.get('task')
        directories=(self.profile.training_dir_for(task),) if task else (
            self.profile.training_dir,self.profile.training_dir_for(SLOT_RANKING_TASK))
        for directory in directories:
            path=directory/job_id/'training.log'
            if path.is_file() and path.resolve().is_relative_to(directory.resolve()):
                return path
        raise KeyError(job_id)
