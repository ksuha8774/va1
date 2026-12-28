"""Общая панель подготовки, обучения и проверки моделей."""
import io,json,os,zipfile
from contextlib import asynccontextmanager
from functools import lru_cache
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from threading import RLock
from typing import Literal
from fastapi import FastAPI,HTTPException,Request
from fastapi.responses import FileResponse,Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
from infrastructure.active_domain import active_profile
from infrastructure.schema_source import SCHEMA_FORMAT
from infrastructure.schema_workspace import SchemaDataWorkspace,SchemaTrainingWorkspace,TrainingCoordinator
from infrastructure.schema_analysis import SchemaAnalysis
from infrastructure.gliner_runtime import GLINER_TASKS,runtime
from infrastructure.training_device import probe_cuda
from small_talk.handler import SharedSmallTalkModel,SmallTalkHandler,assistant_profile,thresholds
from small_talk.workspace import SmallTalkDataWorkspace,SmallTalkTrainingWorkspace

ROOT=Path(__file__).resolve().parent
coordinator=TrainingCoordinator()
workspaces={};adapters={};workspace_lock=RLock()
adapter_settings={}
@asynccontextmanager
async def lifespan(app):
    try:
        yield
    finally:
        runtime(ROOT).close()

app=FastAPI(title='Помощник фреймворка — разметка и обучение',version='6.0.0',lifespan=lifespan)
app.mount('/static',StaticFiles(directory=ROOT/'static'),name='static')

def selected(domain_id=None):
    with workspace_lock:
        profile=active_profile(ROOT,domain_id)
        if profile.id not in workspaces:
            data=SchemaDataWorkspace(ROOT,profile)
            workspaces[profile.id]=(data,SchemaTrainingWorkspace(ROOT,data,coordinator))
        return workspaces[profile.id]

def adapter(domain_id=None):
    profile=active_profile(ROOT,domain_id)
    revision=profile.source_hash(),profile.dictionary_hash()
    with workspace_lock:
        settings_key=(profile.schema,revision)
        cached=adapter_settings.get(profile.id)
        if cached is None or cached[0]!=settings_key:
            settings=profile.load()[2]
            if (profile.source_hash(),profile.dictionary_hash())!=revision:
                raise ValueError('Информационная модель меняется. Повторите запрос.')
            adapter_settings.clear()
            adapter_settings[profile.id]=(settings_key,settings)
        else:
            settings=cached[1]
        name=settings['analysis_adapter']
        key=(profile.schema,name)
        if name:
            key += (revision,tuple(sha256(path.read_bytes()).digest() for path in profile.analysis_files(settings)))
        if profile.id not in adapters or adapters[profile.id][0]!=key:
            if name:
                module,attribute=name.split(':')
                engine=getattr(import_module(module),attribute)()
            else:
                engine=SchemaAnalysis(profile)
            # Необязательный общий протокол: адаптер может получать актуальные
            # веса своей области при каждом запросе, без привязки к её имени.
            if callable(getattr(engine,'set_model_provider',None)):
                engine.set_model_provider(lambda: selected(domain_id)[1].current_models())
            adapters[profile.id]=(key,engine)
        return adapters[profile.id][1]

@lru_cache(maxsize=4)
def small_talk_services(root,training_coordinator):
    data=SmallTalkDataWorkspace(root)
    return data,SmallTalkTrainingWorkspace(root,data,training_coordinator),SharedSmallTalkModel(data.profile)

class PreparationRequest(BaseModel):
    domain_id:str|None=None
    kind:Literal['ner','classifier','cross_encoder','gliner']
    dataset_id:str='project'
    gliner_tasks:list[Literal['intents','slots']]|None=Field(default=None,max_length=2)
    intent_label_mode:Literal['description','name']='name'
class BioRequest(BaseModel):
    domain_id:str|None=None
    dataset_id:str='project'
class GLiNERTrainingOptions(BaseModel):
    encoder_lr:float=Field(default=5e-6,gt=0,allow_inf_nan=False)
    head_lr:float=Field(default=7e-6,gt=0,allow_inf_nan=False)
    micro_batch:int=Field(default=1,ge=1)
    accumulation:int=Field(default=8,ge=1)
    encoder_layers:int=Field(default=4,ge=0)
    weight_decay:float=Field(default=0.01,ge=0,allow_inf_nan=False)
    warmup:float=Field(default=0.1,ge=0,lt=1)
    patience:int=Field(default=2,ge=1)
    precision:Literal['bf16','fp32']='bf16'
    seed:int=Field(default=42,ge=0,le=4294967295)
    smoke:bool=False

class TrainingRequest(BaseModel):
    domain_id:str|None=None
    task:str
    dataset_id:str
    epochs:int=Field(default=3,ge=1,le=30)
    source:str='base'
    device:Literal['cuda','cpu']='cuda'
    gliner_options:GLiNERTrainingOptions|None=None
class AnalyzeRequest(BaseModel):
    domain_id:str|None=None
    text:str=Field(min_length=1,max_length=6000)
    mode:str='2'
    routing:Literal['domain','small_talk','combined']='domain'
    dialog_active:bool=False
    expected_reply:str|None=Field(default=None,max_length=100)
    classifier:str|None=Field(default=None,max_length=100)
    extractor:str|None=Field(default=None,max_length=100)
    slot_strategy:Literal['pipeline','gliner-only']='pipeline'

@app.get('/',include_in_schema=False)
def index():return FileResponse(ROOT/'static/eco_workspace.html',media_type='text/html')

@app.get('/api/domains')
def domains():
    # Compatibility for clients that read the catalog. Only the active model is exposed.
    try:
        dataset=selected()[0].dataset()
        row={'id':dataset['domain_id'],'error':None,**{name:dataset[name] for name in
             ('name','source','frames','records','ner_entities')}}
        return {'domains':[row]}
    except (ValueError,OSError) as exc:raise HTTPException(422,str(exc)) from exc

@app.get('/api/status')
def status(domain_id:str|None=None,include_gliner:bool=False):
    try:
        profile=active_profile(ROOT,domain_id)
        engine=adapter(domain_id)
        extra=engine.status()
        if include_gliner and callable(getattr(engine,'gliner_status',None)):
            try:extra['gliner']=engine.gliner_status()
            except (ValueError,OSError) as exc:extra['gliner']={'errors':{'runtime':str(exc)}}
        domain_name=extra.get('domain_name') or profile.load()[2]['name']
        return {**extra,'project':'schema-assistant','domain_id':profile.id,'domain_name':domain_name,'ready':True,'version':'6.0.0','format':SCHEMA_FORMAT,
                'analysis_available':bool(extra.get('modes') or extra.get('gliner',{}).get('classifiers')),
                'training_device_selection':True}
    except (ValueError,OSError) as exc:raise HTTPException(422,str(exc)) from exc

def workspace_payload(data,training):
    dataset=data.dataset()
    jobs=data.jobs()
    return {'project':'schema-assistant','domain_id':data.profile.id,'domain_name':dataset['name'],'format':SCHEMA_FORMAT,
                'categories':dataset['category_descriptions'],'entities':dataset['entities'],'ner_entities':dataset['ner_entities'],
                'frame_slots':{f['category']:f['slots'] for f in dataset['frame_data']},'datasets':[dataset],
                'bio_jobs':[job for job in jobs if job.get('kind')=='ner'],
                'preparation_jobs':jobs,
                'training_datasets':training.catalog(jobs),'training_missing':training.missing_dependencies(),
                'cuda_training':probe_cuda(runtime(ROOT).python),
                'current_models':{task:str(path.relative_to(ROOT)) for task,path in training.current_models().items()}}

@app.get('/api/workspace')
@app.get('/api/eco/workspace',include_in_schema=False)
def workspace(domain_id:str|None=None):
    try:return workspace_payload(*selected(domain_id))
    except (ValueError,OSError) as exc:raise HTTPException(422,str(exc)) from exc

@app.get('/api/small-talk/workspace')
def small_talk_workspace():
    try:
        data,training,_=small_talk_services(ROOT,coordinator)
        return workspace_payload(data,training)
    except (ValueError,OSError,KeyError,SyntaxError) as exc:raise HTTPException(422,str(exc)) from exc

@app.get('/api/small-talk/status')
def small_talk_status():
    try:
        _,_,model=small_talk_services(ROOT,coordinator)
        path,state=model.status()
        return {'model_available':path is not None,'model_ready':state=='ready','model_state':state,
                'model_path':path.relative_to(ROOT).as_posix() if path else None}
    except (ValueError,OSError,KeyError,SyntaxError) as exc:raise HTTPException(422,str(exc)) from exc

@app.get('/api/datasets/{dataset_id}')
@app.get('/api/eco/datasets/{dataset_id}',include_in_schema=False)
def dataset_details(dataset_id:str,domain_id:str|None=None):
    try:return selected(domain_id)[0].dataset(dataset_id)
    except (ValueError,OSError) as exc:raise HTTPException(404,str(exc)) from exc

@app.get('/api/datasets/{dataset_id}/download')
@app.get('/api/eco/datasets/{dataset_id}/download',include_in_schema=False)
def download_schema(dataset_id:str,domain_id:str|None=None):
    try:return FileResponse(selected(domain_id)[0].source(dataset_id),filename='schema.py',media_type='text/x-python')
    except ValueError as exc:raise HTTPException(404,str(exc)) from exc

@app.get('/api/small-talk/datasets/{dataset_id}/download')
def download_small_talk_schema(dataset_id:str):
    try:
        data,_,_=small_talk_services(ROOT,coordinator)
        return FileResponse(data.source(dataset_id),filename='schema.py',media_type='text/x-python')
    except ValueError as exc:raise HTTPException(404,str(exc)) from exc

@app.get('/api/eco/example',include_in_schema=False)
def old_example():return download_schema('project')

@app.post('/api/eco/datasets',include_in_schema=False)
def old_upload():raise HTTPException(410,'Источник — schema.py выбранной области, общий JSON не используется')

@app.post('/api/preparations')
@app.post('/api/eco/preparations',include_in_schema=False)
def start_preparation(body:PreparationRequest):
    try:
        data=selected(body.domain_id)[0]
        if body.kind=='gliner':
            return data.start_preparation(body.kind,body.dataset_id,gliner_tasks=body.gliner_tasks,
                                          intent_label_mode=body.intent_label_mode)
        return data.start_preparation(body.kind,body.dataset_id)
    except (ValueError,OSError) as exc:raise HTTPException(422,str(exc)) from exc

@app.post('/api/small-talk/preparations')
def start_small_talk_preparation(body:PreparationRequest):
    try:
        data,_,_=small_talk_services(ROOT,coordinator)
        return data.start_preparation(body.kind,body.dataset_id)
    except (ValueError,OSError,KeyError,SyntaxError) as exc:raise HTTPException(422,str(exc)) from exc

@app.post('/api/eco/bio',include_in_schema=False)
def old_bio(body:BioRequest):
    return start_preparation(PreparationRequest(domain_id=body.domain_id,kind='ner',dataset_id=body.dataset_id))

@app.get('/api/preparations/{job_id}')
@app.get('/api/eco/preparations/{job_id}',include_in_schema=False)
@app.get('/api/eco/bio/{job_id}',include_in_schema=False)
def preparation_status(job_id:str,domain_id:str|None=None):
    try:return preparation_payload(selected(domain_id)[0],job_id)
    except ValueError as exc:raise HTTPException(404,str(exc)) from exc

def preparation_payload(data,job_id):
    job=data.job(job_id)
    if job['status']!='done':
        return job

    def preview(filename):
        try:
            rows=json.loads(data.artifact(job_id,filename).read_text(encoding='utf-8-sig'))
            if not isinstance(rows,list):
                raise ValueError('Ожидался список записей')
        except (OSError,ValueError) as exc:
            raise ValueError(f'Повреждён или недоступен файл {filename}') from exc
        return rows[:3]

    try:
        if job['kind']=='gliner':
            job['previews']={name:preview(name) for name in job['summary']['sets']}
            return job
        filename='dataset.json' if job['kind']=='ner' else 'dataset_classifier.json' if job['kind']=='classifier' else 'cross_encoder_dataset.json'
        job['preview']=preview(filename)
        if not job['preview'] and job['kind']=='ner':
            example=next((f'dataset_{name}.json' for name in job['ner_entities']
                          if job['counts'].get(f'dataset_{name}.json')),None)
            filename=example or 'candidate_dataset.json'
            job['preview']=preview(filename)
    except ValueError as exc:
        job.update(status='error',error=str(exc))
    return job

@app.get('/api/preparations/{job_id}/log')
@app.get('/api/small-talk/preparations/{job_id}/log')
def preparation_log(job_id:str,request:Request,domain_id:str|None=None):
    try:
        data=small_talk_services(ROOT,coordinator)[0] if request.url.path.startswith('/api/small-talk/') else selected(domain_id)[0]
        data.job(job_id)
        path=data.bio_dir/job_id/'script.log'
        if not path.is_file() or not path.resolve().is_relative_to(data.bio_dir.resolve()):
            raise ValueError('Журнал подготовки не найден')
        return FileResponse(path,filename=f'preparation-{job_id}.log',media_type='text/plain')
    except (ValueError,OSError) as exc:raise HTTPException(404,str(exc)) from exc

@app.get('/api/small-talk/preparations/{job_id}')
def small_talk_preparation_status(job_id:str):
    try:return preparation_payload(small_talk_services(ROOT,coordinator)[0],job_id)
    except ValueError as exc:raise HTTPException(404,str(exc)) from exc

@app.get('/api/preparations/{job_id}/files/{filename}')
@app.get('/api/eco/preparations/{job_id}/files/{filename}',include_in_schema=False)
@app.get('/api/eco/bio/{job_id}/files/{filename}',include_in_schema=False)
def download_artifact(job_id:str,filename:str,domain_id:str|None=None):
    try:return FileResponse(selected(domain_id)[0].artifact(job_id,filename),filename=filename,media_type='text/x-python' if filename.endswith('.py') else 'application/json')
    except ValueError as exc:raise HTTPException(404,str(exc)) from exc

@app.get('/api/small-talk/preparations/{job_id}/files/{filename}')
def download_small_talk_artifact(job_id:str,filename:str):
    try:
        data,_,_=small_talk_services(ROOT,coordinator)
        return FileResponse(data.artifact(job_id,filename),filename=filename,
                            media_type='text/x-python' if filename.endswith('.py') else 'application/json')
    except ValueError as exc:raise HTTPException(404,str(exc)) from exc

@app.get('/api/preparations/{job_id}/report')
@app.get('/api/eco/preparations/{job_id}/report',include_in_schema=False)
@app.get('/api/eco/bio/{job_id}/report',include_in_schema=False)
def report(job_id:str,domain_id:str|None=None):
    try:
        data=selected(domain_id)[0]
        filename='report.json' if data.job(job_id)['kind']=='gliner' else 'annotation_report.json'
        return json.loads(data.artifact(job_id,filename).read_text(encoding='utf-8'))
    except ValueError as exc:raise HTTPException(404,str(exc)) from exc

@app.get('/api/preparations/{job_id}/excluded')
def download_excluded(job_id:str,domain_id:str|None=None,format:Literal['csv','txt']='csv'):
    from infrastructure.bio_review_export import export_excluded
    try:
        # artifact() проверяет завершение запуска, принадлежность выбранной
        # области и доступность отчёта. Работает и с прежними результатами BIO.
        data=selected(domain_id)[0]
        path=data.artifact(job_id,'annotation_report.json')
        report_data=json.loads(path.read_text(encoding='utf-8'))
        content=export_excluded(report_data,format)
        return Response(content,media_type='text/csv; charset=utf-8' if format=='csv' else 'text/plain; charset=utf-8',
                        headers={'Content-Disposition':f'attachment; filename="excluded-phrases-{data.profile.id}-{job_id}.{format}"'})
    except ValueError as exc:raise HTTPException(404,str(exc)) from exc

@app.get('/api/preparations/{job_id}/download')
@app.get('/api/eco/preparations/{job_id}/download',include_in_schema=False)
@app.get('/api/eco/bio/{job_id}/download',include_in_schema=False)
def download_preparation(job_id:str,domain_id:str|None=None):
    try:return zip_preparation(selected(domain_id)[0],job_id,'schema-prepared-data.zip')
    except ValueError as exc:raise HTTPException(404,str(exc)) from exc

def zip_preparation(data,job_id,archive_name):
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as archive:
        for filename in data.available_artifacts(job_id):archive.write(data.artifact(job_id,filename),filename)
        if data.job(job_id).get('kind','ner')=='ner':
            from infrastructure.bio_review_export import export_excluded
            report_data=json.loads(data.artifact(job_id,'annotation_report.json').read_text(encoding='utf-8'))
            for format in ['csv','txt']:
                archive.writestr(f'excluded_phrases.{format}',export_excluded(report_data,format))
    return Response(buffer.getvalue(),media_type='application/zip',
                    headers={'Content-Disposition':f'attachment; filename="{archive_name}"'})

@app.get('/api/small-talk/preparations/{job_id}/download')
def download_small_talk_preparation(job_id:str):
    try:return zip_preparation(small_talk_services(ROOT,coordinator)[0],job_id,'small-talk-prepared-data.zip')
    except ValueError as exc:raise HTTPException(404,str(exc)) from exc

@app.post('/api/training')
@app.post('/api/eco/training',include_in_schema=False)
def start_training(body:TrainingRequest):
    try:
        training=selected(body.domain_id)[1]
        if body.task in GLINER_TASKS:
            options=(body.gliner_options or GLiNERTrainingOptions(
                precision='bf16' if body.device=='cuda' else 'fp32')).model_dump()
            if body.device=='cpu' and options['smoke']:
                options.update(precision='fp32',micro_batch=1,accumulation=1)
            return training.start(body.task,body.dataset_id,body.epochs,body.source,
                                  gliner_options=options,device=body.device)
        return training.start(body.task,body.dataset_id,body.epochs,body.source,device=body.device)
    except (ValueError,OSError) as exc:raise HTTPException(422,str(exc)) from exc

@app.get('/api/training/{job_id}')
@app.get('/api/eco/training/{job_id}',include_in_schema=False)
def training_status(job_id:str,domain_id:str|None=None):
    try:return selected(domain_id)[1].status(job_id)
    except (ValueError,KeyError) as exc:raise HTTPException(404,'Обучение не найдено в выбранной области') from exc

@app.post('/api/small-talk/training')
def start_small_talk_training(body:TrainingRequest):
    try:
        _,training,_=small_talk_services(ROOT,coordinator)
        return training.start(body.task,body.dataset_id,body.epochs,body.source,device=body.device)
    except (ValueError,OSError,KeyError,SyntaxError) as exc:raise HTTPException(422,str(exc)) from exc

@app.get('/api/small-talk/training/{job_id}')
def small_talk_training_status(job_id:str):
    try:return small_talk_services(ROOT,coordinator)[1].status(job_id)
    except KeyError as exc:raise HTTPException(404,'Обучение Small Talk не найдено') from exc

@app.get('/api/training/{job_id}/log')
@app.get('/api/small-talk/training/{job_id}/log')
def training_log(job_id:str,request:Request,domain_id:str|None=None):
    try:
        training=small_talk_services(ROOT,coordinator)[1] if request.url.path.startswith('/api/small-talk/') else selected(domain_id)[1]
        return FileResponse(training.log_path(job_id),filename=f'training-{job_id}.log',media_type='text/plain')
    except (ValueError,OSError,KeyError) as exc:raise HTTPException(404,'Журнал обучения не найден') from exc

def domain_analysis(body):
    engine=adapter(body.domain_id)
    if body.classifier is not None or body.extractor not in (None,'current'):
        classifier,extractor=body.classifier or body.mode,body.extractor or 'current'
        if classifier not in {'2','ce'} or extractor!='current':
            if not callable(getattr(engine,'analyze_with_methods',None)):
                raise HTTPException(422,'Выбранный адаптер области не поддерживает выбор методов')
            try:
                return engine.analyze_with_methods(body.text,classifier,extractor,body.slot_strategy)
            except (ValueError,OSError) as exc:raise HTTPException(422,str(exc)) from exc
        return engine.analyze(body.text,classifier)
    return engine.analyze(body.text,body.mode)

def routed_analysis(body):
    if body.routing=='combined' and (body.dialog_active or body.expected_reply):
        result={'route':'domain','reason':'active_dialog','small_talk':None}
    else:
        domain=active_profile(ROOT,body.domain_id)
        try:
            profile=assistant_profile(domain)
            _,_,model=small_talk_services(ROOT,coordinator)
            handler=SmallTalkHandler(model,*thresholds(combined=body.routing=='combined'))
        except (ValueError,OSError):
            if body.routing=='small_talk':raise
            result={'route':'domain','reason':'model_unavailable','small_talk':None}
        else:
            if body.routing=='small_talk':
                result=handler.analyze(body.text,profile)
                if result['decision']=='input_too_long':
                    raise HTTPException(422,result['message'])
                return {'route':'small_talk','small_talk':result}
            result=handler.route(body.text,profile)
    if result['route']=='domain':
        try:result['domain_result']=domain_analysis(body)
        except HTTPException as exc:
            result.update(domain_error=exc.detail,domain_error_status=exc.status_code)
    return result

@app.post('/api/analyze')
@app.post('/api/eco/analyze',include_in_schema=False)
def analyze(body:AnalyzeRequest):
    try:
        active_profile(ROOT,body.domain_id)
        if body.routing=='domain':
            return domain_analysis(body)
        if not body.text.strip():
            raise ValueError("Введите текст запроса")
        return routed_analysis(body)
    except (ValueError,OSError) as exc:raise HTTPException(422,str(exc)) from exc

if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=int(os.getenv('NLU_PANEL_PORT','5001')))
