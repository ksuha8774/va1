"""Области обнаруживаются по schema.py; общий JSON с данными не нужен."""
import ast
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
from infrastructure.schema_source import is_extra_model_source, model_source_hash, model_source_paths, read_schema_details

SLOT_RANKING_TASK = "cross_encoder_ranker"
PAIR_TRAINING_TASKS = frozenset({"cross_encoder", SLOT_RANKING_TASK})


@lru_cache(maxsize=12)
def _declared_domain_id(source):
    try:
        tree=ast.parse(source)
    except SyntaxError:
        return None
    for assignment in tree.body:
        if (isinstance(assignment,ast.Assign)
                and any(isinstance(target,ast.Name) and target.id=='DOMAIN_ID'
                        for target in assignment.targets)
                and isinstance(assignment.value,ast.Constant)
                and isinstance(assignment.value.value,str)):
            return assignment.value.value
    return None

@dataclass(frozen=True)
class DomainProfile:
    root: Path
    id: str
    schema: Path
    def load(self):return read_schema_details(self.schema)
    def sources(self):
        return model_source_paths(self.schema, self.schema.read_bytes())
    def source_hash(self):
        source = self.schema.read_bytes()
        extras = {name: path.read_bytes() for name, path in model_source_paths(self.schema, source).items()
                  if is_extra_model_source(name)}
        return model_source_hash({"schema.py": source, **extras})
    def dictionary_hash(self):
        dictionary=self.schema.with_name('entities.py')
        return hashlib.sha256(dictionary.read_bytes()).hexdigest() if dictionary.is_file() else None
    def matches_source(self, source, dictionary=None):
        return source == self.source_hash() and (dictionary is None or dictionary == self.dictionary_hash())
    @property
    def preparation_dir(self):return self.root/'runs/domains'/self.id/'preparations'
    @property
    def training_dir(self):return self.root/'models/domains'/self.id/'runs'
    def training_dir_for(self, task):
        return self.training_dir.parent / 'slot_ranking' / 'runs' if task == SLOT_RANKING_TASK else self.training_dir

    def slot_ranking_sources(self):
        folder = self.schema.parent / 'slot_ranking'
        pairs = folder / 'cross_encoder_dataset.json'
        if not pairs.is_file():
            return {}
        files = {pairs.name: pairs}
        split = folder / 'validation_split.json'
        if split.is_file():
            files[split.name] = split
        if any(not path.resolve().is_relative_to(self.schema.parent) for path in files.values()):
            raise ValueError("Пары ранжирования должны находиться внутри выбранной области")
        return files

    def analysis_files(self, settings):
        files = tuple((self.schema.parent / name).resolve() for name in settings.get("analysis_files", ()))
        if any(not path.is_relative_to(self.root) for path in files):
            raise ValueError("Предметные файлы проверки должны находиться внутри проекта")
        return files

    def configured_models(self):
        return self._configured_models(self.load()[2])

    def _configured_models(self, settings):
        from infrastructure.model_metadata import has_model_weights

        models={}
        for task,relative in settings['current_models'].items():
            path=(self.root/relative).resolve()
            allowed=self.root/'models/domains'/self.id
            owned=path.is_relative_to(allowed)
            if self.id=='project' and path.is_relative_to(self.root/'models'):
                parts=path.relative_to(self.root/'models').parts
                owned=owned or bool(parts and parts[0] not in {'domains','small_talk'})
            if not owned:
                raise ValueError(f'CURRENT_MODELS[{task}] указывает на веса вне области {self.id}')
            if task not in {'classifier','cross_encoder',*settings['ner_entities']}:
                continue
            if path.is_relative_to(self.training_dir_for(SLOT_RANKING_TASK).parent):
                raise ValueError(f'CURRENT_MODELS[{task}] указывает на каталог ранжирования значений')
            if not (path/'config.json').is_file() or not has_model_weights(path):
                continue
            run=path.parent/'run.json'
            if run.is_file():
                try:
                    row=json.loads(run.read_text(encoding='utf-8-sig'))
                except (OSError,ValueError):
                    continue
                if not isinstance(row,dict):
                    continue
                if (row.get('domain_id') != self.id or row.get('task') != task
                        or row.get('status') != 'done'):
                    raise ValueError(f'CURRENT_MODELS[{task}] ссылается на несовместимый запуск')
            models[task]=path
        return models

    def current_models(self, settings=None):
        """Последний успешный запуск каждой задачи только этой области.

        CURRENT_MODELS остаётся начальным набором, пока для задачи нет нового
        завершённого обучения. Незавершённые/ошибочные запуски не публикуются.
        """
        return {task: paths[0] for task, paths in self.model_candidates(settings).items()}

    def model_candidates(self, settings=None):
        """Список опубликованных версий задачи от новой к старой."""
        models = self.configured_models() if settings is None else self._configured_models(settings)
        from infrastructure.gliner_runtime import GLINER_TASKS
        tasks = {"classifier", "cross_encoder", *GLINER_TASKS, *(settings or self.load()[2])["ner_entities"]}
        completed = self._completed_runs(self.training_dir, tasks)
        if self.slot_ranking_sources():
            completed.extend(self._completed_runs(self.training_dir_for(SLOT_RANKING_TASK), {SLOT_RANKING_TASK}))
        candidates = {}
        for _, _, _, task, model in sorted(completed, reverse=True):
            candidates.setdefault(task, []).append(model)
        for task, model in models.items():
            versions = candidates.setdefault(task, [])
            if model not in versions:
                versions.append(model)
        return candidates

    def _completed_runs(self, directory, tasks):
        from infrastructure.gliner_runtime import GLINER_TASKS
        from infrastructure.model_metadata import gliner_checkpoint, has_model_weights
        completed = []
        training_root = directory.resolve()
        for path in directory.glob("*/run.json"):
            try:
                model = (path.parent / "model").resolve()
                if not path.resolve().is_relative_to(training_root) or not model.is_relative_to(training_root):
                    continue
                row = json.loads(path.read_text(encoding="utf-8"))
                if (row.get("domain_id") != self.id or row.get("status") != "done"
                        or row.get("task") not in tasks):
                    continue
                source = path.parent / "source/manifest.json"
                task = row["task"]
                if not has_model_weights(model):
                    continue
                if task in GLINER_TASKS:
                    if not source.is_file() or not (path.parent / "trainer_report.json").is_file():
                        continue
                    gliner_checkpoint(task, model, row)
                elif not (model / "config.json").is_file():
                    continue
                if task == SLOT_RANKING_TASK and not source.is_file():
                    continue
                if source.is_file():
                    manifest = json.loads(source.read_text(encoding="utf-8"))
                    kind = "gliner" if task in GLINER_TASKS else task if task in {"classifier", *PAIR_TRAINING_TASKS} else "ner"
                    if (manifest.get("domain_id", self.id) != self.id
                            or manifest.get("kind", kind) != kind
                            or (task == SLOT_RANKING_TASK and
                                (manifest.get("domain_id") != self.id or manifest.get("kind") != task))
                            or (kind == "ner" and task not in manifest.get("ner_entities", [task]))):
                        continue
                finished = row.get("completed_at")
                if finished:
                    timestamp = datetime.fromisoformat(finished.replace("Z", "+00:00"))
                    if timestamp.tzinfo is None:
                        timestamp = timestamp.replace(tzinfo=timezone.utc)
                    order = timestamp.timestamp()
                else:
                    # Старые манифесты не содержат completed_at. Они записываются
                    # после завершения процесса, поэтому используем время файла.
                    order = path.stat().st_mtime
                production = task not in GLINER_TASKS or not row.get("smoke")
                completed.append((production, order, path.parent.name, row["task"], model))
            except (OSError, ValueError, TypeError, AttributeError):
                # Запись манифеста ещё может завершаться в другом потоке.
                continue
        return completed

class DomainRegistry:
    def __init__(self,root):self.root=Path(root).resolve()

    def profiles(self):
        profiles={}
        for schema in sorted((self.root/'domains').glob('*/schema.py')):
            source=schema.resolve()
            if not source.is_relative_to(self.root):
                continue
            domain_id=self._domain_id(schema)
            if not re.fullmatch(r'[a-z][a-z0-9_\-]{0,49}',domain_id):
                continue
            if domain_id in profiles:
                raise ValueError(f'Идентификатор области {domain_id} объявлен в двух схемах')
            profiles[domain_id]=DomainProfile(self.root,domain_id,source)
        default=self.root/'domain/schema.py'
        if default.is_file():
            profiles.setdefault('project',DomainProfile(self.root,'project',default))
        return sorted(profiles.values(),key=lambda profile:(profile.id!='project',profile.id))

    @staticmethod
    def _domain_id(schema, default=...):
        # Keep the storage key independent of the directory without executing
        # schema code or opening its dictionaries during discovery.
        fallback=schema.parent.name if default is ... else default
        try:
            declared=_declared_domain_id(schema.read_bytes())
        except OSError:
            return fallback
        return fallback if declared is None else declared
    def get(self,domain_id=None):
        if domain_id is None:
            if (self.root/'domain/schema.py').is_file():
                from infrastructure.active_domain import active_profile
                return active_profile(self.root)
            domain_id='project'
        profile=next((p for p in self.profiles() if p.id==domain_id),None)
        if profile is None:raise ValueError('Область не найдена. Добавьте domains/<имя>/schema.py и entities.py')
        return profile
    def catalog(self):
        result=[]
        for profile in self.profiles():
            try:
                frames,_,settings=profile.load()
                result.append({'id':profile.id,'name':settings['name'],'source':profile.schema.relative_to(self.root).as_posix(),
                               'frames':len(frames),'records':sum(len(f.category.phrases) for f in frames),
                               'ner_entities':settings['ner_entities'],'error':None})
            except (ValueError,OSError) as exc:result.append({'id':profile.id,'name':profile.id,'error':str(exc)})
        return result
