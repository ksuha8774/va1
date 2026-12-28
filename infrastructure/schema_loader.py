"""Свежие Frame из локальной схемы с общими классами фреймворка."""
import hashlib
import builtins
import ast
import re
import sys
from functools import lru_cache
from importlib.abc import Loader, MetaPathFinder
from importlib import import_module
from importlib.util import spec_from_file_location
from pathlib import Path
from threading import RLock
from types import ModuleType
from framework_domain.entity_types import Frame, SlotDescription, Entity, Category
from framework_domain import entity_types

SCHEMA_FORMAT = 'domain/schema.py-v1'
_load_lock = RLock()
_CORE_IMPORTS = {
    'domain.entity_types': 'framework_domain.entity_types',
    'domain.bio_conversion': 'framework_domain.bio_conversion',
    'domain.training_model': 'framework_domain.training_model',
    'domain.storage_schema': 'infrastructure.storage_schema',
}


def is_extra_model_source(name):
    return (isinstance(name, str) and name.endswith(".py")
            and name[:-3].isidentifier() and name not in {"schema.py", "entities.py", "__init__.py"})


@lru_cache(maxsize=12)
def _declared_source_files(path, source):
    try:
        declarations = ast.parse(source, str(path)).body if b"MODEL_SOURCE_FILES" in source else ()
    except SyntaxError as exc:
        raise ValueError(f'Не удалось прочитать {path.name}: {exc}') from exc
    declared = []
    for node in declarations:
        if not (isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "MODEL_SOURCE_FILES"
                        for target in node.targets)):
            continue
        names = ast.literal_eval(node.value)
        if (not isinstance(names, (list, tuple))
                or any(not is_extra_model_source(name) or name in declared for name in names)
                or len(set(names)) != len(names)):
            raise ValueError("MODEL_SOURCE_FILES должен перечислять отдельные соседние файлы .py")
        declared.extend(names)
    return tuple(declared)


def model_source_paths(path, source):
    """MODEL_SOURCE_FILES can declare literal names of additional sibling modules."""
    path = Path(path).resolve()
    files = {"schema.py": path}
    dictionary = path.with_name("entities.py")
    if dictionary.is_file():
        files["entities.py"] = dictionary
    for name in _declared_source_files(path, source):
        file = path.with_name(name).resolve(strict=True)
        if file.parent != path.parent or not file.is_file():
            raise ValueError(f"{name} должен находиться рядом со схемой")
        files[name] = file
    return files


def read_model_sources(path):
    source = Path(path).read_bytes()
    return {name: source if name == "schema.py" else file.read_bytes()
            for name, file in model_source_paths(path, source).items()}


def extra_model_sources(sources):
    return sorted(name for name in sources if is_extra_model_source(name))


def model_source_hash(sources):
    # Keep the original raw schema hash for profiles without extra files.
    digest = hashlib.sha256(sources["schema.py"])
    for name in extra_model_sources(sources):
        digest.update(b"\0" + name.encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(sources[name]).digest())
    return digest.hexdigest()


class _AdditionalSources(MetaPathFinder, Loader):
    """Load declared modules from the same captured bytes as the schema."""

    def __init__(self, package, folder, sources, model_builtins):
        self.modules = {f"{package}.{Path(name).stem}": (folder / name, sources[name])
                        for name in extra_model_sources(sources)}
        self.model_builtins = model_builtins

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self.modules:
            return spec_from_file_location(fullname, self.modules[fullname][0], loader=self)
        return None

    def exec_module(self, module):
        path, content = self.modules[module.__name__]
        module.__dict__['__builtins__'] = self.model_builtins
        exec(compile(content, str(path), "exec"), module.__dict__)


def read_schema_details(path, *, sources=None, sort_ner=True):
    path=Path(path).resolve()
    sources = read_model_sources(path) if sources is None else sources
    source=sources['schema.py']
    # У каждой папки своё временное пространство имён для .entities.
    package='_frame_schema_'+hashlib.sha256(str(path.parent).encode()).hexdigest()[:16]
    dictionary = path.with_name('entities.py')
    definitions = ModuleType(package + '.entities')
    definitions.__file__ = str(dictionary)
    definitions.__package__ = package
    definitions.__dict__.update({name: value for name, value in vars(entity_types).items()
                                 if not name.startswith('_')})

    def model_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and fromlist:
            if name == 'domain.entities':
                return definitions
            if name in _CORE_IMPORTS:
                return import_module(_CORE_IMPORTS[name])
        return builtins.__import__(name, globals, locals, fromlist, level)

    model_builtins = {**vars(builtins), '__import__': model_import}
    definitions.__dict__['__builtins__'] = model_builtins
    with _load_lock:
        holder=ModuleType(package);holder.__path__=[str(path.parent)]
        sys.modules[package]=holder
        extra = _AdditionalSources(package, path.parent, sources, model_builtins)
        if extra.modules:
            sys.meta_path.insert(0, extra)
        try:
            if 'entities.py' in sources:
                sys.modules[definitions.__name__]=definitions
                exec(compile(sources['entities.py'], str(dictionary), 'exec'), definitions.__dict__)
            module=ModuleType(package+'.schema');module.__file__=str(path);module.__package__=package
            sys.modules[module.__name__]=module
            module.__dict__['__builtins__'] = model_builtins
            exec(compile(source,str(path),'exec'),module.__dict__)
        except (SyntaxError,NameError,ImportError,TypeError,AttributeError) as exc:
            raise ValueError(f'Не удалось прочитать {path.name}: {exc}') from exc
        finally:
            if extra.modules:
                sys.meta_path.remove(extra)
            for name in list(sys.modules):
                if name==package or name.startswith(package+'.'):sys.modules.pop(name,None)
    frames=getattr(module,'CLASS_SCHEMA',None)
    if not isinstance(frames,list) or not frames:
        raise ValueError('В schema.py нужен непустой CLASS_SCHEMA с объектами Frame')
    categories=set();entities={}
    for frame in frames:
        if not isinstance(frame,Frame) or not isinstance(frame.category,Category) or not isinstance(frame.category.name,str) or not frame.category.name.strip():
            raise ValueError('Каждый Frame должен использовать общие Frame и Category из framework_domain.entity_types')
        category=frame.category.name
        if category in categories:raise ValueError(f'Повторяется категория {category}')
        categories.add(category)
        if not isinstance(frame.category.phrases,list) or any(not isinstance(text,str) or not text.strip() for text in frame.category.phrases):
            raise ValueError(f'У {category} phrases должен быть списком непустых строк')
        if not isinstance(frame.slots,list) or any(not isinstance(slot,SlotDescription) or not isinstance(slot.entity,Entity) for slot in frame.slots):
            raise ValueError(f'У {category} slots должен содержать общие SlotDescription и Entity')
        for slot in frame.slots:
            name=slot.entity.name
            if not isinstance(name,str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*',name) or name in {'classifier','cross_encoder'}:
                raise ValueError(f'Некорректное имя сущности: {name!r}; используйте латиницу, цифры и подчёркивания')
            if name in entities and entities[name] != slot.entity:raise ValueError(f'Сущность {name} определена по-разному')
            entities[name]=slot.entity
    ner=getattr(module,'NER_ENTITIES',sorted(entities))
    if not isinstance(ner,(list,tuple,set)) or any(not isinstance(name,str) or name not in entities for name in ner):
        raise ValueError('NER_ENTITIES должен перечислять имена сущностей из слотов схемы')
    ner_names = sorted(set(ner)) if sort_ner or isinstance(ner, set) else list(dict.fromkeys(ner))
    settings={'ner_entities':ner_names, 'name':getattr(module,'DOMAIN_NAME','Основная область'),
              'current_models':getattr(module,'CURRENT_MODELS',{}),
              'analysis_adapter':getattr(module,'ANALYSIS_ADAPTER',None),
              'slot_rules_factory':getattr(module,'SLOT_RULES_FACTORY',None),
              'extraction_policies':getattr(module,'EXTRACTION_POLICIES',{}),
              'analysis_files':getattr(module,'ANALYSIS_FILES',()),
              'object_type_resolver':getattr(module,'OBJECT_TYPE_RESOLVER',None),
              'object_type_source_entity':getattr(module,'OBJECT_TYPE_SOURCE_ENTITY',None)}
    if not isinstance(settings['name'],str) or not settings['name'].strip():raise ValueError('DOMAIN_NAME должен быть непустой строкой')
    if not isinstance(settings['current_models'],dict) or any(not isinstance(k,str) or not isinstance(v,str) for k,v in settings['current_models'].items()):
        raise ValueError('CURRENT_MODELS должен быть словарём имя модели → относительная папка')
    for key in ('analysis_adapter','slot_rules_factory'):
        value=settings[key]
        if value is not None and (not isinstance(value,str)
                                  or not re.fullmatch(r'[\w.]+:\w+',value)):
            raise ValueError(f'{key}: ожидается ссылка модуль:имя')
    policies=settings['extraction_policies']
    if not isinstance(policies,dict) or any(name not in entities or not isinstance(policy,dict)
                                            for name,policy in policies.items()):
        raise ValueError('EXTRACTION_POLICIES должен задавать настройки слотов схемы')
    files=settings['analysis_files']
    if not isinstance(files,(tuple,list)) or any(not isinstance(file,str) or not file for file in files):
        raise ValueError('ANALYSIS_FILES должен перечислять пути к предметным данным')
    return frames,source,settings

def read_schema(path, *, sources=None):
    frames,source,_=read_schema_details(path, sources=sources)
    return frames,source

def describe_frames(frames):
    return [{'category':frame.category.name,'phrases':list(frame.category.phrases),
             'slots':[slot.entity.name for slot in frame.slots]} for frame in frames]
