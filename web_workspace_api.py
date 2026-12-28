"""API разметки и обучения. Не требует Elasticsearch, LLM или Chroma."""
import io
import json
import zipfile
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field
from config import BASE_DIR
from infrastructure.active_domain import active_profile
from infrastructure.web_workspace import AnnotationStore, TrainingWorkspace
from infrastructure.schema_repository import InMemorySchemaRepository
from infrastructure.data.information_model_repository import get_model_repository, ner_records, InformationModelClassificationRepository
from framework_domain.bio_conversion import from_bio

# This compatibility endpoint serves the original single-profile workspace.
profile = active_profile(BASE_DIR)

def original_annotation_store():
    if profile.id != "project":
        raise HTTPException(404, "Архив ручной разметки хранится отдельно от активной модели")


router = APIRouter(prefix="/api", dependencies=[Depends(original_annotation_store)])
workspace_schema = InMemorySchemaRepository(profile.load()[0])
categories = {name: frame.category.description for name, frame in workspace_schema.get_schema().items()}
entities = sorted({slot.entity.name for frame in workspace_schema.get_schema().values() for slot in frame.slots})
annotations = AnnotationStore(BASE_DIR, categories, entities)
training = TrainingWorkspace(BASE_DIR, annotations, model_provider=profile.current_models,
                             example_paths=(BASE_DIR / "data/ecoassistant_train.json",))


class SpanRequest(BaseModel):
    entity: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    code: str = Field(default="", max_length=100)


class AnnotationRequest(BaseModel):
    text: str = Field(min_length=1, max_length=6000)
    category: str
    spans: list[SpanRequest] = Field(default_factory=list, max_length=100)
    reviewed: bool = False
    pending_id: str | None = None


class TrainingRequest(BaseModel):
    task: str
    dataset_id: str
    epochs: int = Field(default=3, ge=1, le=30)
    source: str = "current"


@router.get("/workspace")
def workspace():
    repository = get_model_repository(annotations.root / "data" / "information_model.json")
    return {"categories": categories, "entities": entities,
            "frame_entities": {f.category.name: [s.entity.name for s in f.slots] for f in workspace_schema.get_schema().values() if f.category},
            "annotations": annotations.list(), "datasets": training.catalog(),
            "information_model": repository.load().statistics() if repository.path.exists() else None,
            "training_missing": training.missing_dependencies(),
            "cross_encoder_missing": training.missing_dependencies("cross_encoder")}


@router.post("/annotations")
def save_annotation(body: AnnotationRequest):
    try:
        record = annotations.save(body.model_dump())
        repository = get_model_repository(annotations.root / "data" / "information_model.json")
        updated = repository.path.exists()
        if updated:
            repository.approve(record, body.pending_id)
        return {"ok": True, "record": record, "information_model_updated": updated}
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/information-model/pending")
def next_pending_phrase():
    repository = get_model_repository(annotations.root / "data" / "information_model.json")
    if not repository.path.exists():
        return {"count": 0, "item": None}
    model = repository.load()
    if not model.pending:
        return {"count": 0, "item": None}
    item = model.pending[0]
    try:
        phrase = from_bio(item["record"], model.entities, item.get("scope"))
        spans = [{"entity": m.entity.name, "start": m.start, "end": m.end, "code": m.entity_code.code}
                 for m in phrase.mentions]
    except (ValueError, KeyError, TypeError):
        spans = []
    candidates = item["category_candidates"]
    return {"count": len(model.pending), "item": {
        "id": item["id"], "text": item["record"]["text"], "spans": spans,
        "category": candidates[0] if len(candidates) == 1 else "",
        "reason": item["reason"], "sources": item["sources"],
    }}


@router.get("/information-model/export")
def export_model_bio():
    repository = get_model_repository(annotations.root / "data" / "information_model.json")
    if not repository.path.exists():
        raise HTTPException(404, "Сначала перенесите BIO-датасеты в информационную модель")
    model = repository.load()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for entity in [None, *sorted(model.entities)]:
            filename = f"dataset_{entity}.json" if entity else "dataset.json"
            archive.writestr(filename, json.dumps(list(ner_records(model, entity)), ensure_ascii=False, indent=2))
        texts, labels = InformationModelClassificationRepository(repository.path).load_data()
        archive.writestr("dataset_classifier.json", json.dumps(
            [{"text": text, "class": label} for text, label in zip(texts, labels)], ensure_ascii=False, indent=2))
    return Response(buffer.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="information-model-bio.zip"'})


@router.get("/annotations/export")
def export_annotations():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, records in annotations.datasets().items():
            archive.writestr(name, json.dumps(records, ensure_ascii=False, indent=2))
        archive.writestr("annotations.json", json.dumps(annotations.list(), ensure_ascii=False, indent=2))
    return Response(buffer.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="reviewed-datasets.zip"'})


@router.post("/training")
def start_training(body: TrainingRequest):
    try:
        return training.start(body.task, body.dataset_id, body.epochs, body.source)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/training/{job_id}")
def training_status(job_id: str):
    try:
        return training.status(job_id)
    except KeyError as exc:
        raise HTTPException(404, "Запуск не найден. После перезапуска сервера журнал остаётся в models/web_runs") from exc
