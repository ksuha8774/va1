# web_app.py
"""
Веб-интерфейс NLU Ticket System на FastAPI.
Запуск: python web_app.py
Открыть: http://localhost:5000
Документация API: http://localhost:5000/docs
"""
import os
import sys
from pathlib import Path

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from config import cfg

import logging
from typing import Optional
from contextlib import asynccontextmanager
from collections import OrderedDict
from threading import Lock
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Импорты системы ───────────────────────────────────────────────────────────
from infrastructure.ml.transformers_adapters import GLiNERSlotExtractor
from infrastructure.extractors import SmartEntityExtractor
from infrastructure.active_domain import active_profile
from infrastructure.schema_analysis import SchemaAnalysis
from infrastructure.system_factory import schema_slots
from application.use_cases import AnalyzeTicketSpecificSimpleUseCase, AnalyzeTicketLLMUseCase

CHROMA_DIR        = str(cfg.CHROMA_DIR)

MODE_NAMES = {"1": "specific_simple", "2": "schema_driven", "3": "llm"}

# ── Глобальное состояние ──────────────────────────────────────────────────────
state = {
    "use_cases":   {},
    "ticket_repo": None,
    "vector_repo": None,
    "schema_repo": None,
    "last_result": None,
    "last_mode":   "2",
    "classifier": "",
    "mode_errors": {},
    "analyses": OrderedDict(),
}
analysis_lock = Lock()


def init_system():
    print("[Web] Инициализация системы...")

    warnings = cfg.validate()
    for w in warnings:
        print(f"[Config] ⚠ {w}")

    engine = SchemaAnalysis(active_profile(Path(BASE_DIR)))
    status = engine.status()
    schema_repo = engine.schema
    state["schema_repo"] = schema_repo
    try:
        state["use_cases"]["2"] = engine.case("2")
        state["classifier"] = status["model_paths"]["classifier"]
        if os.getenv("WEB_ENABLE_GLINER", "0") == "1":
            try:
                gliner = SmartEntityExtractor(GLiNERSlotExtractor(threshold=0.45),
                                              engine.settings.EXTRACTION_POLICIES)
                state["use_cases"]["1"] = AnalyzeTicketSpecificSimpleUseCase(
                    state["use_cases"]["2"].classifier, gliner, schema_slots(schema_repo), schema_repo)
            except Exception as exc:
                state["mode_errors"]["1"] = str(exc)
        else:
            state["mode_errors"]["1"] = "GLiNER не включён в настройках запуска"
    except Exception as exc:
        state["mode_errors"]["2"] = getattr(exc, "detail", str(exc))

    # ── Elasticsearch ─────────────────────────────────────────────────────────
    try:
        from infrastructure.elastic_repository import ElasticTicketRepository
        repo = ElasticTicketRepository(host=cfg.ES_HOST)
        repo.get_total_count()
        state["ticket_repo"] = repo
        print("[Web] ES подключён.")
    except Exception as e:
        print(f"[Web] ES недоступен: {e}")

    # ── Chroma ────────────────────────────────────────────────────────────────
    # !!! проверить почему не загружаются базы сформиорванные на другом компе
    try:
        from infrastructure.vector_repository import ChromaVectorRepository
        vrepo = ChromaVectorRepository(persist_directory=CHROMA_DIR)
        state["vector_repo"] = vrepo
        print("[Web] Chroma подключена.")
    except Exception as e:
        print(f"[Web] Chroma недоступна: {e}")

    # ── LLM ─────────────────────────────────────────────────────────
    # очень попохоже на state["use_cases"]["1"], возмодно нало обощить
    try:
        from infrastructure.ml.llm_adapters import LLMAnalyzer
        if not cfg.LLM_API_KEY.strip():
            raise ValueError("Для режима LLM укажите LLM_API_KEY в .env")
        analyzer = LLMAnalyzer.from_config()
        state["use_cases"]["3"] = AnalyzeTicketLLMUseCase(
            analyzer=analyzer, schema=schema_repo,
        )
        print("[Web] Режим 3 (LLM) готов.")
    except Exception as e:
        state["mode_errors"]["3"] = str(e)
        print(f"[Web] LLM недоступна: {e}")

    print("[Web] Система готова.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_system()
    yield
    print("[Web] Завершение работы.")


app = FastAPI(
    title="Байкал · лаборатория NLU",
    description="Проверка запросов, разметка примеров и обучение моделей",
    version="2.0.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
from web_workspace_api import router as workspace_router
app.include_router(workspace_router)


# ── Вспомогательные функции ───────────────────────────────────────────────────
def to_python(obj):
    """Рекурсивно конвертирует numpy-типы в стандартные Python-типы."""
    try:
        import numpy as np
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
    except ImportError:
        pass
    if isinstance(obj, dict):            return {k: to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):   return [to_python(i) for i in obj]
    return obj


# ── Pydantic-модели запросов ──────────────────────────────────────────────────
class AnalyzeRequest(BaseModel):
    text: str
    mode: str = "2"

class SearchRequest(BaseModel):
    query: str

class SimilarRequest(BaseModel):
    text: str
    mode: str = "2"

class DeleteRequest(BaseModel):
    doc_id: str

class SaveRequest(BaseModel):
    result_id: str


# ── HTML ──────────────────────────────────────────────────────────────────────
_HTML_PATH = os.path.join(BASE_DIR, "static", "workspace.html")

@app.get("/", response_class=HTMLResponse)
def index():
    if not os.path.exists(_HTML_PATH):
        return HTMLResponse(
            "<h2>Ошибка: файл static/workspace.html не найден.</h2>"
            "<p>Восстановите файл <code>workspace.html</code> в папке <code>static</code>.</p>",
            status_code=500
        )
    with open(_HTML_PATH, encoding="utf-8") as f:
        return f.read()


# ── API endpoints ─────────────────────────────────────────────────────────────

@app.get("/api/status")
def api_status():
    return {
        "es":     state["ticket_repo"] is not None,
        "chroma": state["vector_repo"] is not None,
        "modes":  list(state["use_cases"].keys()),
        "classifier": state["classifier"],
        "mode_errors": state["mode_errors"],
    }


@app.post("/api/analyze")
def api_analyze(body: AnalyzeRequest):
    text = body.text.strip()
    mode = body.mode

    if not text:
        raise HTTPException(status_code=422, detail="Текст тикета пустой")

    use_case = state["use_cases"].get(mode)
    if not use_case:
        raise HTTPException(status_code=422, detail=f"Режим {mode} недоступен")

    try:
        with analysis_lock:
            result = use_case.execute(text)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка обработки: {e}")

    all_slots = result.universal_slots + result.specific_slots
    slots_out = [
        {
            "entity": sv.description.entity.name,
            "value":  sv.text_value,
            "score":  round(float(sv.score), 3),
            "raw_text": sv.raw_text,
            "start": sv.start,
            "end": sv.end,
        }
        for sv in all_slots
    ]

    state["last_result"] = result
    state["last_mode"]   = mode
    result_id = uuid4().hex
    with analysis_lock:
        state["analyses"][result_id] = (result, mode)
        while len(state["analyses"]) > 100:
            state["analyses"].popitem(last=False)

    return to_python({
        "text": text,
        "result_id": result_id,
        "category":   result.category.name if result.category else None,
        "category_description": result.category.description if result.category else "",
        "confidence": round(float(result.class_confidence), 4),
        "slots":      slots_out,
    })


@app.post("/api/save")
def api_save(body: Optional[SaveRequest] = None):
    if not state["ticket_repo"]:
        raise HTTPException(status_code=503, detail="ES недоступен")

    with analysis_lock:
        selected = state["analyses"].get(body.result_id) if body else None
    result = selected[0] if selected else (None if body else state.get("last_result"))
    if not result:
        raise HTTPException(
            status_code=400,
            detail="Нет результата для сохранения — сначала проанализируйте тикет"
        )

    mode = selected[1] if selected else state.get("last_mode", "2")
    doc_id = state["ticket_repo"].save(
        result, pipeline_mode=MODE_NAMES.get(mode, mode)
    )
    vector_saved = False
    if state["vector_repo"] and doc_id:
        try:
            state["vector_repo"].add(result, doc_id=doc_id)
            vector_saved = True
        except Exception as e:
            # Elasticsearch is the primary store. A missing/download-failed
            # embedding model must not turn an already successful save into 500.
            logger.warning("Тикет сохранён в ES, но не проиндексирован в Chroma: %s", e)

    state["last_result"] = None
    if body:
        with analysis_lock:
            state["analyses"].pop(body.result_id, None)
    message = "Сохранено в ES и Chroma" if vector_saved else "Сохранено в ES"
    return {"ok": True, "message": message, "doc_id": doc_id}


@app.post("/api/search")
def api_search(body: SearchRequest):
    if not state["ticket_repo"]:
        raise HTTPException(status_code=503, detail="ES недоступен")
    results = state["ticket_repo"].search(query=body.query, limit=10)
    return to_python({"results": results})


@app.post("/api/similar")
def api_similar(body: SimilarRequest):
    if not state["ticket_repo"]:
        raise HTTPException(status_code=503, detail="ES недоступен")

    use_case = state["use_cases"].get(body.mode)
    if not use_case:
        raise HTTPException(status_code=422, detail=f"Режим {body.mode} недоступен")

    ticket  = use_case.execute(body.text)
    results = state["ticket_repo"].find_similar(ticket, limit=10)
    return to_python({"results": results})


@app.post("/api/delete")
def api_delete(body: DeleteRequest):
    if not state["ticket_repo"]:
        raise HTTPException(status_code=503, detail="ES недоступен")

    deleted_es = state["ticket_repo"].delete(body.doc_id)
    deleted_ch = False
    if state["vector_repo"]:
        deleted_ch = state["vector_repo"].delete(body.doc_id)

    if deleted_es:
        msg = "Тикет удалён из ES"
        if state["vector_repo"]:
            msg += " и Chroma" if deleted_ch else " (в Chroma не найден)"
        return {"ok": True, "message": msg}
    return {"ok": False, "message": "Тикет не найден в ES"}


@app.get("/api/stats")
def api_stats():
    if not state["ticket_repo"]:
        raise HTTPException(status_code=503, detail="ES недоступен")
    stats = state["ticket_repo"].get_stats()
    total = state["ticket_repo"].get_total_count()
    return to_python({"stats": stats, "total": total})


@app.get("/api/chroma/stats")
def api_chroma_stats():
    if not state["vector_repo"]:
        raise HTTPException(status_code=503, detail="Chroma недоступна")
    return {
        "tickets":  state["vector_repo"].count(),
        "entities": state["vector_repo"].count_entities(),
    }


@app.post("/api/chroma/import")
def api_chroma_import():
    if not state["vector_repo"]:
        raise HTTPException(status_code=503, detail="Chroma недоступна")
    if not state["ticket_repo"]:
        raise HTTPException(status_code=503, detail="ES недоступен")
    count = state["vector_repo"].import_from_elastic(state["ticket_repo"])
    return {"message": f"Импортировано {count} тикетов в Chroma"}


@app.post("/api/chroma/index-entities")
def api_chroma_index():
    if not state["vector_repo"]:
        raise HTTPException(status_code=503, detail="Chroma недоступна")
    schema = state["schema_repo"]
    if schema is None:
        raise HTTPException(status_code=503, detail="Схема недоступна")
    entities = [slot.entity for slot in schema_slots(schema)]
    count = state["vector_repo"].index_entities(entities)
    return {"message": f"Проиндексировано {count} значений сущностей"}


# ── Старый адрес обучения: запуск перенесён на POST /api/training ──────────────

@app.get("/api/train/{model}")
def api_train_legacy(model: str):
    raise HTTPException(status_code=410, detail="Обучение перенесено в POST /api/training. Используйте новую вкладку обучения")


# ── Запуск ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "web_app:app",
        host=cfg.HOST,
        port=cfg.PORT,
        reload=cfg.DEBUG,
    )
