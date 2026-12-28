# config.py
"""
Единая точка конфигурации проекта.

Читает переменные из .env файла (если есть) и предоставляет
типизированные константы для всех компонентов системы.

Использование:
    from config import cfg
    print(cfg.ES_HOST)
    print(cfg.MODELS_DIR)
"""
import os
from pathlib import Path

# Корень проекта — папка где лежит этот файл
BASE_DIR = Path(__file__).parent.resolve()

# Загружаем .env если он есть (без внешних зависимостей)
_env_path = BASE_DIR / ".env"
if _env_path.exists():
    with open(_env_path, encoding="utf-8") as _f:
        for _line in _f:
            _line = _line.strip()
            if not _line or _line.startswith("#") or "=" not in _line:
                continue
            _key, _, _val = _line.partition("=")
            # Не перезаписываем переменные которые уже заданы в окружении
            os.environ.setdefault(_key.strip(), _val.strip())


def _bool(key: str, default: bool = False) -> bool:
    return os.getenv(key, str(default)).lower() in ("1", "true", "yes")


def _path(key: str, default: str) -> Path:
    val = os.getenv(key, default)
    p   = Path(val)
    return p if p.is_absolute() else BASE_DIR / p


class Config:
    """Конфигурация системы. Все пути абсолютные."""

    # ── Elasticsearch ──────────────────────────────────────────────────────────
    ES_HOST: str       = os.getenv("ES_HOST", "http://localhost:9200")

    # ── ChromaDB ──────────────────────────────────────────────────────────────
    CHROMA_DIR: Path   = _path("CHROMA_DIR", "./chroma_db")

    # ── Веб-сервер ─────────────────────────────────────────────────────────────
    HOST: str    = os.getenv("HOST", "127.0.0.1")
    PORT: int    = int(os.getenv("PORT", "5000"))
    DEBUG: bool  = _bool("DEBUG", False)

    ACTIVE_CATEGORIES = tuple(filter(None, (v.strip() for v in os.getenv(
        "NLU_CATEGORIES", "").split(","))))

    # ── Пути к моделям ─────────────────────────────────────────────────────────
    MODELS_DIR: Path         = _path("MODELS_DIR", "./models")
    def _model_dir(self, key, task, fallback):
        if os.getenv(key):
            return _path(key, fallback)
        from infrastructure.active_domain import active_profile
        from infrastructure.schema_analysis import SchemaAnalysis
        engine = SchemaAnalysis(active_profile(BASE_DIR))
        paths = engine.status()["model_paths"]
        return BASE_DIR / paths.get(task, fallback)

    @property
    def CLASSIFIER_DIR(self) -> Path:
        return self._model_dir("CLASSIFIER_DIR", "classifier", "models/classifier_best")

    @property
    def CROSS_ENCODER_DIR(self) -> Path:
        return self._model_dir("CROSS_ENCODER_DIR", "cross_encoder", "models/cross_encoder")

    @property
    def FRAME_CLASSIFIER_DIR(self) -> Path:
        return self._model_dir("FRAME_CLASSIFIER_DIR", "cross_encoder", "models/cross_encoder")

    @property
    def LABEL_MAP_PATH(self) -> Path:
        return self.CLASSIFIER_DIR / "label_map.json"

    # ── Универсальный LLM-клиент (для генерации данных) ────────────────────────
    # Поддерживает любой OpenAI-совместимый провайдер:
    #   Groq:   LLM_BASE_URL=https://api.groq.com/openai/v1
    #   Gemini: LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
    #   Ollama: LLM_BASE_URL=http://localhost:11434/v1  LLM_API_KEY=ollama
    LLM_BASE_URL:  str   = os.getenv("LLM_BASE_URL",  "https://api.groq.com/openai/v1")
    LLM_API_KEY:   str   = os.getenv("LLM_API_KEY",   "")
    LLM_MODEL:     str   = os.getenv("LLM_MODEL",     "llama-3.3-70b-versatile")
    LLM_MAX_TOKENS: int  = int(os.getenv("LLM_MAX_TOKENS", "4096"))
    LLM_TIMEOUT:   float = float(os.getenv("LLM_TIMEOUT",  "120.0"))
    LLM_STREAM:    bool  = _bool("LLM_STREAM", True)

    def validate(self) -> list:
        """
        Проверяет наличие обязательных файлов и директорий.
        Возвращает список предупреждений (не фатальных проблем).
        """
        warnings = []

        if not self.CLASSIFIER_DIR.exists():
            warnings.append(f"Папка классификатора не найдена: {self.CLASSIFIER_DIR}")
        if not self.LABEL_MAP_PATH.exists():
            warnings.append(f"label_map.json не найден: {self.LABEL_MAP_PATH}")
        if not self.CROSS_ENCODER_DIR.exists():
            warnings.append(
                f"Папка CrossEncoder не найдена: {self.CROSS_ENCODER_DIR} "
                f"— будет использована базовая модель"
            )
        if not self.CHROMA_DIR.exists():
            warnings.append(
                f"Папка Chroma не существует: {self.CHROMA_DIR} — будет создана при первом запуске"
            )

        return warnings

    def __repr__(self) -> str:
        return (
            f"Config(\n"
            f"  ES_HOST={self.ES_HOST!r}\n"
            f"  CHROMA_DIR={self.CHROMA_DIR}\n"
            f"  MODELS_DIR={self.MODELS_DIR}\n"
            f"  CLASSIFIER_DIR={self.CLASSIFIER_DIR}\n"
            f"  CROSS_ENCODER_DIR={self.CROSS_ENCODER_DIR}\n"
            f"  HOST={self.HOST!r}  PORT={self.PORT}\n"
            f")"
        )


# Единственный экземпляр — импортируй его везде
cfg = Config()
