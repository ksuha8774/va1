"""Пути к базовым моделям, входящим в поставку."""
from pathlib import Path


BASE = Path(__file__).resolve().parents[1] / "models" / "base"
BUNDLED = {
    "cointegrated/rubert-tiny2",
    "DeepPavlov/rubert-base-cased",
    "knowledgator/gliner-multitask-large-v0.5",
    "BAAI/bge-m3",
}


def local_model(name):
    """Пользовательские пути к дообученным моделям передаются без изменений."""
    if str(name) not in BUNDLED:
        return name
    path = BASE / name
    if not path.is_dir():
        raise FileNotFoundError(f"Нет каталога базовой модели {path.relative_to(BASE.parents[1])}")
    return str(path)
