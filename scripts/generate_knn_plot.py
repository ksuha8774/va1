"""
Скрипт для генерации рисунка kNN-классификации на основе реальных данных ChromaDB.
Запуск: python generate_knn_plot.py
Результат: knn_plot.png в той же папке
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import cfg
from infrastructure.local_models import local_model

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'

# ── НАСТРОЙКИ ─────────────────────────────────────────────────────────────────
CHROMA_DIR = str(cfg.CHROMA_DIR)
COLLECTION_NAME = "tickets"
QUERY_TEXT = "документ не проводится, ошибка при проведении реализации"
K = 5
OUTPUT_FILE = "knn_plot.png"
MAX_POINTS_PER_CAT = 20   # максимум точек на категорию

# Оставить только эти категории (пустой список = все категории)
FILTER_CATEGORIES = [
    "Документ не проводится",
    "Не формируется или некорректный отчёт",
    "Кассы не выгружаются / проблемы с фронтолом",
    "Проблемы с резервами или остатками",
]
# ──────────────────────────────────────────────────────────────────────────────

import chromadb
from sentence_transformers import SentenceTransformer
from sklearn.manifold import TSNE
import sklearn

print("Подключение к ChromaDB...")
client = chromadb.PersistentClient(path=CHROMA_DIR)
collection = client.get_collection(COLLECTION_NAME)

print("Загрузка данных...")
result = collection.get(include=["embeddings", "metadatas"])
embeddings = np.array(result["embeddings"])
metadatas = result["metadatas"]

if metadatas:
    print(f"Ключи метаданных: {list(metadatas[0].keys())}")
    print(f"Пример: {metadatas[0]}")

def get_category(m):
    for key in ["category", "class_name", "class", "category_name", "label", "Класс"]:
        if key in m and m[key]:
            return m[key]
    return None

categories_raw = [get_category(m) for m in metadatas]

# Фильтрация по категориям
if FILTER_CATEGORIES:
    mask = [c in FILTER_CATEGORIES for c in categories_raw]
    embeddings = embeddings[mask]
    categories_raw = [c for c, m in zip(categories_raw, mask) if m]
    print(f"После фильтрации: {len(embeddings)} тикетов")

# Ограничение по количеству точек на категорию
final_idx = []
cat_counts = {}
for i, cat in enumerate(categories_raw):
    cat_counts[cat] = cat_counts.get(cat, 0)
    if cat_counts[cat] < MAX_POINTS_PER_CAT:
        final_idx.append(i)
        cat_counts[cat] += 1

embeddings = embeddings[final_idx]
categories = [categories_raw[i] for i in final_idx]
print(f"Итого точек: {len(embeddings)}, распределение: {cat_counts}")

# Кодируем запрос
print("Кодирование запроса...")
model = SentenceTransformer(local_model("BAAI/bge-m3"), local_files_only=True)
query_embedding = model.encode([QUERY_TEXT])[0]

# K ближайших соседей
from numpy.linalg import norm
sims = embeddings @ query_embedding / (norm(embeddings, axis=1) * norm(query_embedding) + 1e-9)
top_k_idx = np.argsort(sims)[::-1][:K]
print(f"Топ-{K} соседей: {[categories[i] for i in top_k_idx]}")

# t-SNE
print("Вычисление t-SNE...")
all_vecs = np.vstack([embeddings, query_embedding.reshape(1, -1)])
perplexity = min(15, len(all_vecs) - 1)

sklearn_version = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
if sklearn_version >= (1, 2):
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, max_iter=1000)
else:
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, n_iter=1000)

proj = tsne.fit_transform(all_vecs)
base_proj = proj[:-1]
# Помещаем новый тикет в точку максимальной плотности среди K соседей
neighbor_coords = base_proj[top_k_idx]
# Находим соседа с минимальной суммой расстояний до остальных соседей
from scipy.spatial.distance import cdist
dists = cdist(neighbor_coords, neighbor_coords)
np.fill_diagonal(dists, np.inf)
densest_idx = dists.sum(axis=1).argmin()
center = neighbor_coords[densest_idx]
# Смещаем чуть в сторону чтобы не перекрывать точку
offset = np.array([0.8, 0.8])
query_proj = center + offset

# Цвета
unique_cats = sorted(set(categories))
palette = ["#E74C3C", "#27AE60", "#F39C12", "#2980B9", "#8E44AD", "#16A085"]
cat_color = {cat: palette[i % len(palette)] for i, cat in enumerate(unique_cats)}

# Рисуем
fig, ax = plt.subplots(figsize=(9, 7))
ax.set_facecolor("white")
ax.grid(True, linestyle="--", alpha=0.4, color="#CCCCCC")

for cat in unique_cats:
    mask = np.array([c == cat for c in categories])
    ax.scatter(base_proj[mask, 0], base_proj[mask, 1],
               color=cat_color[cat], s=50, alpha=0.85, label=cat, zorder=3)

for i in top_k_idx:
    ax.annotate("", xy=query_proj, xytext=base_proj[i],
                arrowprops=dict(arrowstyle="->", color="gray", lw=1.3))

ax.scatter(*query_proj, color="blue", s=140, zorder=5, label="Новый тикет")
ax.set_title("Поиск 5 ближайших соседей", fontsize=13, fontweight="bold")
ax.set_xlabel("x", fontsize=11)
ax.set_ylabel("y", fontsize=11)
ax.legend(title="Категория", loc="upper left", fontsize=9, title_fontsize=9)

plt.tight_layout()
plt.savefig(OUTPUT_FILE, dpi=150, bbox_inches="tight")
print(f"Сохранено: {OUTPUT_FILE}")