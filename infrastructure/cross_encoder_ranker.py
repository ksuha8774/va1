# infrastructure/cross_encoder_ranker.py
import logging
from typing import List

from infrastructure.local_models import local_model
from application.interfaces import ICrossEncoderRanker
from infrastructure.storage_schema import (
    CROSS_ENCODER_MODEL_NAME,
    CROSS_ENCODER_THRESHOLD,
)

logger = logging.getLogger(__name__)


class CrossEncoderRanker(ICrossEncoderRanker):
    """
    Stage 2 — ранжирование кандидатов EntityValue через CrossEncoder.

    Архитектура входа:
        [CLS] текст тикета [SEP] кандидат [SEP]

    Модель предсказывает score релевантности для каждой пары.
    Кандидаты с rank_score < CROSS_ENCODER_THRESHOLD отфильтровываются.

    Параметры модели и порог определены в infrastructure/storage_schema.py.
    """

    def __init__(self, model_dir: str = None):
        """
        model_dir — путь к дообученной модели на диске.
        Если None — загружается базовая модель из CROSS_ENCODER_MODEL_NAME.
        Используется для инференса после обучения через train_cross_encoder.py.
        """
        self._model_path = model_dir or CROSS_ENCODER_MODEL_NAME
        self._model = None  # ленивая загрузка

    def _get_model(self):
        """Ленивая загрузка CrossEncoder — не грузим при старте системы."""
        if self._model is None:
            from sentence_transformers.cross_encoder import CrossEncoder
            logger.info(f"Загрузка CrossEncoder {self._model_path}...")
            self._model = CrossEncoder(
                local_model(self._model_path),
                num_labels=1,          # бинарная классификация: подходит / не подходит
                max_length=512,
            )
            logger.info("CrossEncoder загружен.")
        return self._model

    def rank(self, text: str, candidates: List[dict]) -> List[dict]:
        """
        Ранжирует кандидатов по релевантности тексту тикета.

        Для каждого кандидата формирует пару:
            (текст тикета, display_text кандидата)
        CrossEncoder предсказывает score для каждой пары одним батчем.

        Кандидаты с rank_score < CROSS_ENCODER_THRESHOLD отфильтровываются.
        Результат отсортирован по убыванию rank_score.
        """
        if not candidates:
            return []

        model = self._get_model()

        # Формируем пары (запрос, кандидат) для батч-инференса
        pairs = [
            (text, candidate["display_text"])
            for candidate in candidates
        ]

        # CrossEncoder возвращает logits — применяем sigmoid для получения [0..1]
        scores = model.predict(pairs, convert_to_numpy=False)
        if hasattr(scores, "tolist"):
            scores = scores.tolist()

        # Добавляем rank_score к каждому кандидату
        ranked = []
        for candidate, score in zip(candidates, scores):
            rank_score = float(score)
            if rank_score >= CROSS_ENCODER_THRESHOLD:
                ranked.append({**candidate, "rank_score": round(rank_score, 4)})

        ranked.sort(key=lambda c: c["rank_score"], reverse=True)
        return ranked
