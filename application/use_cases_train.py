# application/use_cases_train.py
from typing import List, Dict, Any
from application.interfaces import (
    IClassificationDatasetRepository,
    INerDatasetRepository,
    IModelTrainer,
    INerTrainer,
)


class TrainClassifierUseCase:
    """Обучение классификатора тикетов."""

    def __init__(self, repository: IClassificationDatasetRepository, trainer: IModelTrainer):
        self.repository = repository
        self.trainer    = trainer

    def execute(self, output_dir: str):
        texts, labels = self.repository.load_data()
        print(f"[TrainClassifierUseCase] Записей: {len(texts)}, классов: {len(set(labels))}")
        self.trainer.train(texts=texts, labels=labels, output_dir=output_dir)
        print(f"[TrainClassifierUseCase] Модель сохранена в {output_dir}")


class TrainNerUseCase:
    """Обучение NER-модели (универсальной или специфичной)."""

    def __init__(self, trainer: INerTrainer, repository: INerDatasetRepository = None):
        self.trainer    = trainer
        self.repository = repository

    def execute(self, output_dir: str, dataset: List[Dict[str, Any]] = None):
        if dataset is None:
            if self.repository is None:
                raise ValueError("Нужен либо dataset, либо repository")
            dataset = self.repository.load_data()

        print(f"[TrainNerUseCase] Записей для обучения: {len(dataset)}")
        self.trainer.train(dataset_records=dataset, output_dir=output_dir)
        print(f"[TrainNerUseCase] Модель сохранена в {output_dir}")
