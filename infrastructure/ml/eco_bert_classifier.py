"""Совместимость старых скриптов. Реализация находится в общем адаптере."""
from infrastructure.ml.transformers_adapters import HuggingFaceClassifier


class EcoBertClassifier(HuggingFaceClassifier):
    def __init__(self, model_dir, allowed_labels=None):
        super().__init__(model_dir=model_dir, allowed_labels=allowed_labels)
