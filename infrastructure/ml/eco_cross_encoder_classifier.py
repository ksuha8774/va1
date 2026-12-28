"""Совместимость старых скриптов с общим адаптером Cross-Encoder."""
from infrastructure.ml.cross_encoder_classifier import CrossEncoderClassifier


class EcoCrossEncoderClassifier(CrossEncoderClassifier):
    pass
