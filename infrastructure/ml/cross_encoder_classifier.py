"""Парный классификатор через ITicketClassifier и существующий Transformers."""
import json
from pathlib import Path
from application.interfaces import ITicketClassifier
from infrastructure.ml.input_validation import check_length, token_limit


class CrossEncoderClassifier(ITicketClassifier):
    def __init__(self, model_dir: str, frame_descriptions: dict):
        if not frame_descriptions or any(not value.strip() for value in frame_descriptions.values()):
            raise ValueError("Для Cross-Encoder нужны описания активных категорий")
        self.model_dir = model_dir
        self.frame_descriptions = dict(frame_descriptions)
        self._model = None
        metadata = Path(model_dir) / "config_sentence_transformers.json"
        saved = json.loads(metadata.read_text(encoding="utf-8")) if metadata.exists() else {}
        if not isinstance(saved, dict):
            raise ValueError("Некорректная конфигурация Cross-Encoder")
        activation = saved.get("activation_fn", "torch.nn.modules.activation.Sigmoid")
        if not isinstance(activation, str):
            raise ValueError("Некорректная функция оценки Cross-Encoder")
        self.activation = activation.rsplit(".", 1)[-1]
        if self.activation not in {"Identity", "Sigmoid"}:
            raise ValueError(f"Неподдерживаемая функция оценки: {self.activation}")

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            tokenizer = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(self.model_dir, local_files_only=True)
            if model.config.num_labels != 1:
                raise ValueError("Парный Cross-Encoder должен иметь один выход релевантности")
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model.to(device).eval()
            self.tokenizer, self.device, self._model = tokenizer, device, model

    def score_all(self, text: str):
        return self.score_many([text])[0]

    def score_many(self, texts):
        if not texts:
            return []
        batch_size = max(1, 120 // len(self.frame_descriptions))
        return [row for start in range(0, len(texts), batch_size)
                for row in self._score_batch(texts[start:start + batch_size])]

    def _score_batch(self, texts):
        import torch
        self._load()
        descriptions = list(self.frame_descriptions.values())
        max_length = token_limit(self.tokenizer, self._model.config, 512)
        interactions = [text for text in texts for _ in descriptions]
        inputs = self.tokenizer(interactions, descriptions * len(texts), return_tensors="pt",
                                padding=True, truncation=False, verbose=False)
        check_length(inputs["input_ids"].shape[1], max_length)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            scores = self._model(**inputs).logits[:, 0]
            if self.activation == "Sigmoid":
                scores = torch.sigmoid(scores)
        if not torch.isfinite(scores).all().item():
            raise RuntimeError("Cross-Encoder вернул некорректные оценки")
        return [dict(zip(self.frame_descriptions, row))
                for row in scores.reshape(len(texts), len(descriptions)).cpu().tolist()]

    def classify(self, text: str):
        scores = self.score_all(text)
        name = max(scores, key=scores.get)
        if self.activation == "Sigmoid" and scores[name] == 0:
            return None, 0.0
        return name, scores[name]
