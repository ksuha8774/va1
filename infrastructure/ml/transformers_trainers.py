# infrastructure/ml/transformers_trainers.py
import json
from pathlib import Path
import numpy as np
# Патч для совместимости seqeval с NumPy 2.0
if not hasattr(np, "float_"):
    np.float_ = np.float64
if not hasattr(np, "int_"):
    np.int_ = np.int64
import torch
from typing import List, Dict, Any
from torch.utils.data import Dataset as TorchDataset
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification,
)
from infrastructure.local_models import local_model
from application.interfaces import IModelTrainer, INerTrainer
from application.training_data import bio_types, split_classification, split_ner
from infrastructure.training_inputs import saved_classifier_labels
from infrastructure.training_device import log_training_device, resolve_training_device
from seqeval.metrics import f1_score


class TicketDataset(TorchDataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels    = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


class HuggingFaceClassifierTrainer(IModelTrainer):
    def __init__(self, base_model_name: str = "cointegrated/rubert-tiny2", epochs: int = 10, *, device=None):
        self.base_model_name = base_model_name
        self.epochs = epochs
        self.device = device

    def train(self, texts: List[str], labels: List[str], output_dir: str):
        if len(texts) != len(labels):
            raise ValueError("Количество фраз и классов не совпадает")
        self.train_rows([{"text": text, "class": label} for text, label in zip(texts, labels)],
                        output_dir)

    def train_rows(self, rows, output_dir):
        device = resolve_training_device(self.device)
        label_map = saved_classifier_labels(self.base_model_name)
        train, validation, split = split_classification(
            rows, model_labels=label_map.values() if label_map else None,
        )
        if label_map is None:
            label_map = dict(enumerate(sorted({row["class"] for row in train})))
        label2id = {label: index for index, label in label_map.items()}
        tokenizer = AutoTokenizer.from_pretrained(local_model(self.base_model_name))
        model = AutoModelForSequenceClassification.from_pretrained(
            local_model(self.base_model_name), num_labels=len(label_map), id2label=label_map, label2id=label2id,
        )

        def encode(part):
            encoded = tokenizer([row["text"] for row in part], truncation=True, padding=True, max_length=256)
            return TicketDataset(encoded, [label2id[row["class"]] for row in part])

        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            predictions = np.argmax(logits, axis=-1)
            return {"accuracy": float((predictions == labels).mean())}

        train_dataset, val_dataset = encode(train), encode(validation)
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=False)
        for name, value in (("labels.json", label_map), ("label_map.json", label_map), ("split.json", split)):
            (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=self.epochs,
            per_device_train_batch_size=16,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="accuracy",
            use_cpu=device.type == "cpu",
            fp16=device.type == "cuda",
            report_to="none",
        )

        log_training_device(device, args.device)
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=compute_metrics,
        )

        trainer.train()
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        print(f"[HuggingFaceClassifierTrainer] Готово. fp16={args.fp16}")


class HuggingFaceNerTrainer(INerTrainer):
    def __init__(self, label_list: List[str], base_model_name: str = "DeepPavlov/rubert-base-cased",
                 epochs: int = 3, *, device=None):
        bio_types(label_list)
        self.base_model_name = base_model_name
        self.epochs = epochs
        self.device = device
        self.label_list = label_list
        self.label2id   = {l: i for i, l in enumerate(label_list)}
        self.id2label   = {i: l for i, l in enumerate(label_list)}

    def align_labels(self, word_ids, labels):
        result = []
        previous = None
        for word_id in word_ids:
            if word_id is None:
                result.append(-100)
            else:
                label = labels[word_id]
                if word_id == previous and label.startswith("B-"):
                    label = f"I-{label[2:]}"
                result.append(self.label2id[label])
            previous = word_id
        return result

    def train(self, dataset_records: List[Dict[str, Any]], output_dir: str):
        device = resolve_training_device(self.device)
        train, validation, split = split_ner(dataset_records, self.label_list)
        dataset = DatasetDict({
            name: Dataset.from_list([{"tokens": row["tokens"], "ner_tags": row["labels"]} for row in rows])
            for name, rows in (("train", train), ("test", validation))
        })

        # 3. Токенизация
        tokenizer = AutoTokenizer.from_pretrained(local_model(self.base_model_name))
        model = AutoModelForTokenClassification.from_pretrained(
            local_model(self.base_model_name),
            num_labels=len(self.label_list),
            id2label=self.id2label,
            label2id=self.label2id,
            ignore_mismatched_sizes=True,
        )

        def tokenize_and_align(batch):
            tokenized = tokenizer(
                batch["tokens"],
                truncation=True,
                max_length=128,
                is_split_into_words=True,
            )
            tokenized["labels"] = [self.align_labels(tokenized.word_ids(batch_index=i), labels)
                                   for i, labels in enumerate(batch["ner_tags"])]
            return tokenized

        tokenized_dataset = dataset.map(tokenize_and_align, batched=True)

        # 4. Метрики
        def compute_metrics(eval_preds):
            logits, labels = eval_preds
            predictions = np.argmax(logits, axis=-1)
            true_labels, true_preds = [], []
            for pred_row, label_row in zip(predictions, labels):
                true_labels.append([self.id2label[l] for l in label_row if l != -100])
                true_preds.append([
                    self.id2label[p]
                    for p, l in zip(pred_row, label_row) if l != -100
                ])
            return {"f1": f1_score(true_labels, true_preds)}

        # 5. Обучение
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=False)
        (output / "split.json").write_text(json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8")
        args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=self.epochs,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            learning_rate=2e-5,
            weight_decay=0.01,
            warmup_ratio=0.1,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            save_total_limit=1,           # хранить только 1 чекпоинт
            save_only_model=True,         # не сохранять оптимайзер и шедулер
            use_cpu=device.type == "cpu",
            fp16=device.type == "cuda",
            report_to="none",
        )

        log_training_device(device, args.device)
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=tokenized_dataset["train"],
            eval_dataset=tokenized_dataset["test"],
            data_collator=DataCollatorForTokenClassification(tokenizer),
            compute_metrics=compute_metrics,
        )

        trainer.train()
        trainer.save_model(output_dir)
        tokenizer.save_pretrained(output_dir)
        print(f"[HuggingFaceNerTrainer] Готово. fp16={args.fp16}")
