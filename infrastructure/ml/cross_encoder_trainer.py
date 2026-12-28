"""Обучение парного Cross-Encoder через тот же Transformers Trainer, что используется в проекте."""
from collections import Counter
import json
import math
from pathlib import Path

from infrastructure.local_models import local_model
from application.prepare_classification import PrepareFrameClassificationUseCase
from application.training_data import training_phrase_key, validation_groups as covered_validation_groups


def split_pairs(records, validation_groups=None, *, categories=None, negative_category=None):
    """Все пары одной фразы целиком остаются в train либо validation."""
    from sklearn.model_selection import train_test_split
    if not isinstance(records, list) or not records:
        raise ValueError("Для Cross-Encoder нужен непустой список пар")
    groups, pair_labels, query_groups, legacy_keys = {}, {}, {}, {}
    for index,row in enumerate(records,1):
        if not isinstance(row,dict) or any(not isinstance(row.get(key),str) or not row[key].strip()
                                           for key in ['query','candidate']) or row.get('label') not in (0,1):
            raise ValueError(f'Пара {index}: нужны непустые query, candidate и label 0/1')
        for field in ("category", "candidate_category"):
            label = row.get(field)
            if label is not None and not isinstance(label, str):
                raise ValueError(f"Пара {index}: {field} должен быть названием категории")
            if field == "category" and negative_category is not None and label == negative_category:
                if row["label"] != 0:
                    raise ValueError(f"Пара {index}: фоновая категория допускает только отрицательные пары")
                continue
            if label is not None and categories is not None and label not in categories:
                raise ValueError(f"Пара {index}: категория {label!r} отсутствует в активной схеме")
        query=training_phrase_key(row['query'])
        candidate=training_phrase_key(row['candidate'])
        group=row.get('group_id',query)
        if not isinstance(group,str) or not group.strip():
            raise ValueError(f'Пара {index}: group_id должен быть непустой строкой')
        if query in query_groups and query_groups[query]!=group:
            raise ValueError('Одна фраза не может относиться к разным группам разбиения')
        query_groups[query]=group
        if 'group_id' not in row:
            legacy_keys[PrepareFrameClassificationUseCase.phrase_key(row['query'])] = group
        key=(query,candidate)
        if key in pair_labels and pair_labels[key]!=row['label']:
            raise ValueError('Одна пара имеет противоречащие метки')
        pair_labels[key]=row['label']
        groups.setdefault(group,[]).append(row)
    if len(groups)<2:
        raise ValueError('Нужны хотя бы две разные фразы для обучения и проверки')
    queries=list(groups)
    if validation_groups is None:
        labels=[groups[query][0].get('category') or '' for query in queries]
        counts=Counter(labels)
        test_count=max(1,math.ceil(len(queries)*.2))
        stratify=labels if min(counts.values())>=2 and test_count>=len(counts) and len(queries)-test_count>=len(counts) else None
        train_queries,val_queries=train_test_split(queries,test_size=test_count,random_state=42,stratify=stratify)
        coverage = {
            key: {f"label:{int(row['label'])}" for row in rows}
                 | {f"category:{row['category']}" for row in rows if row.get('category')}
            for key, rows in groups.items()
        }
        category_counts = Counter(target for targets in coverage.values() for target in targets)
        expected = {target for target, count in category_counts.items() if count >= 2}
        if (not category_counts.keys() <= set().union(*(coverage[key] for key in train_queries))
                or not expected <= set().union(*(coverage[key] for key in val_queries))):
            heldout = covered_validation_groups(coverage, require_all=False)
            train_queries = [key for key in queries if key not in heldout]
            val_queries = [key for key in queries if key in heldout]
    else:
        if not isinstance(validation_groups, list) or not all(isinstance(group, str) for group in validation_groups):
            raise ValueError('Проверочные группы должны быть списком строк')
        validation_groups = [group if group in groups else legacy_keys.get(group, group)
                             for group in validation_groups]
        heldout = set(validation_groups)
        if not heldout or not heldout < groups.keys() or len(heldout) != len(validation_groups):
            raise ValueError('Фиксированные проверочные группы должны быть уникальным подмножеством датасета')
        val_queries = validation_groups
        train_queries = [group for group in queries if group not in heldout]
    train=[row for query in train_queries for row in groups[query]]
    validation=[row for query in val_queries for row in groups[query]]
    if {row['label'] for row in train}!={0,1} or {row['label'] for row in validation}!={0,1}:
        raise ValueError('В обучении и проверке нужны положительные и отрицательные пары')
    return train,validation,train_queries,val_queries


def train_cross_encoder(records,base_model,output_dir,epochs,validation_groups=None,*,device=None):
    import numpy as np
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification,Trainer,TrainingArguments
    from infrastructure.ml.transformers_trainers import TicketDataset
    from infrastructure.training_device import log_training_device, resolve_training_device

    device=resolve_training_device(device)
    train,validation,train_queries,val_queries=split_pairs(records, validation_groups)
    output=Path(output_dir)
    if output.exists():
        raise ValueError('Папка новой модели уже существует; выберите новую папку')
    base_model = local_model(base_model)
    tokenizer=AutoTokenizer.from_pretrained(base_model)
    model=AutoModelForSequenceClassification.from_pretrained(base_model,num_labels=1)
    def dataset(rows):
        encodings=tokenizer([row['query'] for row in rows],[row['candidate'] for row in rows],
                            truncation=True,padding=True,max_length=256)
        return TicketDataset(encodings,[float(row['label']) for row in rows])
    positives=sum(row['label']==1 for row in train)
    positive_weight=(len(train)-positives)/positives
    def loss(outputs,labels,num_items_in_batch=None):
        logits=outputs.logits.reshape(-1)
        weight=logits.new_tensor(positive_weight)
        return torch.nn.functional.binary_cross_entropy_with_logits(logits,labels.float().reshape(-1),pos_weight=weight)
    def metrics(prediction):
        logits,labels=prediction
        predicted=np.asarray(logits).reshape(-1)>=0
        truth=np.asarray(labels).reshape(-1)>=.5
        tp=int(np.sum(predicted & truth));fp=int(np.sum(predicted & ~truth));fn=int(np.sum(~predicted & truth))
        return {'accuracy':float(np.mean(predicted==truth)),
                'precision':tp/max(1,tp+fp),'recall':tp/max(1,tp+fn)}
    output.mkdir(parents=True)
    grouped_by_source=any(row.get('group_id') is not None for row in records)
    (output/'split.json').write_text(json.dumps({'seed':42,'grouped_by_query':not grouped_by_source,
        'fixed_validation_groups': validation_groups is not None,
        'grouped_by':'group_id' if grouped_by_source else 'query',
        'train_queries':train_queries,'validation_queries':val_queries,
        'train_pairs':len(train),'validation_pairs':len(validation)},ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Cross-Encoder: {len(train)} обучающих пар, {len(validation)} проверочных. Фразы не пересекаются.',flush=True)
    args=TrainingArguments(output_dir=str(output),num_train_epochs=epochs,learning_rate=2e-5,
        per_device_train_batch_size=16,per_device_eval_batch_size=16,
        eval_strategy='epoch',save_strategy='epoch',load_best_model_at_end=True,
        metric_for_best_model='eval_loss',greater_is_better=False,save_total_limit=2,
        report_to='none',use_cpu=device.type=='cpu',fp16=device.type=='cuda',seed=42)
    log_training_device(device,args.device)
    trainer=Trainer(model=model,args=args,train_dataset=dataset(train),eval_dataset=dataset(validation),
                    compute_loss_func=loss,compute_metrics=metrics)
    trainer.train()
    model.config.sbert_ce_default_activation_function='torch.nn.modules.activation.Sigmoid'
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    (output/'config_sentence_transformers.json').write_text(json.dumps(
        {'activation_fn':'torch.nn.modules.activation.Sigmoid','pair_order':['query','candidate']},indent=2),encoding='utf-8')
    result=trainer.evaluate()
    (output/'training_metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(f'Cross-Encoder сохранён: {output}',flush=True)
    return result
