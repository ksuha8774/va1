"""Реальное короткое обучение маленького Cross-Encoder офлайн и совместимость с инференсом."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT=Path(__file__).resolve().parents[1]


class CrossEncoderTrainingSmokeTests(unittest.TestCase):
    def test_related_typos_stay_in_one_split(self):
        from infrastructure.ml.cross_encoder_trainer import split_pairs

        rows=[]
        for code in ('ONE','TWO','THREE','FOUR','FIVE'):
            for variant in ('a','b'):
                query=f'{code.lower()}_{variant}'
                rows.extend([
                    {'query':query,'candidate':code,'label':1,'group_id':code},
                    {'query':query,'candidate':'WRONG','label':0,'group_id':code},
                ])
        train,validation,train_groups,validation_groups=split_pairs(rows)
        self.assertFalse(set(train_groups)&set(validation_groups))
        self.assertEqual({row['group_id'] for row in train},set(train_groups))
        self.assertEqual({row['group_id'] for row in validation},set(validation_groups))

        train, validation, train_groups, validation_groups = split_pairs(rows, ['ONE', 'FIVE'])
        self.assertEqual(validation_groups, ['ONE', 'FIVE'])
        self.assertEqual(set(train_groups), {'TWO', 'THREE', 'FOUR'})
        self.assertEqual({row['query'] for row in validation}, {'one_a', 'one_b', 'five_a', 'five_b'})
        self.assertTrue(all(row['group_id'] in train_groups for row in train))
        with self.assertRaisesRegex(ValueError, 'подмножеством'):
            split_pairs(rows, ['unknown'])

    def test_training_preserves_base_and_saves_compatible_single_score_model(self):
        import torch
        from transformers import BertConfig,BertForSequenceClassification,BertTokenizerFast
        (ROOT/'.tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/'.tmp') as temporary:
            folder=Path(temporary)
            vocabulary=folder/'vocab.txt'
            vocabulary.write_text('\n'.join(['[PAD]','[UNK]','[CLS]','[SEP]','[MASK]',
                                              'нерпа','омуль','описание','место','где','расскажи']),encoding='utf-8')
            tokenizer=BertTokenizerFast(vocab_file=str(vocabulary),do_lower_case=True)
            config=BertConfig(vocab_size=11,hidden_size=16,num_hidden_layers=1,
                              num_attention_heads=2,intermediate_size=24,num_labels=1)
            model=BertForSequenceClassification(config)
            before=model.classifier.weight.detach().clone()
            source=folder/'source';model.save_pretrained(source);tokenizer.save_pretrained(source)
            rows=[]
            for index in range(20):
                category='О1' if index%2 else 'О5'
                query=('расскажи нерпа' if index%2 else 'где омуль')+f' {index}'
                for candidate_category,description in [('О1','описание'),('О5','место')]:
                    rows.append({'query':query,'candidate':description,'category':category,
                                 'candidate_category':candidate_category,'label':int(category==candidate_category)})
            dataset=folder/'pairs.json';dataset.write_text(json.dumps(rows,ensure_ascii=False),encoding='utf-8')
            output=folder/'trained'
            env={**os.environ,'PYTHONUTF8':'1','HF_HUB_OFFLINE':'1','HF_DATASETS_OFFLINE':'1',
                 'HF_HOME':str(folder/'cache'),'TEMP':str(folder),'TMP':str(folder),'OMP_NUM_THREADS':'2'}
            result=subprocess.run([sys.executable,'-B',str(ROOT/'scripts/train_cross_encoder.py'),
                '--dataset',str(dataset),'--base-model',str(source),'--output',str(output),'--epochs','1'],
                cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8',timeout=120)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            trained=BertForSequenceClassification.from_pretrained(output)
            original=BertForSequenceClassification.from_pretrained(source)
            self.assertFalse(torch.equal(trained.classifier.weight.detach(),before))
            self.assertTrue(torch.equal(original.classifier.weight.detach(),before))
            split=json.loads((output/'split.json').read_text(encoding='utf-8'))
            self.assertFalse(set(split['train_queries'])&set(split['validation_queries']))
            self.assertEqual(split['train_pairs']+split['validation_pairs'],40)
            self.assertEqual(trained.config.num_labels,1)
            from infrastructure.ml.cross_encoder_classifier import CrossEncoderClassifier
            classifier=CrossEncoderClassifier(str(output),{'О1':'описание','О5':'место'})
            scores=classifier.score_all('расскажи нерпа')
            self.assertEqual(set(scores),{'О1','О5'})
            self.assertTrue(all(0<=score<=1 for score in scores.values()))


if __name__=='__main__':unittest.main()
