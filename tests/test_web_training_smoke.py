"""Короткое реальное обучение крошечных тестовых моделей, без скачивания весов."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
READY = all(importlib.util.find_spec(module) is not None
            for module in ["datasets", "accelerate", "sklearn", "seqeval"])


@unittest.skipUnless(READY, "Установите requirements.txt")
class TrainingSmokeTests(unittest.TestCase):
    def test_cli_trains_classifier_and_ner_and_keeps_current_label_order(self):
        import torch
        from transformers import BertConfig, BertForSequenceClassification, BertForTokenClassification, BertTokenizerFast
        (ROOT / ".tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as temporary:
            folder = Path(temporary)
            vocabulary = folder / "vocab.txt"
            vocabulary.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
                                             "нерпа", "омуль", "в", "иркутске", "байкальске"]),encoding="utf-8")
            tokenizer = BertTokenizerFast(vocab_file=str(vocabulary),do_lower_case=True)
            for task in ["classifier", "LOCATION"]:
                with self.subTest(task=task):
                    source = folder / f"source-{task}"
                    output = folder / f"trained-{task}"
                    mapping = {0:"О5",1:"О12",2:"О1"} if task == "classifier" else {0:"O",1:"B-LOCATION",2:"I-LOCATION"}
                    config = BertConfig(vocab_size=10,hidden_size=16,num_hidden_layers=1,num_attention_heads=2,
                                        intermediate_size=24,id2label=mapping,label2id={v:k for k,v in mapping.items()})
                    model = (BertForSequenceClassification(config) if task == "classifier" else BertForTokenClassification(config))
                    before = model.classifier.weight.detach().clone()
                    model.save_pretrained(source)
                    tokenizer.save_pretrained(source)
                    if task == "classifier":
                        (source / "labels.json").write_text(json.dumps({"id2label":mapping}),encoding="utf-8")
                        rows = [{"text":f"{'нерпа в иркутске' if i % 2 else 'омуль в байкальске'} {i}",
                                 "class":"О5" if i % 2 else "О12"} for i in range(20)]
                    else:
                        rows = [{"text":f"нерпа в иркутске {i}", "tokens":["нерпа","в","иркутске",str(i)],
                                 "labels":["O","O","B-LOCATION","O"]} for i in range(20)]
                    dataset = folder / f"dataset-{task}.json"
                    dataset.write_text(json.dumps(rows,ensure_ascii=False),encoding="utf-8")
                    input_arguments = ["--dataset",str(dataset)]
                    if task == "LOCATION":
                        # Проверяем новый путь: информационная модель → BIO → реальное обучение.
                        from framework_domain.entity_types import Entity, Category, Frame, SlotDescription
                        from framework_domain.training_model import InformationModel
                        from framework_domain.bio_conversion import from_bio
                        from infrastructure.data.information_model_repository import JsonInformationModelRepository
                        entity = Entity("LOCATION")
                        frame = Frame([SlotDescription(entity)],Category("О5"))
                        frame.category.training_phrases = [from_bio(row,{"LOCATION":entity}) for row in rows]
                        model_path = folder / "information_model.json"
                        JsonInformationModelRepository(model_path).save(InformationModel([frame],{"LOCATION":entity}))
                        input_arguments = ["--information-model",str(model_path)]
                    env = {**os.environ,"PYTHONUTF8":"1","HF_HUB_OFFLINE":"1","HF_DATASETS_OFFLINE":"1",
                           "HF_HOME":str(folder / "cache"),"TEMP":str(folder),"TMP":str(folder),"OMP_NUM_THREADS":"2"}
                    result = subprocess.run([sys.executable,"-B",str(ROOT / "scripts" / "train_from_web.py"),
                                             "--task",task,*input_arguments,"--output",str(output),
                                             "--epochs","1","--base-model",str(source)],
                                            cwd=ROOT,env=env,capture_output=True,text=True,encoding="utf-8",timeout=90)
                    self.assertEqual(result.returncode,0,result.stdout + result.stderr)
                    saved = json.loads((output / "config.json").read_text(encoding="utf-8"))
                    self.assertEqual(saved["id2label"],{str(k):v for k,v in mapping.items()})
                    trained = type(model).from_pretrained(output)
                    self.assertFalse(torch.equal(before,trained.classifier.weight.detach()))
                    original = type(model).from_pretrained(source)
                    self.assertTrue(torch.equal(before,original.classifier.weight.detach()))
                    checkpoint = next(output.glob("checkpoint-*/trainer_state.json"))
                    trainer_state = json.loads(checkpoint.read_text(encoding="utf-8"))
                    self.assertEqual(trainer_state["epoch"],1.0)


if __name__ == "__main__":
    unittest.main()
