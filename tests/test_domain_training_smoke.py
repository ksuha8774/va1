"""Реальное обучение через API двух областей на маленьких локальных весах."""
import json,os,time,unittest
from unittest.mock import patch
import test_universal_domains as domains
import schema_web_app as server
from active_fixture import install

class DomainTrainingSmokeTests(unittest.TestCase):
    setUp=domains.UniversalDomainsTests.setUp
    tearDown=domains.UniversalDomainsTests.tearDown
    prepare=domains.UniversalDomainsTests.prepare
    def test_classifier_cross_encoder_and_custom_ner_train_without_crossing_domains(self):
        import torch
        from transformers import BertConfig,BertForSequenceClassification,BertForTokenClassification,BertTokenizerFast
        vocabulary=self.root/'vocab.txt'
        vocabulary.write_text('\n'.join(['[PAD]','[UNK]','[CLS]','[SEP]','[MASK]','толстой','булгаков','война','мир','расскажи','найди']),encoding='utf-8')
        tokenizer=BertTokenizerFast(vocab_file=str(vocabulary),do_lower_case=True)
        cases=[('library','classifier','classifier'),('other','AUTHOR','ner'),('library','cross_encoder','cross_encoder')]
        seeds={};models={};before={}
        for domain,task,_ in cases:
            mapping=({0:'BOOK_FIND',1:'BOOK_INFO'} if task=='classifier' else {0:'O',1:'B-AUTHOR',2:'I-AUTHOR'} if task=='AUTHOR' else {0:'score'})
            config=BertConfig(vocab_size=11,hidden_size=16,num_hidden_layers=1,num_attention_heads=2,intermediate_size=24,
                              id2label=mapping,label2id={v:k for k,v in mapping.items()})
            model=BertForTokenClassification(config) if task=='AUTHOR' else BertForSequenceClassification(config)
            path=self.root/'models/domains'/domain/'seed'/task
            model.save_pretrained(path);tokenizer.save_pretrained(path)
            if task=='classifier':(path/'labels.json').write_text(json.dumps({'id2label':mapping}),encoding='utf-8')
            seeds[(domain,task)]=path;models[(domain,task)]=type(model);before[(domain,task)]=model.classifier.weight.detach().clone()
        for domain in ['library','other']:
            path=self.root/'domains'/domain/'schema.py'
            mapping={task:str(seed.relative_to(self.root)).replace('\\','/') for (d,task),seed in seeds.items() if d==domain}
            path.write_text(path.read_text(encoding='utf-8')+'\nCURRENT_MODELS='+repr(mapping)+'\n',encoding='utf-8')
        env={'PYTHONUTF8':'1','HF_HUB_OFFLINE':'1','HF_DATASETS_OFFLINE':'1','HF_HOME':str(self.root/'cache'),
             'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','TEMP':str(self.root),'TMP':str(self.root)}
        outputs=[]
        with patch.dict(os.environ,env):
            for domain,task,kind in cases:
                with self.subTest(domain=domain,task=task):
                    install(self.root,self.root/"domains"/domain,domain)
                    prepared=self.prepare(domain,kind)
                    response=self.client.post('/api/training',json={'domain_id':domain,'task':task,'dataset_id':prepared['id']+':'+task,'source':'current','epochs':1,'device':'cpu'})
                    self.assertEqual(response.status_code,200,response.text);job_id=response.json()['id']
                    deadline=time.monotonic()+150
                    while time.monotonic()<deadline:
                        job=server.selected(domain)[1].status(job_id)
                        if job['status'] in {'done','error'}:break
                        time.sleep(.25)
                    self.assertEqual(job['status'],'done','\n'.join(job['logs']))
                    output=self.root/job['output'];outputs.append(output)
                    self.assertTrue(output.is_relative_to(self.root/'models/domains'/domain))
                    self.assertTrue((output/'config.json').is_file())
                    trained=models[(domain,task)].from_pretrained(output)
                    original=models[(domain,task)].from_pretrained(seeds[(domain,task)])
                    self.assertFalse(torch.equal(before[(domain,task)],trained.classifier.weight.detach()))
                    self.assertTrue(torch.equal(before[(domain,task)],original.classifier.weight.detach()))
                    self.assertEqual(server.selected(domain)[1].current_models()[task],output)
                    other='other' if domain=='library' else 'library'
                    self.assertEqual(self.client.get('/api/training/'+job_id+'?domain_id='+other).status_code,404)
                    if task=='AUTHOR':self.assertEqual(set(trained.config.id2label.values()),{'O','B-AUTHOR','I-AUTHOR'})
                    if task=='cross_encoder':
                        split=json.loads((output/'split.json').read_text(encoding='utf-8'))
                        self.assertFalse(set(split['train_queries']) & set(split['validation_queries']))
        self.assertEqual(len(set(outputs)),3)

if __name__=='__main__':unittest.main()
