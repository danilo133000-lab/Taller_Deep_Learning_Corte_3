import copy, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from . import run as r

class TestAgent(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name); self.j=r.load(r.HERE/'demo_text.json'); self.q=r.load(r.HERE/'queries_text.json')
    def demo(self,j=None,q=None): return r.execute(j or self.j,q or self.q,self.root,[],reference=True,trusted_test=True)
    def test_cache_no_execution(self):
        a=self.demo(); self.assertEqual(a['status'],'OK'); self.assertFalse(a['cache_hit']); self.assertEqual(a['training_attempts'],1)
        with patch.object(r,'child',side_effect=AssertionError('no worker')),patch.object(r,'generation',side_effect=AssertionError('no LLM')),patch.object(r,'prepare',side_effect=AssertionError('no vectorizer fit')):
            b=self.demo(); c=self.demo(q=['enchufe corriente'])
        self.assertTrue(b['cache_hit']); self.assertEqual(a['rows'],b['rows']); self.assertEqual(b['training_attempts'],0); self.assertEqual(c['key'],a['key']); self.assertEqual(b['rows'][-1]['decision'],'ABSTENCION')
    def test_changed_job(self):
        a=self.demo(); j=copy.deepcopy(self.j); j['seed']=43; b=self.demo(j); self.assertNotEqual(a['key'],b['key']); self.assertFalse(b['cache_hit'])
    def test_tamper(self):
        a=self.demo(); f=self.root/a['key']/'state.json'; x=r.load(f); x['state']['b1'][0]+=1; r.save(f,x)
        with self.assertRaisesRegex(ValueError,'integrity'): self.demo()
    def test_encoded(self):
        a=self.demo(r.load(r.HERE/'demo_encoded.json'),r.load(r.HERE/'queries_encoded.json')); self.assertEqual(a['status'],'OK'); self.assertEqual(a['validation']['accuracy'],1)
    def test_overlap(self):
        self.j['validation'][0]=self.j['train'][0]
        with self.assertRaisesRegex(ValueError,'overlap'): self.demo()
    def test_generated_fail_closed(self):
        with patch.object(r.shutil,'which',return_value=None),patch.object(r,'generation',side_effect=AssertionError('no LLM')):
            with self.assertRaisesRegex(RuntimeError,'bubblewrap'): r.execute(self.j,self.q,self.root,['qwen2.5-coder:1.5b'])
    def test_no_silent_fallback(self):
        with patch.object(r.shutil,'which',return_value='/fake/bwrap'),patch.object(r,'generation',side_effect=ValueError('bad code')):
            a=r.execute(self.j,self.q,self.root,['qwen2.5-coder:1.5b','deepseek-coder:1.3b'])
        self.assertEqual(a['status'],'NO_VALID_MODEL'); self.assertEqual(a['generation_calls'],2); self.assertEqual(list(self.root.iterdir()),[])
    def test_selection(self):
        f=r.prepare(self.j); state,metrics=r.validate_state(self.j,f,(r.HERE/'reference.py').read_text(),True)
        with patch.object(r.shutil,'which',return_value='/fake/bwrap'),patch.object(r,'generation',side_effect=[('x',{'tag':'a'}),('y',{'tag':'b'})]),patch.object(r,'validate_state',side_effect=[(state,dict(metrics,accuracy=.9)),(state,metrics)]):
            a=r.execute(self.j,self.q,self.root,['a','b'])
        self.assertEqual(a['selected_model'],'b')
    def test_wrong_state_rejected(self):
        j=self.j; f=r.prepare(j); spec={k:j[k] for k in ('hidden','epochs','lr','seed')}; spec['classes']=len(j['classes']); payload=dict(train=r.features(j['train'],f).tolist(),labels=j['labels'],test=r.features(j['validation'],f).tolist(),spec=spec)
        a=r.child((r.HERE/'reference.py').read_text(),payload,True); a['state']['b2'][0]+=3
        with patch.object(r,'child',return_value=a):
            with self.assertRaisesRegex(ValueError,'mismatch'): r.validate_state(j,f,'unused')
