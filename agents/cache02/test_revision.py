import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from agents.cache01 import run as old
from . import run as new, console, measure

class TestRevision(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup); self.root=Path(self.tmp.name)
        self.j=old.load(old.HERE/'demo_text.json'); self.q=old.load(old.HERE/'queries_text.json')
    def test_console_old_cache(self):
        a=old.execute(self.j,self.q,self.root,[],True,True)
        with patch.object(old,'execute',side_effect=AssertionError('no execute')),patch.object(old,'child',side_effect=AssertionError('no child')),patch.object(old,'prepare',side_effect=AssertionError('no fit')):
            s=console.recover(self.j,self.root,trusted_test=True); b=console.query(s,self.q[0])
        self.assertEqual(b['key'],a['key']); self.assertEqual(b['score'],a['rows'][0]['score']); self.assertEqual(b['training_attempts'],0)
    def test_console_miss(self):
        with self.assertRaisesRegex(FileNotFoundError,'CACHE_MISS'): console.recover(self.j,self.root)
        self.assertEqual(list(self.root.iterdir()),[])
    def test_console_tamper(self):
        a=old.execute(self.j,self.q,self.root,[],True,True); p=self.root/a['key']/'state.json'; obj=old.load(p); obj['state']['b1'][0]+=1; old.save(p,obj)
        with self.assertRaisesRegex(ValueError,'integrity'): console.recover(self.j,self.root,trusted_test=True)
    def test_paired(self):
        a=measure.measure('encoded',1,True); self.assertTrue(a['trials'][0]['identical_predictions']); self.assertEqual(a['trials'][0]['hit_training_attempts'],0)
    def test_diagnosis(self):
        a=new.static_diagnosis('import numpy as np\nimport torch\ndef solve(a,b,c,d):\n    return globals()')
        self.assertEqual([(x['kind'],x['detail']) for x in a],[('import','torch'),('forbidden_name','globals')])
    def test_failed_response_saved(self):
        raw='import numpy as np\ndef solve(train,labels,test,spec):\n    return globals()\n'
        with patch.object(new,'api',side_effect=[{'models':[{'name':'test','digest':'abc'}]},{'done':True,'done_reason':'stop','response':raw}]),patch.object(new.shutil,'which',return_value='/fake/bwrap'):
            a=new.execute(self.j,self.q,self.root/'cache',['test'],evidence_root=self.root/'evidence')
        self.assertEqual(a['status'],'NO_VALID_MODEL'); self.assertEqual(list((self.root/'cache').iterdir()),[])
        e=Path(a['attempts'][0]['evidence']); self.assertEqual((e/'raw.txt').read_text(),raw); self.assertTrue((e/'candidate.py').exists()); self.assertEqual(new.load(e/'result.json')['error'],'forbidden name'); self.assertEqual(new.load(e/'static_diagnosis.json')[0]['detail'],'globals')
    def test_truncated_response_saved(self):
        with patch.object(new,'api',side_effect=[{'models':[{'name':'test','digest':'abc'}]},{'done':True,'done_reason':'length','response':'unfinished'}]),patch.object(new.shutil,'which',return_value='/fake/bwrap'):
            a=new.execute(self.j,self.q,self.root/'cache',['test'],evidence_root=self.root/'evidence')
        e=Path(a['attempts'][0]['evidence']); self.assertEqual((e/'raw.txt').read_text(),'unfinished'); self.assertFalse((e/'candidate.py').exists()); self.assertEqual(a['status'],'NO_VALID_MODEL')
    def test_reference_new_cache(self):
        a=new.execute(self.j,self.q,self.root,[],True,True); s=console.recover(self.j,self.root,version='02',trusted_test=True); self.assertEqual(console.query(s,self.q[0])['score'],a['rows'][0]['score'])
