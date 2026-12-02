import unittest,json
import numpy as np
from numpy_nn.robust_v41 import CharFeatures,accept,calibrate,selective_metrics,signals
from tasks.robust_evaluation import ROOT,TASKS,load_data,validate_challenge

class TestRobustV41(unittest.TestCase):
    def test_challenge_integrity(self):
        spec=json.loads((ROOT/'datasets/robust/challenge_v41.json').read_text())
        for task in TASKS: self.assertTrue(validate_challenge(task,load_data(task,ROOT/'datasets/advanced')[0],spec[task],TASKS[task][1]))
    def test_char_features(self):
        f=CharFeatures('completion').fit(['c?sa','p?lo']); vocab=f.vocabulary.copy(); X=f.transform(['m?sa']); self.assertEqual(X.shape[0],1); self.assertEqual(vocab,f.vocabulary); self.assertTrue(np.isfinite(X).all())
    def test_accept(self):
        s=np.array([[.95,.9,.8,.5],[.99,.9,.1,1],[.7,.2,.8,.5]])
        np.testing.assert_array_equal(accept(s,(.65,.1,.5,.25)),[True,False,True])
    def test_calibration(self):
        s=np.tile([.9,.8,.8,.8],(5,1)); y=np.zeros(5,int); neg=np.array([[.99,.98,.05,.1]])
        t=calibrate(s,y,y,neg); self.assertTrue(accept(s,t).all()); self.assertFalse(accept(neg,t).any())
        t=calibrate(s,y,y,s); self.assertFalse(accept(s,t).any())
    def test_zero_coverage(self):
        p=np.array([[.9,.1],[.1,.9]]); s=np.array([[.9,.8,1,1]]*2); neg=s[:1]; m=selective_metrics(p,np.array([0,1]),s,neg,(1.01,0,0,0)); self.assertIsNone(m['selective_accuracy']); self.assertEqual(m['coverage'],0)
    def test_lexical_signal(self):
        p=np.array([[.9,.1]]); X=np.array([[1.,0.]]); s=signals(p,X,X,['la mesa'],['la memoria'],'text'); self.assertEqual(s[0,3],0.)
