import copy
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from benchmark.cases_v6 import all_cases
from benchmark.evaluator_v6 import static_check, validate, evaluate, HERE, run_child
from benchmark.reference_v6 import solve

class TestEvaluatorV6(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases=all_cases(); cls.case=cls.cases[0]
        c=cls.case
        cls.result=solve(c['train'],c['labels'],c['test'],{k:c[k] for k in ('kind','representation','classes','seed')})

    def test_class_counts_and_representations(self):
        self.assertEqual({c['classes'] for c in self.cases},{2,3,4})
        self.assertEqual({c['representation'] for c in self.cases},{'incidence','bow','tfidf','onehot'})
        for c in self.cases:
            self.assertFalse({str(x) for x in c['train']} & {str(x) for x in c['test']})

    def test_syntax(self):
        with self.assertRaises(SyntaxError): static_check('def solve(')

    def test_missing_contract(self):
        with self.assertRaises(ValueError): static_check('import numpy as np')

    def test_forbidden_imports(self):
        for lib in ('torch','tensorflow','sklearn','os','subprocess'):
            with self.assertRaises(ValueError): static_check(f'import {lib}\ndef solve(a,b,c,d): pass')

    def test_forbidden_open(self):
        with self.assertRaises(ValueError): static_check('def solve(a,b,c,d): return open("x")')

    def test_bad_shape(self):
        r=copy.deepcopy(self.result); r['test_proba']=r['test_proba'][:,:1]
        with self.assertRaisesRegex(ValueError,'shape'): validate(self.case,r)

    def test_nonfinite(self):
        r=copy.deepcopy(self.result); r['loss_history'][0]=float('nan')
        with self.assertRaisesRegex(ValueError,'loss history'): validate(self.case,r)

    def test_bad_probabilities(self):
        r=copy.deepcopy(self.result); r['test_proba'][0]=[.8,.8]
        with self.assertRaisesRegex(ValueError,'probabilities'): validate(self.case,r)

    def test_loss_not_decreasing(self):
        r=copy.deepcopy(self.result); r['loss_history']=[0,1]
        with self.assertRaisesRegex(ValueError,'did not decrease'): validate(self.case,r)

    def test_inconsistent_loss(self):
        r=copy.deepcopy(self.result); r['loss_history'][-1]=.3
        with self.assertRaisesRegex(ValueError,'inconsistent'): validate(self.case,r)

    def test_wrong_predictions(self):
        r=copy.deepcopy(self.result); r['test_proba']=r['test_proba'][:,::-1]
        with self.assertRaisesRegex(ValueError,'accuracy below'): validate(self.case,r)

    def test_fail_closed(self):
        with patch('benchmark.evaluator_v6.shutil.which',return_value=None):
            with self.assertRaisesRegex(RuntimeError,'refused'): run_child(HERE/'reference_v6.py',self.case)

    def test_trusted_end_to_end(self):
        for c in self.cases:
            r=evaluate(HERE/'reference_v6.py',c,trusted=True)
            self.assertTrue(r['passed'],r)

    def test_reproducibility_rejection(self):
        a=copy.deepcopy(self.result); b=copy.deepcopy(a); b['loss_history'][0]+=.1
        with patch('benchmark.evaluator_v6.run_child',side_effect=[a,b]):
            r=evaluate(HERE/'reference_v6.py',self.case,trusted=True)
        self.assertFalse(r['passed']); self.assertIn('not reproducible',r['error'])
