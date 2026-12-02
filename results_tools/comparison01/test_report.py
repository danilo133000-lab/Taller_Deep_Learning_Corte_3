import ast
import json
import tempfile
import unittest
from pathlib import Path
from results_tools.comparison01 import report as r

ROOT=Path(__file__).resolve().parents[2]

def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(obj))

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.path=self.root/'results/benchmark/frozen01/run1'; self.tag='qwen2.5-coder:1.5b'
        src=(ROOT/'benchmark/frozen01/run.py').read_text()
        contract=next(ast.literal_eval(n.value) for n in ast.parse(src).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CONTRACT' for t in n.targets))
        tasks=r.read(ROOT/'benchmark/heldout02/tasks.json'); rows=[]
        for t in tasks:
            for i,seed in enumerate(r.SEEDS):
                folder=self.path/t['id']/str(seed); passed=i<2
                row=dict(task=t['id'],seed=seed,status='scored',passed=passed,static_ok=True,cases=[{'passed':passed},{'passed':passed}],generation_wall_seconds=10,validation_seconds=.2,generation_memory={'peak_system_ram_used_mib':2000},done_reason='stop')
                save(folder/'result.json',row); rows.append(row)
                save(folder/'request.json',dict(model=self.tag,options=dict(r.OPTIONS,seed=seed),keep_alive=0,stream=False,prompt=t['instruction']+contract))
        save(self.path/'manifest.json',dict(model_tag=self.tag,model={'digest':'test-only'},protocol_id=r.PROTOCOL,task_ids=r.TASKS,full_suite=True,**r.HASHES,reserve={'sha256':r.RESERVE,'problems':[]},options=r.OPTIONS,seeds=r.SEEDS,allowed_imports=['collections','math','numpy','re'],sandbox_reference={'passed':True},ollama={'version':'test-only'}))
        save(self.path/'summary.json',r.aggregate(rows))
    def test_valid(self):
        result=r.validate_run(self.path,self.tag)
        for k,v in zip((1,2,3),(.4,.7,.9)): self.assertAlmostEqual(result['summary']['pass_at_k'][f'pass@{k}'],v)
    def test_pending(self):
        self.assertIsNone(r.find_run(self.path.parent,'absent')['summary'])
    def test_missing_sample(self):
        (self.path/'BF001/31001/result.json').unlink()
        with self.assertRaises(ValueError): r.validate_run(self.path,self.tag)
    def test_changed_summary(self):
        p=self.path/'summary.json'; s=r.read(p); s['syntax_and_policy_pass']=19; save(p,s)
        with self.assertRaises(ValueError): r.validate_run(self.path,self.tag)
    def test_changed_manifest(self):
        p=self.path/'manifest.json'; m=r.read(p); m['protocol_sha256']='different'; save(p,m)
        with self.assertRaises(ValueError): r.validate_run(self.path,self.tag)
    def test_changed_prompt(self):
        p=self.path/'BF001/31001/request.json'; q=r.read(p); q['prompt']+='x'; save(p,q)
        with self.assertRaises(ValueError): r.validate_run(self.path,self.tag)
    def test_cache(self):
        p=self.root/'cache.json'; trials=[dict(trial=i+1,key='same',identical_predictions=True,hit_generation_calls=0,hit_training_attempts=0,miss_seconds=2,hit_seconds=.01) for i in range(3)]
        s=dict(kind='text',mode='isolated_reference',repeats=3,trials=trials,median_miss_seconds=2,median_hit_seconds=.01,ratio_of_medians=200)
        save(p,s); self.assertEqual(r.cache(p,'text')['speedup'],200)
        trials[0]['hit_training_attempts']=1; save(p,s)
        with self.assertRaises(ValueError): r.cache(p,'text')
    def test_output(self):
        result=r.validate_run(self.path,self.tag); result['role']='Qwen original'
        pending=dict(role='Tune_Qwen',model='tuned',status='pending',summary=None)
        out=self.root/'report'; r.write_report(out,dict(models=[result,pending],cache=[],limitations=[],warnings=[]))
        self.assertIn('Pendiente',(out/'report.md').read_text()); self.assertIsNone(r.read(out/'comparison.json')['models'][1]['summary'])
if __name__=='__main__': unittest.main()
