"""Child process: only receives training labels, never test labels."""
import json, sys, resource, runpy
import numpy as np
resource.setrlimit(resource.RLIMIT_CPU,(20,21))
resource.setrlimit(resource.RLIMIT_FSIZE,(2_000_000,2_000_000))
resource.setrlimit(resource.RLIMIT_AS,(1024**3,1024**3))
with open(sys.argv[2],encoding='utf-8') as f: data=json.load(f)
fn=runpy.run_path(sys.argv[1])['solve']
r=fn(data['train'],data['labels'],data['test'],data['spec'])
print(json.dumps({k:np.asarray(r[k],dtype=float).tolist() for k in ('train_proba','test_proba','loss_history')},allow_nan=False))
