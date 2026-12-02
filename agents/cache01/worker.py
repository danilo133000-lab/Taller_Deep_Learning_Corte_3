"""Isolated worker. No validation labels or cache path are passed to candidate."""
import json, sys, resource, runpy
import numpy as np
resource.setrlimit(resource.RLIMIT_CPU,(20,21))
resource.setrlimit(resource.RLIMIT_FSIZE,(2_000_000,2_000_000))
resource.setrlimit(resource.RLIMIT_AS,(1024**3,1024**3))
with open(sys.argv[2],encoding='utf-8') as f: data=json.load(f)
r=runpy.run_path(sys.argv[1])['solve'](data['train'],data['labels'],data['test'],data['spec'])
output={k:np.asarray(r[k],dtype=float).tolist() for k in ('train_proba','test_proba','loss_history')}
output['state']={k:np.asarray(r['state'][k],dtype=float).tolist() for k in ('W1','b1','W2','b2')}
print(json.dumps(output,allow_nan=False))
