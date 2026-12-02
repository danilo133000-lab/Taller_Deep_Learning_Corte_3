"""Read-only interface to cache01 or cache02. Never executes candidate code."""
import argparse
import json
import time
from pathlib import Path
from . import run as v2
from agents.cache01 import run as v1


def recover(job, root, models=(), reference=True, version='01', trusted_test=False):
    r = v1 if version == '01' else v2
    r.check_job(job)
    if bool(models) == bool(reference):
        raise ValueError('select reference or one or more models')
    identity = {'version':r.VERSION,'job':job,'models':list(models),'reference':reference,
                'trusted_test':trusted_test,'options':r.OPTIONS,'prompt_sha':r.digest(r.PROMPT),
                'implementation':{n:r.filehash(r.HERE/n) for n in ('run.py','worker.py','reference.py')}}
    key=r.digest(identity); folder=Path(root)/key
    if not folder.is_dir():
        raise FileNotFoundError('CACHE_MISS: no valid model stored; console never trains: '+key)
    manifest=r.load(folder/'manifest.json'); obj=r.load(folder/'state.json')
    if (manifest['key']!=key or manifest['identity_sha256']!=key or
        manifest['state_sha256']!=r.digest(obj) or
        manifest['source_sha256']!=r.filehash(folder/'candidate.py')):
        raise ValueError('cache integrity failure')
    # Validate state dimensions with a single training row; do not fit preprocessing.
    r.predict(r.features(job['train'][:1],obj['features']),obj['state'],job['hidden'],len(job['classes']))
    return r, job, obj, key, manifest['provenance']['tag']


def query(session, value):
    r,j,obj,key,tag=session
    r.check_inputs([value],j)
    t=time.perf_counter(); x=r.features([value],obj['features']); p=r.predict(x,obj['state'],j['hidden'],len(j['classes']))[0]
    idx=int(p.argmax()); score=float(p[idx]); decision='ABSTENCION' if not x.any() or score<.8 else j['classes'][idx]
    return dict(input=value,key=key,selected_model=tag,cache_hit=True,generation_calls=0,training_attempts=0,
                predicted=j['classes'][idx],score=score,decision=decision,
                probabilities=dict(zip(j['classes'],p.tolist())),inference_seconds=time.perf_counter()-t)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind',choices=['text','encoded'],default='text'); p.add_argument('--job',type=Path)
    p.add_argument('--version',choices=['01','02'],default='01'); p.add_argument('--root',type=Path,default=Path('artifacts/agent_reference01'))
    p.add_argument('--model',action='append',default=[]); p.add_argument('--query',action='append')
    a=p.parse_args(); job=v1.load(a.job or v1.HERE/f'demo_{a.kind}.json')
    session=recover(job,a.root,a.model,not a.model,a.version)
    print(json.dumps(dict(status='CACHE_HIT',key=session[3],selected_model=session[4],generation_calls=0,training_attempts=0)),flush=True)
    def handle(raw):
        x=raw if job['kind']=='text' else json.loads(raw)
        print(json.dumps(query(session,x),ensure_ascii=False),flush=True)
    if a.query is not None:
        for raw in a.query: handle(raw)
        return
    print('Escribe texto o una lista JSON de enteros, segun la tarea. salir para terminar.')
    while True:
        try:
            raw=input('Texto: ' if job['kind']=='text' else 'Secuencia: ').strip()
            if raw.lower()=='salir': break
            if raw: handle(raw)
        except (EOFError,KeyboardInterrupt): print(); break
        except (ValueError,TypeError) as e: print('Entrada invalida:',e)

if __name__=='__main__': main()
