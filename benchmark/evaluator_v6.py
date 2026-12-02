"""Fail closed for untrusted code. AST checks are not a sandbox."""
import argparse, ast, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from .cases_v6 import all_cases

ALLOWED={'numpy','re','math','collections'}
FORBIDDEN={'eval','exec','compile','open','input','__import__','getattr','setattr','globals','locals','vars','breakpoint'}
HERE=Path(__file__).resolve().parent

def static_check(source):
    if len(source.encode('utf-8'))>100_000: raise ValueError('source too large')
    tree=ast.parse(source)
    if not any(isinstance(n,ast.FunctionDef) and n.name=='solve' for n in tree.body):
        raise ValueError('missing solve function')
    for n in ast.walk(tree):
        if isinstance(n,ast.Import):
            if any(a.name.split('.')[0] not in ALLOWED for a in n.names): raise ValueError('forbidden import')
        if isinstance(n,ast.ImportFrom):
            if n.level or not n.module or n.module.split('.')[0] not in ALLOWED or any(a.name=='*' for a in n.names): raise ValueError('forbidden import')
        if isinstance(n,ast.Name) and n.id in FORBIDDEN: raise ValueError('forbidden name')
        if isinstance(n,ast.Attribute) and (n.attr.startswith('__') or n.attr in {'load','save','savez','savez_compressed','fromfile','tofile','memmap','ctypeslib'}): raise ValueError('forbidden attribute')
    return True

def validate(case,result):
    k=case['classes']; tr=np.asarray(result['train_proba'],float); te=np.asarray(result['test_proba'],float); loss=np.asarray(result['loss_history'],float)
    for p,n in [(tr,len(case['labels'])),(te,len(case['expected']))]:
        if p.shape!=(n,k): raise ValueError('probability shape')
        if not np.isfinite(p).all() or (p<0).any() or (p>1+1e-9).any() or not np.allclose(p.sum(1),1,atol=1e-6): raise ValueError('invalid probabilities')
    if loss.ndim!=1 or not 2<=len(loss)<=10001 or not np.isfinite(loss).all() or (loss<0).any(): raise ValueError('invalid loss history')
    if loss[-1]>=loss[0]-1e-4: raise ValueError('loss did not decrease')
    actual=-np.log(np.maximum(tr[np.arange(len(tr)),case['labels']],1e-15)).mean()
    if not np.isclose(actual,loss[-1],rtol=1e-5,atol=1e-6): raise ValueError('final loss inconsistent')
    accuracy=float((te.argmax(1)==case['expected']).mean()); train_accuracy=float((tr.argmax(1)==case['labels']).mean())
    if min(accuracy,train_accuracy)<case['min_accuracy']: raise ValueError(f'accuracy below threshold: train={train_accuracy:.3f}, test={accuracy:.3f}')
    return dict(accuracy=accuracy,train_accuracy=train_accuracy,initial_loss=float(loss[0]),final_loss=float(loss[-1]))

def run_child(path,case,trusted=False):
    spec={k:case[k] for k in ('kind','representation','classes','seed')}
    if 'alphabet_size' in case: spec['alphabet_size']=case['alphabet_size']
    payload={k:case[k] for k in ('train','labels','test')}; payload['spec']=spec
    with tempfile.TemporaryDirectory() as td:
        td=Path(td); src=td/'candidate.py'; inp=td/'input.json'; out=td/'output'; err=td/'error'
        src.write_text(Path(path).read_text(encoding='utf-8'),encoding='utf-8'); inp.write_text(json.dumps(payload),encoding='utf-8')
        env={'PATH':'/usr/bin:/bin','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONNOUSERSITE':'1','PYTHONDONTWRITEBYTECODE':'1','HOME':'/tmp','LANG':'C.UTF-8'}
        if trusted:
            cmd=[sys.executable,'-I',str(HERE/'worker_v6.py'),str(src),str(inp)]
        else:
            bwrap=shutil.which('bwrap')
            if not bwrap: raise RuntimeError('bubblewrap unavailable; untrusted execution refused')
            cmd=[bwrap,'--unshare-all','--die-with-parent','--new-session','--clearenv','--tmpfs','/tmp','--proc','/proc','--dev','/dev']
            for p in ['/usr','/lib','/lib64','/bin',sys.prefix]:
                if Path(p).exists(): cmd+=['--ro-bind',p,p]
            # Only the candidate, worker and unlabeled test input are exposed; no project mount.
            for a,b in [(HERE/'worker_v6.py','/worker.py'),(src,'/candidate.py'),(inp,'/input.json')]: cmd+=['--ro-bind',str(a),b]
            for k,v in env.items(): cmd+=['--setenv',k,v]
            cmd+=['--chdir','/tmp',sys.executable,'-I','/worker.py','/candidate.py','/input.json']
        with out.open('wb') as stdout,err.open('wb') as stderr:
            proc=subprocess.run(cmd,cwd=td,env=env,stdout=stdout,stderr=stderr,timeout=30,check=False)
        if proc.returncode: raise RuntimeError(f'child failed ({proc.returncode}): '+err.read_bytes()[:1500].decode(errors='replace'))
        if out.stat().st_size>2_000_000: raise ValueError('output too large')
        return json.loads(out.read_text())

def evaluate(path,case,trusted=False):
    try:
        static_check(Path(path).read_text(encoding='utf-8'))
        a=run_child(path,case,trusted); metrics=validate(case,a)
        b=run_child(path,case,trusted); validate(case,b)
        for k in ('train_proba','test_proba','loss_history'):
            if not np.allclose(a[k],b[k],atol=1e-9,rtol=1e-7): raise ValueError('not reproducible')
        return dict(case=case['id'],passed=True,**metrics)
    except Exception as e:
        return dict(case=case['id'],passed=False,error=str(e))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--candidate',type=Path); p.add_argument('--case'); p.add_argument('--static-only',action='store_true'); p.add_argument('--demo',action='store_true'); args=p.parse_args()
    if args.demo:
        if args.candidate or args.static_only: p.error('--demo uses only the packaged trusted reference')
        path=HERE/'reference_v6.py'
    elif args.candidate: path=args.candidate
    else: p.error('use --demo or --candidate')
    if args.static_only:
        static_check(path.read_text(encoding='utf-8')); print('STATIC OK (no execution)'); return
    if not args.demo and not shutil.which('bwrap'): p.error('bubblewrap not available; use --static-only until isolation is configured')
    cases=[c for c in all_cases() if not args.case or c['id']==args.case]
    if not cases: p.error('unknown case')
    rows=[evaluate(path,c,trusted=args.demo) for c in cases]
    for r in rows: print(json.dumps(r,ensure_ascii=False))
    print(f'Passed: {sum(r["passed"] for r in rows)}/{len(rows)}')
    if args.demo:
        out=Path('results/validator_v6'); out.mkdir(parents=True,exist_ok=True); (out/'demo.json').write_text(json.dumps(rows,indent=2))
    if not all(r['passed'] for r in rows): raise SystemExit(1)

if __name__=='__main__': main()
