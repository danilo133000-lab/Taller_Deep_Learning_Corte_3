"""Agent pilot: cache first, isolated synthesis/validation on miss, trusted inference on hit."""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
from benchmark.evaluator_v6 import static_check, validate
from benchmark.frozen01.run import api, extract, Monitor

HERE=Path(__file__).resolve().parent
VERSION='cache01_v1'
OPTIONS={'temperature':0.7,'top_p':0.9,'top_k':40,'num_ctx':2048,'num_predict':1536,'seed':42001}
MAX_BYTES=2_000_000
PROMPT='''Return only complete Python code. Import only numpy as np. Implement solve(train, labels, test, spec). train and test are already rectangular numeric matrices (lists); labels are class integers. Build exactly a dense MLP with ReLU hidden, softmax output, cross entropy and full-batch manual SGD. spec contains classes, hidden, epochs, lr, seed; use np.random.default_rng(seed). Train for epochs updates, report loss before each update and after the final update. Return dict with train_proba, test_proba, loss_history, state. state is a dict W1 (input,hidden), b1 (hidden,), W2 (hidden,classes), b2 (classes,). Probabilities must match these weights. Do not split data, access files or use test for fitting. No sklearn, torch, keras or tensorflow. No imports besides numpy. Use stable softmax. No explanations.'''

def canonical(x): return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def digest(x): return hashlib.sha256(canonical(x)).hexdigest()
def filehash(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
    if p.stat().st_size>MAX_BYTES: raise ValueError('file too large')
    return json.loads(p.read_text(encoding='utf-8'))
def save(p,x): p.write_bytes(canonical(x))
def tokens(s): return re.findall(r'\w+',s.lower())

def check_inputs(items,job):
    if not isinstance(items,list) or not 1<=len(items)<=512: raise ValueError('invalid input count')
    for x in items:
        if job['kind']=='text':
            if not isinstance(x,str) or not 1<=len(x)<=512 or not tokens(x): raise ValueError('invalid text')
        elif not isinstance(x,list) or not 1<=len(x)<=64 or any(type(i) is not int or not 0<=i<job['alphabet_size'] for i in x): raise ValueError('invalid sequence')

def check_job(j):
    if j['kind'] not in ('text','encoded'): raise ValueError('kind')
    if j['representation'] not in ({'bow','incidence','tfidf'} if j['kind']=='text' else {'onehot'}): raise ValueError('representation')
    if j['kind']=='encoded' and (type(j['alphabet_size']) is not int or not 2<=j['alphabet_size']<=64): raise ValueError('alphabet')
    if not isinstance(j['classes'],list) or not 2<=len(j['classes'])<=10 or any(not isinstance(x,str) or not x for x in j['classes']) or len(set(j['classes']))!=len(j['classes']): raise ValueError('classes')
    for k,lo,hi in [('hidden',2,64),('epochs',2,1000),('seed',0,2**32-1)]:
        if type(j[k]) is not int or not lo<=j[k]<=hi: raise ValueError(k)
    if not 0<j['lr']<=1 or not .75<=j['min_accuracy']<=1: raise ValueError('hyperparameters')
    for x,y in [('train','labels'),('validation','validation_labels')]:
        check_inputs(j[x],j)
        if len(j[x])!=len(j[y]) or any(type(i) is not int or not 0<=i<len(j['classes']) for i in j[y]) or set(j[y])!=set(range(len(j['classes']))): raise ValueError('invalid labels')
    norm=lambda x: ' '.join(tokens(x)) if j['kind']=='text' else tuple(x)
    tr=[norm(x) for x in j['train']]; va=[norm(x) for x in j['validation']]
    if len(set(tr))!=len(tr) or len(set(va))!=len(va) or set(tr)&set(va): raise ValueError('duplicate or overlapping data')

def prepare(j):
    if j['kind']=='text':
        vocab=sorted({w for s in j['train'] for w in tokens(s)})
        if len(vocab)>2048: raise ValueError('vocabulary too large')
        f={'kind':'text','representation':j['representation'],'vocabulary':vocab}
        if j['representation']=='tfidf':
            f['idf']=(np.log((1+len(j['train']))/(1+np.array([sum(w in tokens(s) for s in j['train']) for w in vocab])))+1).tolist()
        return f
    width=max(map(len,j['train'])); alphabet=j['alphabet_size']+1
    if width*alphabet>2048: raise ValueError('input dimension too large')
    return {'kind':'encoded','width':width,'alphabet_size':alphabet}

def features(items,f):
    if f['kind']=='text':
        v={w:i for i,w in enumerate(f['vocabulary'])}; x=np.zeros((len(items),len(v)))
        for i,s in enumerate(items):
            for w in tokens(s):
                if w in v: x[i,v[w]]+=1
        if f['representation']=='incidence': x=(x>0).astype(float)
        if f['representation']=='tfidf':
            x*=np.asarray(f['idf']); x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
        return x
    w=f['width']; a=f['alphabet_size']; rows=[[a-1]*max(0,w-len(s))+s[-w:] for s in items]
    return np.eye(a)[np.asarray(rows,int)].reshape(len(items),-1)

def predict(x,state,hidden,classes):
    if set(state)!={'W1','b1','W2','b2'}: raise ValueError('state keys')
    arrays={k:np.asarray(state[k],float) for k in state}
    for k,shape in {'W1':(x.shape[1],hidden),'b1':(hidden,),'W2':(hidden,classes),'b2':(classes,)}.items():
        a=arrays[k]
        if a.shape!=shape or not np.isfinite(a).all() or np.max(np.abs(a))>1e6: raise ValueError('invalid state '+k)
    z=np.maximum(x@arrays['W1']+arrays['b1'],0)@arrays['W2']+arrays['b2']; e=np.exp(z-z.max(1,keepdims=True)); return e/e.sum(1,keepdims=True)

def child(source,payload, trusted=False):
    static_check(source)
    if not trusted:
        import ast
        for n in ast.walk(ast.parse(source)):
            if isinstance(n,ast.Import) and any(a.name!='numpy' for a in n.names): raise ValueError('agent permits only numpy import')
            if isinstance(n,ast.ImportFrom) and n.module!='numpy': raise ValueError('agent permits only numpy import')
    with tempfile.TemporaryDirectory() as tmp:
        t=Path(tmp); src=t/'candidate.py'; inp=t/'input.json'; src.write_text(source); save(inp,payload)
        env={'PATH':'/usr/bin:/bin','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONNOUSERSITE':'1','PYTHONDONTWRITEBYTECODE':'1','HOME':'/tmp','LANG':'C.UTF-8'}
        if trusted:
            if source!=(HERE/'reference.py').read_text(): raise ValueError('trusted reference only')
            cmd=[sys.executable,'-I',str(HERE/'worker.py'),str(src),str(inp)]
        else:
            b=shutil.which('bwrap')
            if not b: raise RuntimeError('bubblewrap unavailable')
            cmd=[b,'--unshare-all','--die-with-parent','--new-session','--clearenv','--tmpfs','/tmp','--proc','/proc','--dev','/dev']
            for p in ['/usr','/lib','/lib64','/bin',sys.prefix]:
                if Path(p).exists(): cmd+=['--ro-bind',p,p]
            for a,b in [(HERE/'worker.py','/worker.py'),(src,'/candidate.py'),(inp,'/input.json')]: cmd+=['--ro-bind',str(a),b]
            for k,v in env.items(): cmd+=['--setenv',k,v]
            cmd+=['--chdir','/tmp',sys.executable,'-I','/worker.py','/candidate.py','/input.json']
        with (t/'out').open('wb') as out,(t/'err').open('wb') as err:
            proc=subprocess.run(cmd,cwd=t,env=env,stdout=out,stderr=err,timeout=30)
        if proc.returncode: raise RuntimeError('worker failed: '+(t/'err').read_text(errors='replace')[:1500])
        return load(t/'out')

def validate_state(j,f,source, trusted=False):
    x=features(j['train'],f); z=features(j['validation'],f); spec={k:j[k] for k in ('hidden','epochs','lr','seed')}; spec['classes']=len(j['classes'])
    payload=dict(train=x.tolist(),labels=j['labels'],test=z.tolist(),spec=spec)
    case=dict(classes=spec['classes'],labels=j['labels'],expected=j['validation_labels'],min_accuracy=j['min_accuracy'])
    a=child(source,payload,trusted); b=child(source,payload,trusted)
    metrics=validate(case,a); validate(case,b)
    if len(a['loss_history'])!=j['epochs']+1: raise ValueError('incorrect history length')
    for key in ('train_proba','test_proba','loss_history'):
        if not np.allclose(a[key],b[key],atol=1e-9,rtol=1e-7): raise ValueError('not reproducible')
    for key in a['state']:
        if not np.allclose(a['state'][key],b['state'][key],atol=1e-9,rtol=1e-7): raise ValueError('state not reproducible')
    for xx,key in [(x,'train_proba'),(z,'test_proba')]:
        if not np.allclose(predict(xx,a['state'],j['hidden'],spec['classes']),a[key],atol=1e-9,rtol=1e-7): raise ValueError('state probability mismatch')
    return a['state'],metrics

def generation(tag):
    matches=[m for m in api('/api/tags',timeout=15)['models'] if tag in (m.get('name'),m.get('model'))]
    if len(matches)!=1 or not matches[0].get('digest'): raise RuntimeError('model unavailable: '+tag)
    start=time.perf_counter()
    with Monitor() as monitor:
        result=api('/api/generate',{'model':tag,'prompt':PROMPT,'stream':False,'keep_alive':0,'options':OPTIONS})
    if result.get('done') is not True or result.get('error') or result.get('done_reason')=='length': raise ValueError('incomplete generation')
    code,_=extract(result['response']); return code,{'tag':tag,'digest':matches[0]['digest'],'seconds':time.perf_counter()-start,'memory':monitor.result(),'raw_response':result['response']}

def execute(j,queries,root,models,reference=False, trusted_test=False):
    start=time.perf_counter(); check_job(j); check_inputs(queries,j)
    if reference and models: raise ValueError('reference and models are exclusive')
    if not reference and not models: raise ValueError('specify models')
    if trusted_test and not reference: raise ValueError('trusted mode forbidden for generated code')
    identity={'version':VERSION,'job':j,'models':models,'reference':reference,'trusted_test':trusted_test,'options':OPTIONS,'prompt_sha':digest(PROMPT),'implementation':{n:filehash(HERE/n) for n in ('run.py','worker.py','reference.py')}}
    key=digest(identity); root=Path(root); root.mkdir(parents=True,exist_ok=True); folder=root/key
    hit=folder.exists(); attempts=[]; generation_calls=0; training_attempts=0
    if hit:
        manifest=load(folder/'manifest.json'); obj=load(folder/'state.json')
        if manifest['key']!=key or manifest['identity_sha256']!=digest(identity) or manifest['state_sha256']!=digest(obj) or filehash(folder/'candidate.py')!=manifest['source_sha256']: raise ValueError('cache integrity failure; no silent retraining')
        f=obj['features']
    else:
        f=prepare(j)
        if not trusted_test and not shutil.which('bwrap'): raise RuntimeError('bubblewrap unavailable; cache miss refused')
        choices=[]
        for tag in (['reference'] if reference else models):
            item={'model':tag}; attempts.append(item); tick=time.perf_counter()
            try:
                if reference: code=(HERE/'reference.py').read_text(); provenance={'tag':'reference','digest':digest(code)}
                else: generation_calls+=1; code,provenance=generation(tag)
                training_attempts+=1; state,metrics=validate_state(j,f,code,trusted_test)
                item.update(passed=True,metrics=metrics,seconds=time.perf_counter()-tick)
                choices.append((metrics['accuracy'],-metrics['final_loss'],-item['seconds'],code,provenance,state,metrics))
            except Exception as e: item.update(passed=False,error=str(e),seconds=time.perf_counter()-tick)
        if not choices: return {'status':'NO_VALID_MODEL','cache_hit':False,'key':key,'attempts':attempts,'generation_calls':generation_calls,'training_attempts':training_attempts,'wall_seconds':time.perf_counter()-start}
        _,_,_,code,provenance,state,metrics=max(choices,key=lambda a:a[:3]); obj={'features':f,'state':state}
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage=Path(tmp)/'bundle'; stage.mkdir(); save(stage/'state.json',obj); (stage/'candidate.py').write_text(code,encoding='utf-8')
            manifest={'key':key,'identity_sha256':digest(identity),'state_sha256':digest(obj),'source_sha256':filehash(stage/'candidate.py'),'provenance':provenance,'metrics':metrics,'attempts':attempts}
            save(stage/'manifest.json',manifest)
            if any((stage/n).stat().st_size>MAX_BYTES for n in ('state.json','manifest.json')): raise ValueError('cache bundle too large')
            stage.rename(folder)
    tick=time.perf_counter(); p=predict(features(queries,f),obj['state'],j['hidden'],len(j['classes'])); infer=time.perf_counter()-tick
    rows=[]
    for q,pp,xx in zip(queries,p,features(queries,f)):
        idx=int(pp.argmax()); rows.append({'input':q,'predicted':j['classes'][idx],'score':float(pp[idx]),'decision': 'ABSTENCION' if not xx.any() or pp[idx]<.8 else j['classes'][idx],'probabilities':pp.tolist()})
    return {'status':'OK','cache_hit':hit,'key':key,'selected_model':manifest['provenance']['tag'],'generation_calls':generation_calls,'training_attempts':training_attempts,'validation':manifest['metrics'],'attempts':attempts,'inference_seconds':infer,'wall_seconds':time.perf_counter()-start,'rows':rows}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--job',type=Path,required=True); p.add_argument('--queries',type=Path,required=True); p.add_argument('--root',type=Path,default=Path('artifacts/agent_cache01')); p.add_argument('--model',action='append',default=[]); p.add_argument('--reference',action='store_true'); a=p.parse_args()
    r=execute(load(a.job),load(a.queries),a.root,a.model,a.reference); print(json.dumps(r,ensure_ascii=False,indent=2)); return 0 if r['status']=='OK' else 1
if __name__=='__main__': raise SystemExit(main())
