"""V4.1: no utiliza test V4 ni test nuevo para seleccionar o calibrar."""
import csv,json,hashlib,time
from pathlib import Path
from dataclasses import replace,asdict
import numpy as np
from numpy_nn.advanced import train,metrics
from numpy_nn.losses import cross_entropy
from numpy_nn.robust_v41 import CharFeatures,signals,accept,calibrate,selective_metrics
from tasks.advanced_evaluation import TASKS,SEEDS,CONFIGS,EXTRA,features,load_data,write_csv
ROOT=Path(__file__).resolve().parents[1]
REF={'text':EXTRA,'semantic':CONFIGS[3],'completion':CONFIGS[5]}

def unpack(spec,labels,split):
    docs=[]; ys=[]
    for i,label in enumerate(labels):
        for doc in spec[split][label]: docs.append(doc); ys.append(i)
    return docs,np.array(ys,dtype=int)

def validate_challenge(task,data,spec,labels):
    seen=set(d.casefold() for x,_ in data.values() for d in x)
    if task=='completion':
        old_words={d.replace('?',labels[int(y)]) for x,ys in data.values() for d,y in zip(x,ys)}; words=set(old_words)
    for split in ('cal','test'):
        x,y=unpack(spec,labels,split)
        for d,i in zip(x,y):
            if not d or d.casefold() in seen: raise ValueError(f'Duplicado {task}: {d}')
            seen.add(d.casefold())
            if task=='completion':
                w=d.replace('?',labels[i]);
                if w in words: raise ValueError(f'Palabra repetida: {w}')
                words.add(w)
        for d in spec[split+'_neg']:
            if not d or d.casefold() in seen: raise ValueError(f'Negativo duplicado {task}: {d}')
            seen.add(d.casefold())
    return True

def run(task,challenge,out):
    labels=TASKS[task][1]; data,digest=load_data(task,ROOT/'datasets/advanced'); validate_challenge(task,data,challenge,labels)
    tr,y=data['train']; va,yv=data['validation']; ca,yc=unpack(challenge,labels,'cal'); te,yt=unpack(challenge,labels,'test')
    ref=REF[task]; candidates=[('v4_ref',ref,False)]
    if task=='text':
        candidates += [('tfidf_small_l2',replace(ref,l2=.0001),False),('tfidf_w64',replace(ref,hidden=64),False)]
    else:
        candidates += [('char_sgd',CONFIGS[0],True),('char_adam',CONFIGS[4],True),('char_w64',CONFIGS[5],True)]
    fitted={}; report={}
    for name,cfg,char in candidates:
        f=CharFeatures(task).fit(tr) if char else features(task,cfg.name,tr)
        X=f.transform(tr); Xv=f.transform(va); models=[]
        for seed in SEEDS:
            m,h,ep=train(X,y,Xv,yv,len(labels),cfg,seed); models.append(m)
            write_csv(out/f'{task}_{name}_{seed}_history.csv',h)
        p=np.mean([m.predict_proba(Xv) for m in models],axis=0)
        val=metrics(yv,p.argmax(axis=1),len(labels)); val['loss']=float(-np.log(np.maximum(p[np.arange(len(yv)),yv],1e-15)).mean())
        report[name]=dict(config=asdict(cfg),char=char,validation=val)
        fitted[name]=(f,models,X); print(task,name,'validacion',val['f1_macro'],flush=True)
    selected=max(report,key=lambda k:(report[k]['validation']['f1_macro'],report[k]['validation']['accuracy'],-report[k]['validation']['loss']))
    results={}; rows=[]
    for name in dict.fromkeys(('v4_ref',selected)):
        f,models,X=fitted[name]
        def query(docs):
            Q=f.transform(docs); p=np.mean([m.predict_proba(Q) for m in models],axis=0); return p,signals(p,Q,X,docs,tr,task)
        pc,sc=query(ca); _,nc=query(challenge['cal_neg']); t=calibrate(sc,yc,pc.argmax(axis=1),nc)
        p,s=query(te); pn,sn=query(challenge['test_neg']); raw=metrics(yt,p.argmax(axis=1),len(labels))
        raw['loss']=float(-np.log(np.maximum(p[np.arange(len(yt)),yt],1e-15)).mean())
        results[name]=dict(raw=raw,thresholds=t,calibration=selective_metrics(pc,yc,sc,nc,t),test=selective_metrics(p,yt,s,sn,t),fixed_065=selective_metrics(p,yt,s,sn,(.65,0.,0.,0.)))
        for isneg,docs,ps,ss,ys in [(False,te,p,s,yt),(True,challenge['test_neg'],pn,sn,[-1]*len(pn))]:
            for d,prob,signal,a,i in zip(docs,ps,ss,accept(ss,t),ys):
                idx=int(prob.argmax()); rows.append(dict(model=name,input=d,expected='RECHAZAR' if isneg else labels[int(i)],prediction=labels[idx],score=float(prob[idx]),margin=float(signal[1]),similarity=float(signal[2]),coverage=float(signal[3]),decision=labels[idx] if a else 'ABSTENCION',correct=bool(not a) if isneg else bool(idx==i)))
    write_csv(out/f'{task}_predictions.csv',rows)
    print(task,'SELECCIONADO',selected,flush=True); print(json.dumps(results,ensure_ascii=False),flush=True)
    return dict(selected=selected,candidates=report,results=results,dataset_sha256=digest,seeds=SEEDS,ensemble=True)

def main():
    path=ROOT/'datasets/robust/challenge_v41.json'; challenge=json.loads(path.read_text(encoding='utf-8')); out=ROOT/'results/robust_v41'; out.mkdir(parents=True,exist_ok=True)
    r={task:run(task,challenge[task],out) for task in TASKS}
    (out/'summary.json').write_text(json.dumps(dict(challenge_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),tasks=r),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
if __name__=='__main__':main()
