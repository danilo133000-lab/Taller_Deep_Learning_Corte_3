"""V4: selección por validación y prueba posterior, con tres semillas fijas."""
import argparse,csv,hashlib,json,time
from dataclasses import asdict
from pathlib import Path
import numpy as np
from numpy_nn.advanced import Config,train,metrics,selective
from numpy_nn.features_v4 import TextFeatures,InternalWordFeatures
from numpy_nn.losses import cross_entropy
ROOT=Path(__file__).resolve().parents[1]
TASKS={'text':('soporte_avanzado.csv',('hardware','software','redes')),'semantic':('palabras_semanticas.csv',('animales','alimentos','herramientas')),'completion':('vocales_ocultas.csv',tuple('aeiou'))}
SEEDS=(42,17,73); THRESHOLD=.65
CONFIGS=(Config('sgd_full',patience=0),Config('sgd_mini',batch=16,patience=0),Config('adam_mini',optimizer='adam',lr=.003,batch=16,patience=0),Config('adam_l2',optimizer='adam',lr=.003,batch=16,l2=.001,patience=0),Config('adam_l2_early',optimizer='adam',lr=.003,batch=16,l2=.001),Config('adam_l2_w64',optimizer='adam',lr=.003,batch=16,l2=.001,hidden=64))
EXTRA=Config('adam_tfidf_bigram',optimizer='adam',lr=.003,batch=16,l2=.001)
PROBES={'text':['El equipo no funciona','La impresora no responde','Windows no conecta a la red y el disco hace ruido','Quiero reservar una mesa para cenar','xilófono ornitorrinco quásar'],'semantic':['banco','ratón','mango','planeta','batería'],'completion':['c?sa','p?so','m?sa','p?lo','l?na']}

def load_data(task,root):
    filename,labels=TASKS[task]; path=root/filename
    data={s:([],[]) for s in ('train','validation','test')}; seen=set(); words=set()
    with path.open(encoding='utf-8',newline='') as f:
        for r in csv.DictReader(f):
            text=r['input'].strip(); key=text.casefold(); label=r['label']
            if not text or key in seen: raise ValueError(f'Entrada duplicada/vacía: {text}')
            seen.add(key)
            if task=='completion':
                word=r['word']; reconstructed=text.replace('?',label)
                if text.count('?')!=1 or text.startswith('?') or text.endswith('?') or reconstructed!=word or word in words: raise ValueError(f'Máscara o palabra inválida: {text}')
                words.add(word)
            x,y=data[r['split']]; x.append(text); y.append(labels.index(label))
    for split,(x,y) in data.items():
        if set(y)!=set(range(len(labels))): raise ValueError(f'Clases incompletas: {split}')
        data[split]=(x,np.array(y,dtype=int))
    if task!='text':
        enc=InternalWordFeatures(task); seen=set()
        for x,_ in data.values():
            keys={tuple(enc.encode(w)) for w in x}
            if len(keys)!=len(x) or seen & keys: raise ValueError('Colisión de codificación')
            seen.update(keys)
    return data,hashlib.sha256(path.read_bytes()).hexdigest()

def features(task,name,docs):
    extra=name==EXTRA.name
    return (TextFeatures('tfidf' if extra else 'bow',extra) if task=='text' else InternalWordFeatures(task)).fit(docs)

def nearest(X,y,Q):
    Xn=X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-12)
    Qn=Q/np.maximum(np.linalg.norm(Q,axis=1,keepdims=True),1e-12)
    return y[(Qn@Xn.T).argmax(axis=1)]

def evaluate(model,X,y,labels,docs):
    p=model.predict_proba(X); pred=p.argmax(axis=1); valid=X.any(axis=1)
    chosen=selective(p,THRESHOLD,valid); accept=chosen>=0
    m=metrics(y,pred,len(labels)); m.update(loss=cross_entropy(model.forward(X),y),coverage=float(accept.mean()),selective_accuracy=float(np.mean(chosen[accept]==y[accept])) if accept.any() else None,unknown_only=int((~valid).sum()),accepted=int(accept.sum()),accepted_correct=int(np.sum(accept&(chosen==y))))
    rows=[dict(input=d,expected=labels[a],predicted=labels[b],score=float(q.max()),accepted=bool(c),correct=bool(a==b)) for d,a,b,q,c in zip(docs,y,pred,p,accept)]
    return m,rows

def aggregate(runs):
    return {k:dict(mean=float(np.mean([r[k] for r in runs])),std=float(np.std([r[k] for r in runs]))) for k in ('accuracy','f1_macro','loss')}

def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def run_task(task,root,out):
    labels=TASKS[task][1]; data,digest=load_data(task,root)
    tr,y=data['train']; va,yv=data['validation']; te,yt=data['test']
    candidates=CONFIGS+((EXTRA,) if task=='text' else ())
    entries=[]; stored={}; start=time.perf_counter()
    for cfg in candidates:
        f=features(task,cfg.name,tr); X=f.transform(tr); Xv=f.transform(va)
        runs=[]; models=[]
        for seed in SEEDS:
            t=time.perf_counter(); model,h,epoch=train(X,y,Xv,yv,len(labels),cfg,seed)
            val,_=evaluate(model,Xv,yv,labels,va)
            runs.append(dict(seed=seed,best_epoch=epoch,epochs_executed=h[-1]['epoch'],seconds=time.perf_counter()-t,validation=val)); models.append(model)
            write_csv(out/f'{task}_{cfg.name}_{seed}_history.csv',h)
        summary=aggregate([r['validation'] for r in runs]); entries.append(dict(config=asdict(cfg),features=('tfidf_bigram' if cfg.name==EXTRA.name else 'bow') if task=='text' else 'positional_onehot',n_inputs=X.shape[1],runs=runs,validation_summary=summary)); stored[cfg.name]=(f,models)
        print(f"{task:10s} {cfg.name:23s} val F1={summary['f1_macro']['mean']:.4f} ± {summary['f1_macro']['std']:.4f} | val loss={summary['loss']['mean']:.4f}",flush=True)
    best=max(entries,key=lambda e:(e['validation_summary']['f1_macro']['mean'],e['validation_summary']['accuracy']['mean'],-e['validation_summary']['loss']['mean']))
    name=best['config']['name']; prediction_rows=[]; reports={}
    print('Seleccionado por validación:',name,flush=True)
    # Test únicamente para configuración seleccionada y referencia predefinida.
    for key in dict.fromkeys((name,'sgd_full')):
        f,models=stored[key]; Xt=f.transform(te); rr=[]
        for seed,model in zip(SEEDS,models):
            m,rows=evaluate(model,Xt,yt,labels,te); rr.append(dict(seed=seed,**m))
            if key==name: prediction_rows.extend(dict(seed=seed,**r) for r in rows)
        reports[key]=dict(runs=rr,summary=aggregate(rr))
    f,models=stored[name]; X=f.transform(tr); Xt=f.transform(te)
    majority=int(np.bincount(y,minlength=len(labels)).argmax())
    baselines={'majority':metrics(yt,np.full(len(yt),majority),len(labels)),'nearest_cosine':metrics(yt,nearest(X,y,Xt),len(labels))}
    seen={tuple(row) for row in X if row.any()}|{tuple(row) for row in f.transform(va) if row.any()}
    overlap=int(sum(tuple(row) in seen for row in Xt if row.any()))
    pdocs=PROBES[task]; Xp=f.transform(pdocs); p=models[0].predict_proba(Xp); chosen=selective(p,THRESHOLD,Xp.any(axis=1))
    probes=[dict(input=d,predicted=labels[int(q.argmax())],score=float(q.max()),decision=labels[int(c)] if c>=0 else 'ABSTENCION') for d,q,c in zip(pdocs,p,chosen)]
    result=dict(task=task,labels=labels,dataset_sha256=digest,sizes={s:len(v[0]) for s,v in data.items()},seeds=SEEDS,threshold=THRESHOLD,candidates=entries,selected=name,test=reports,baselines=baselines,test_vector_overlap=overlap,probes=probes,seconds=time.perf_counter()-start)
    print('Prueba seleccionada:',reports[name]['summary'],flush=True);print('Prueba referencia SGD:',reports['sgd_full']['summary'],flush=True);print('Baselines:',baselines,flush=True)
    for probe in probes: print('Sondeo:',probe,flush=True)
    write_csv(out/f'{task}_predictions.csv',prediction_rows)
    (out/f'{task}_metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=ROOT/'datasets/advanced');p.add_argument('--out',type=Path,default=ROOT/'results/advanced_v4');p.add_argument('--task',choices=['all',*TASKS],default='all');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    report={task:run_task(task,a.data,a.out) for task in (TASKS if a.task=='all' else [a.task])}
    (a.out/'summary.json').write_text(json.dumps({t:{'selected':r['selected'],'test':r['test'],'baselines':r['baselines'],'seconds':r['seconds']} for t,r in report.items()},ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
if __name__=='__main__':main()
