"""Entrenar una sola vez, guardar; inferir posteriormente en otro proceso."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time
import numpy as np
from numpy_nn.persistence_v5 import Bundle, save_bundle, load_bundle, digest, write_json
from numpy_nn.advanced import train
from numpy_nn.robust_v41 import STOP, signals, calibrate
from numpy_nn.preprocessing import tokenize
from tasks import encoded_words as words
from tasks.advanced_evaluation import load_data, features, SEEDS
from tasks.robust_evaluation import REF, unpack

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'artifacts/models_v5'
SAMPLES={'text':['El ventilador del procesador hace ruido','Windows no inicia después de actualizar','El DHCP no asigna una dirección IP','Quiero reservar una mesa para cenar','xilófono ornitorrinco quásar'], 'verbs':['mirar','ceder','fingir'], 'suffix':['colecció?','realida?','felizment?'], 'semantic':['ratón','mango','planeta'], 'vowels':['c?sa','p?so','m?sa']}


def build(task):
    if task in ('verbs','suffix'):
        name='classification' if task=='verbs' else 'completion'
        path=ROOT/'datasets/pilot/palabras_codificadas.csv'; data=words.load_data(path)[name]
        model,encoder,history,val=words.train_task(name,data)
        docs=[words.input_word(name,w) for w in data['test'][0]]
        return Bundle(task,[model],encoder,{'kind':'pilot'},dict(version='V3',dataset_sha256=digest(path),seed=42,epochs=300,learning_rate=.1,validation=val)),docs, data['test'][1]
    source='completion' if task=='vowels' else task
    data,sha=load_data(source,ROOT/'datasets/advanced'); tr,y=data['train']; va,yv=data['validation']; cfg=REF[source]
    if source=='text': cfg=replace(cfg,l2=.0001)
    f=features(source,cfg.name,tr); X=f.transform(tr); Xv=f.transform(va)
    models=[]; epochs=[]
    for seed in SEEDS:
        m,h,ep=train(X,y,Xv,yv,len({'text':('hardware','software','redes'),'semantic':('animales','alimentos','herramientas'),'completion':tuple('aeiou')}[source]),cfg,seed); models.append(m); epochs.append(ep)
    path=ROOT/'datasets/robust/challenge_v41.json'; ch=json.loads(path.read_text(encoding='utf-8'))[source]
    from tasks.advanced_evaluation import TASKS
    labels=TASKS[source][1]; ca,yc=unpack(ch,labels,'cal'); te,yt=unpack(ch,labels,'test')
    def query(docs):
        Q=f.transform(docs); p=np.mean([m.predict_proba(Q) for m in models],axis=0); return p,signals(p,Q,X,docs,tr,source)
    pc,sc=query(ca); _,nc=query(ch['cal_neg']); t=calibrate(sc,yc,pc.argmax(axis=1),nc)
    policy={'kind':'calibrated','thresholds':list(t)} if source=='text' else {'kind':'blocked','thresholds':list(t),'reason':'V4.1: rendimiento insuficiente; investigación solamente'}
    prov=dict(version='V4.1',dataset_sha256=sha,challenge_sha256=digest(path),config=asdict(cfg),seeds=list(SEEDS),best_epochs=epochs,selected='tfidf_small_l2' if source=='text' else 'v4_ref')
    lexical={t for d in tr for t in tokenize(d) if t not in STOP} if source=='text' else set()
    return Bundle(task,models,f,policy,prov,X if source=='text' else None,lexical),te,yt


def prepare(root, out):
    root.mkdir(parents=True,exist_ok=True); out.mkdir(parents=True,exist_ok=True)
    if any((root/k).exists() for k in SAMPLES): raise FileExistsError('Hay modelos existentes. No se reentrena ni sobrescribe; usar predict o un directorio nuevo con --root.')
    report={}
    for task in SAMPLES:
        start=time.perf_counter(); b,docs,y=build(task); train_seconds=time.perf_counter()-start
        p,rows=b.predict(docs); start=time.perf_counter(); path=save_bundle(root,task,b); save_seconds=time.perf_counter()-start
        start=time.perf_counter(); loaded=load_bundle(root,task); load_seconds=time.perf_counter()-start
        start=time.perf_counter(); q,after=loaded.predict(docs); infer_seconds=time.perf_counter()-start
        np.testing.assert_array_equal(p,q)
        if rows!=after: raise AssertionError('Decisiones distintas después de cargar')
        # Conjunto ya conocido: solo regresión/paridad, no nueva evaluación independiente.
        report[task]=dict(policy=b.policy,accuracy_raw=float(np.mean(q.argmax(axis=1)==y)),accepted=sum(r['decision']!='ABSTENCION' for r in after),n=len(y),max_probability_diff=float(np.max(np.abs(p-q))),decisions_equal=True,train_seconds=train_seconds,save_seconds=save_seconds,load_seconds=load_seconds,inference_seconds=infer_seconds,bytes=sum(f.stat().st_size for f in path.iterdir()),provenance=b.provenance)
        print('[SAVE]',task,json.dumps(report[task],ensure_ascii=False),flush=True)
    write_json(out/'parity.json',report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=DEFAULT); p.add_argument('--out',type=Path,default=ROOT/'results/persistence_v5')
    sub=p.add_subparsers(dest='command',required=True); sub.add_parser('prepare'); sub.add_parser('demo'); pr=sub.add_parser('predict'); pr.add_argument('model',choices=SAMPLES); pr.add_argument('inputs',nargs='+')
    a=p.parse_args()
    if a.command=='prepare': prepare(a.root,a.out); return
    tasks=SAMPLES if a.command=='demo' else {a.model:a.inputs}
    report={}
    for task,docs in tasks.items():
        start=time.perf_counter(); b=load_bundle(a.root,task); load_seconds=time.perf_counter()-start
        start=time.perf_counter(); _,rows=b.predict(docs); inference_seconds=time.perf_counter()-start
        report[task]=dict(load_seconds=load_seconds,inference_seconds=inference_seconds,training_executed=False,rows=rows)
        print('[LOAD]',task,'[PREDICT]',json.dumps(report[task],ensure_ascii=False),flush=True)
    if a.command=='demo': a.out.mkdir(parents=True,exist_ok=True); write_json(a.out/'demo.json',report)

if __name__=='__main__': main()
