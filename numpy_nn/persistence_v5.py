"""Persistencia de MLP y preprocesadores de confianza; sin pickle ni fit al cargar."""
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from .network import MLP
from .features_v4 import TextFeatures, InternalWordFeatures
from .word_encoding import WordEncoder
from .robust_v41 import STOP, accept, normalize
from .preprocessing import tokenize

SCHEMA = 1
LIMIT = 32 * 1024 * 1024
TASKS = {
    'text': ('hardware','software','redes'),
    'verbs': ('ar','er','ir'),
    'suffix': ('n','d','e'),
    'semantic': ('animales','alimentos','herramientas'),
    'vowels': tuple('aeiou'),
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def check_id(model_id):
    if not isinstance(model_id, str) or not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,79}', model_id):
        raise ValueError('Identificador inválido')


def feature_metadata(f, arrays):
    if type(f) is TextFeatures:
        arrays['idf'] = f.idf.copy()
        return dict(kind='text_v4', mode=f.mode, bigrams=f.bigrams, vocabulary=f.vocabulary)
    if type(f) is WordEncoder:
        return dict(kind='word_v3', width=f.width, symbols=list(f.symbols))
    if type(f) is InternalWordFeatures:
        return dict(kind='word_v4', width=f.width, mode=f.mode, symbols=list(f.symbols))
    raise ValueError('Preprocesador no soportado')


def finite_array(a, shape):
    if a.shape != tuple(shape) or a.dtype.kind != 'f' or not np.isfinite(a).all():
        raise ValueError('Array con dimensiones, tipo o valores inválidos')
    return a


def restore_feature(meta, arrays):
    kind = meta['kind']
    if kind == 'text_v4':
        v = meta['vocabulary']
        if not isinstance(v, dict) or not v or len(v)>100000 or any(type(i) is not int for i in v.values()) or sorted(v.values()) != list(range(len(v))):
            raise ValueError('Vocabulario inválido')
        if meta['mode'] not in ('bow','tfidf') or type(meta['bigrams']) is not bool:
            raise ValueError('Vectorizador inválido')
        f=TextFeatures(meta['mode'],meta['bigrams']); f.vocabulary=v
        f.idf=finite_array(arrays['idf'], (len(v),))
        if np.any(f.idf<=0): raise ValueError('IDF inválido')
        return f,len(v)
    if kind in ('word_v3','word_v4'):
        width=meta['width']
        if type(width) is not int or not 1<=width<=100: raise ValueError('Ancho inválido')
        f=WordEncoder(width) if kind=='word_v3' else InternalWordFeatures(meta['mode'],width)
        if list(f.symbols)!=meta['symbols']: raise ValueError('Alfabeto incompatible')
        return f,width*len(f.symbols)
    raise ValueError('Preprocesador desconocido')


class Bundle:
    def __init__(self, task, models, feature, policy, provenance, train_X=None, lexical=None):
        self.task=task; self.models=models; self.feature=feature; self.policy=policy; self.provenance=provenance
        self.train_X=train_X; self.lexical=set(lexical or [])
        self.labels=TASKS[task]

    def predict(self, docs):
        docs=list(docs)
        if not docs or len(docs)>128: raise ValueError('Se requieren 1–128 entradas')
        if any(not isinstance(d,str) or not d.strip() or len(d)>4096 for d in docs): raise ValueError('Entrada inválida')
        if self.task=='verbs' and any('?' in d for d in docs): raise ValueError('Se requiere palabra sin máscara')
        if self.task=='suffix' and any(d.strip().count('?')!=1 or not d.strip().endswith('?') or len(d.strip())<2 for d in docs): raise ValueError('Se requiere una máscara al final')
        X=self.feature.transform(docs)
        p=np.mean([m.predict_proba(X) for m in self.models],axis=0)
        if not np.isfinite(p).all(): raise FloatingPointError('Inferencia no finita')
        best=p.argmax(axis=1); scores=p.max(axis=1)
        kind=self.policy['kind']; signal=None
        if kind=='calibrated':
            top=np.sort(p,axis=1)[:,-2:]
            sim=(normalize(X)@normalize(self.train_X).T).max(axis=1)
            tokens=[[t for t in tokenize(d) if t not in STOP] for d in docs]
            coverage=np.array([sum(t in self.lexical for t in ts)/len(ts) if ts else 0. for ts in tokens]) if self.task=='text' else np.ones(len(docs))
            signal=np.column_stack((scores,top[:,1]-top[:,0],sim,coverage))
            allowed=accept(signal,self.policy['thresholds'])
            if self.task=='text': allowed &= X.any(axis=1)
        elif kind=='blocked': allowed=np.zeros(len(docs),dtype=bool)
        elif kind=='pilot': allowed=np.ones(len(docs),dtype=bool)
        else: raise ValueError('Política desconocida')
        rows=[]
        for i,d in enumerate(docs):
            label=self.labels[int(best[i])]
            row=dict(input=d,predicted=label,score=float(scores[i]),decision=label if allowed[i] else 'ABSTENCION',probabilities={k:float(v) for k,v in zip(self.labels,p[i])},policy=kind)
            if signal is not None: row['signals']=signal[i].tolist()
            if self.task in ('suffix','vowels') and allowed[i]: row['completed']=d.strip().replace('?',label)
            rows.append(row)
        return p,rows


def save_bundle(root, model_id, bundle):
    check_id(model_id); root=Path(root); root.mkdir(parents=True,exist_ok=True); target=root/model_id
    if target.exists(): raise FileExistsError(f'Ya existe {target}; no se sobrescribe')
    temp=Path(tempfile.mkdtemp(prefix='.tmp-',dir=root))
    try:
        arrays={}; specs=[]
        for i,m in enumerate(bundle.models):
            dims=[m.layers[0].W.shape[0],m.layers[0].W.shape[1],m.layers[1].W.shape[1]]; specs.append(dims)
            for j,l in enumerate(m.layers):
                arrays[f'm{i}_W{j}']=l.W.copy(); arrays[f'm{i}_b{j}']=l.b.copy()
        feature=feature_metadata(bundle.feature,arrays)
        if bundle.train_X is not None: arrays['train_X']=np.asarray(bundle.train_X).copy()
        meta=dict(schema=SCHEMA,model_id=model_id,task=bundle.task,labels=list(bundle.labels),architecture='MLP_relu_softmax',dimensions=specs,feature=feature,policy=bundle.policy,lexical=sorted(bundle.lexical),provenance=bundle.provenance,numpy_version=np.__version__)
        write_json(temp/'metadata.json',meta); np.savez_compressed(temp/'weights.npz',**arrays)
        write_json(temp/'manifest.json',{n:digest(temp/n) for n in ('metadata.json','weights.npz')})
        # Validar el artefacto antes de publicarlo.
        _load(temp,model_id)
        os.rename(temp,target)
    finally:
        if temp.exists(): shutil.rmtree(temp)
    return target


def _load(path, model_id):
    path=Path(path)
    if any(not (path/n).is_file() or (path/n).is_symlink() or (path/n).stat().st_size>LIMIT for n in ('manifest.json','metadata.json','weights.npz')): raise ValueError('Artefacto incompleto o demasiado grande')
    manifest=json.loads((path/'manifest.json').read_text(encoding='utf-8'))
    if set(manifest)!= {'metadata.json','weights.npz'} or any(digest(path/n)!=h for n,h in manifest.items()): raise ValueError('Integridad SHA-256 incorrecta')
    meta=json.loads((path/'metadata.json').read_text(encoding='utf-8'))
    task=meta['task']
    if meta['schema']!=SCHEMA or meta['model_id']!=model_id or meta['architecture']!='MLP_relu_softmax' or task not in TASKS or list(TASKS[task])!=meta['labels']: raise ValueError('Metadatos incompatibles')
    with ZipFile(path/'weights.npz') as z:
        if sum(i.file_size for i in z.infolist())>LIMIT or len(z.infolist())>64: raise ValueError('NPZ excede límites')
    with np.load(path/'weights.npz',allow_pickle=False) as z: arrays={k:z[k] for k in z.files}
    f,n=restore_feature(meta['feature'],arrays)
    kinds={'text':'text_v4','verbs':'word_v3','suffix':'word_v3','semantic':'word_v4','vowels':'word_v4'}
    if meta['feature']['kind']!=kinds[task] or (task in ('semantic','vowels') and f.mode!=('semantic' if task=='semantic' else 'completion')): raise ValueError('Tarea y preprocesador incompatibles')
    specs=meta['dimensions']; models=[]
    if not 1<=len(specs)<=3: raise ValueError('Número de redes inválido')
    for i,dims in enumerate(specs):
        if len(dims)!=3 or any(type(v) is not int or v<1 for v in dims) or dims[0]!=n or dims[2]!=len(TASKS[task]) or dims[1]>1024 or n*dims[1]>1000000: raise ValueError('Arquitectura inválida')
        m=MLP(*dims,seed=0)
        for j,l in enumerate(m.layers):
            l.W[...]=finite_array(arrays[f'm{i}_W{j}'],l.W.shape); l.b[...]=finite_array(arrays[f'm{i}_b{j}'],l.b.shape)
        models.append(m)
    policy=meta['policy']; kind=policy['kind']; tx=arrays.get('train_X')
    expected_kind={'text':'calibrated','verbs':'pilot','suffix':'pilot','semantic':'blocked','vowels':'blocked'}[task]
    if kind!=expected_kind: raise ValueError('Política incompatible')
    if kind=='calibrated':
        t=np.asarray(policy['thresholds'],dtype=float)
        if t.shape!=(4,) or not np.isfinite(t).all() or np.any(t<0) or np.any(t>1.01) or tx is None or tx.ndim!=2 or not len(tx): raise ValueError('Calibración inválida')
        finite_array(tx,(len(tx),n))
    if not isinstance(meta['lexical'],list) or any(not isinstance(s,str) for s in meta['lexical']): raise ValueError('Léxico inválido')
    return Bundle(task,models,f,policy,meta['provenance'],tx,meta['lexical'])


def load_bundle(root,model_id):
    check_id(model_id); path=Path(root)/model_id
    if path.is_symlink(): raise ValueError('Ruta de modelo inválida')
    return _load(path,model_id)
