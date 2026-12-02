"""V4.1: características y rechazo selectivo calibrado. Solo Python/NumPy."""
from collections import Counter
from itertools import product
import numpy as np
from .features_v4 import InternalWordFeatures
from .preprocessing import tokenize

STOP=set('el la los las un una unos unas de del al a en por para y o que se su sus con sin es está tiene hay no pero aunque lo le mi me'.split())

class CharFeatures:
    def __init__(self, mode): self.mode=mode; self.pos=InternalWordFeatures(mode)
    def tokens(self, word):
        self.pos.encode(word)
        s='^'+word.casefold().strip()+'$'
        return [s[i:i+n] for n in (2,3,4) for i in range(len(s)-n+1)]
    def fit(self, docs):
        counts=Counter(t for d in docs for t in set(self.tokens(d)))
        self.vocabulary={t:i for i,t in enumerate(sorted(counts))}; return self
    def transform(self, docs):
        X=np.zeros((len(docs),len(self.vocabulary)))
        for i,d in enumerate(docs):
            for t,c in Counter(self.tokens(d)).items():
                if t in self.vocabulary: X[i,self.vocabulary[t]]=c
        X=normalize(X); P=normalize(self.pos.transform(docs)); return np.concatenate((P,X),axis=1)

def normalize(X): return X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-12)

def signals(p, X, train_X, docs, train_docs, task):
    """Puntuación, margen, similitud al entrenamiento y cobertura léxica."""
    top=np.sort(p,axis=1)[:,-2:]; similarity=(normalize(X)@normalize(train_X).T).max(axis=1)
    if task=='text':
        vocab=set(t for d in train_docs for t in tokenize(d) if t not in STOP)
        coverage=np.array([sum(t in vocab for t in tokens)/len(tokens) if tokens else 0. for tokens in ([t for t in tokenize(d) if t not in STOP] for d in docs)])
    else: coverage=np.ones(len(docs))
    return np.column_stack((top[:,1],top[:,1]-top[:,0],similarity,coverage))

def accept(s, thresholds): return (s>=np.asarray(thresholds)).all(axis=1)

def calibrate(s,y,pred,negative_s,min_count=4,target=.9):
    """Maximiza cobertura con precisión empírica objetivo y cero negativos aceptados en calibración.
    Si no se encuentra configuración viable, abstención total. No garantiza generalización."""
    best=None
    for t in product((.5,.65,.8,.9,.95),(.0,.15,.3,.5),(.0,.15,.3,.45,.6,.75,.9),(.0,.25,.5,.75)):
        a=accept(s,t); n=int(a.sum())
        if n<min_count or accept(negative_s,t).any(): continue
        correct=int((a&(pred==y)).sum()); precision=correct/n
        if precision<target: continue
        key=(n,precision,*t)
        if best is None or key>best[0]: best=(key,t)
    return tuple(best[1]) if best else (1.01,0.,0.,0.)

def selective_metrics(p,y,s,neg_s,t):
    a=accept(s,t); pred=p.argmax(axis=1); correct=int((a&(pred==y)).sum()); n=int(a.sum()); neg=int(accept(neg_s,t).sum())
    return dict(n=len(y),accepted=n,accepted_correct=correct,coverage=n/len(y),selective_accuracy=correct/n if n else None,negative_count=len(neg_s),negative_accepted=neg,negative_rejection=1-neg/len(neg_s),top3_accuracy=float(np.mean(np.any(np.argsort(p,axis=1)[:,-min(3,p.shape[1]):]==y[:,None],axis=1))))
