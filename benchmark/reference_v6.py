"""Trusted, standalone example. No imports from the project."""
import numpy as np
import re

def solve(train, labels, test, spec):
    if spec['kind']=='text':
        def tokenize(s):
            return re.findall(r'\w+',s.lower())
        vocab = {w:i for i,w in enumerate(sorted({w for s in train for w in tokenize(s)}))}
        def counts(items):
            x=np.zeros((len(items),len(vocab)))
            for i,s in enumerate(items):
                for w in tokenize(s):
                    if w in vocab:
                        x[i,vocab[w]]+=1
            return x
        x,z=counts(train),counts(test)
        if spec['representation']=='incidence':
            x,z=(x>0).astype(float),(z>0).astype(float)
        elif spec['representation']=='tfidf':
            idf=np.log((1+len(x))/(1+(x>0).sum(axis=0)))+1
            x,z=x*idf,z*idf
            x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
            z=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
    else:
        eye=np.eye(spec['alphabet_size'])
        x=eye[np.asarray(train,dtype=int)].reshape(len(train),-1)
        z=eye[np.asarray(test,dtype=int)].reshape(len(test),-1)
    y=np.asarray(labels,dtype=int); k=spec['classes']; rng=np.random.default_rng(spec['seed'])
    w=rng.normal(0,np.sqrt(2/x.shape[1]),(x.shape[1],32)); b=np.zeros(32)
    v=rng.normal(0,np.sqrt(2/32),(32,k)); c=np.zeros(k)
    def forward(a):
        h=np.maximum(a@w+b,0); logits=h@v+c
        e=np.exp(logits-logits.max(axis=1,keepdims=True)); return h,e/e.sum(axis=1,keepdims=True)
    losses=[]
    for step in range(401):
        h,p=forward(x)
        losses.append(float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-15)).mean()))
        if step==400:
            break
        g=p.copy(); g[np.arange(len(y)),y]-=1; g/=len(y)
        dh=(g@v.T)*(h>0); dw=x.T@dh; dv=h.T@g
        w-=.15*dw; b-=.15*dh.sum(axis=0); v-=.15*dv; c-=.15*g.sum(axis=0)
    return {'train_proba':forward(x)[1], 'test_proba':forward(z)[1], 'loss_history':losses}
