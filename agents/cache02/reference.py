"""Reference for the agent's numeric-input contract; not an LLM response."""
import numpy as np

def solve(train, labels, test, spec):
    x=np.asarray(train,float); z=np.asarray(test,float); y=np.asarray(labels,int)
    rng=np.random.default_rng(spec['seed']); h=spec['hidden']; k=spec['classes']
    w=rng.normal(0,np.sqrt(2/x.shape[1]),(x.shape[1],h)); b=np.zeros(h)
    v=rng.normal(0,np.sqrt(2/h),(h,k)); c=np.zeros(k)
    def forward(a):
        u=np.maximum(a@w+b,0); l=u@v+c; e=np.exp(l-l.max(1,keepdims=True)); return u,e/e.sum(1,keepdims=True)
    losses=[]
    for i in range(spec['epochs']+1):
        u,p=forward(x); losses.append(float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-15)).mean()))
        if i==spec['epochs']: break
        g=p.copy(); g[np.arange(len(y)),y]-=1; g/=len(y)
        d=(g@v.T)*(u>0); dw=x.T@d; dv=u.T@g
        w-=spec['lr']*dw; b-=spec['lr']*d.sum(0); v-=spec['lr']*dv; c-=spec['lr']*g.sum(0)
    return dict(train_proba=forward(x)[1],test_proba=forward(z)[1],loss_history=losses,state=dict(W1=w,b1=b,W2=v,b2=c))
