"""Entrenamiento reproducible de MLP V1 con NumPy, sin cambiar V1-V3."""
from dataclasses import dataclass
import numpy as np
from .network import MLP
from .losses import cross_entropy


@dataclass(frozen=True)
class Config:
    name: str
    optimizer: str = 'sgd'
    lr: float = .1
    batch: int = 0  # 0: lote completo
    l2: float = 0.
    hidden: int = 32
    epochs: int = 160
    patience: int = 20  # 0: no detener antes
    min_delta: float = 1e-5
    clip: float = 5.


class Adam:
    """Adam con estado persistente y corrección de sesgo por actualización."""
    def __init__(self, lr=.001, beta1=.9, beta2=.999, eps=1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.t = 0
        self.state = {}

    def step(self, layers):
        self.t += 1
        for i, layer in enumerate(layers):
            for name in ('W', 'b'):
                p, g = getattr(layer, name), getattr(layer, 'd'+name)
                m, v = self.state.get((i,name), (np.zeros_like(p), np.zeros_like(p)))
                m = self.beta1*m + (1-self.beta1)*g
                v = self.beta2*v + (1-self.beta2)*g*g
                mh = m/(1-self.beta1**self.t)
                vh = v/(1-self.beta2**self.t)
                p -= self.lr*mh/(np.sqrt(vh)+self.eps)
                self.state[i,name] = m,v


def snapshot(model):
    return [(l.W.copy(), l.b.copy()) for l in model.layers]


def restore(model, weights):
    for l,(w,b) in zip(model.layers,weights):
        l.W[...] = w; l.b[...] = b


def regularized_loss(model, X, y, l2):
    return cross_entropy(model.forward(X), y) + .5*l2*sum(float(np.sum(l.W*l.W)) for l in model.layers)


def gradients(model, X, y, l2):
    model.backward(model.forward(X),y)
    for l in model.layers:
        l.dW += l2*l.W  # no regularizar sesgos


def clip_gradients(layers, limit):
    norm = float(np.sqrt(sum(np.sum(l.dW**2)+np.sum(l.db**2) for l in layers)))
    if not np.isfinite(norm):
        raise FloatingPointError('Gradiente no finito')
    if limit and norm > limit:
        for l in layers:
            l.dW *= limit/norm; l.db *= limit/norm
    return norm


def train(X, y, Xv, yv, classes, cfg, seed):
    from .optimizers import SGD
    X,Xv = np.asarray(X,dtype=float),np.asarray(Xv,dtype=float)
    y,yv = np.asarray(y),np.asarray(yv)
    if (X.ndim!=2 or Xv.ndim!=2 or X.shape[1]!=Xv.shape[1] or X.shape[1]==0
        or not len(X) or not len(Xv) or y.shape!=(len(X),) or yv.shape!=(len(Xv),)
        or y.dtype.kind not in 'iu' or yv.dtype.kind not in 'iu'
        or np.any(y<0) or np.any(y>=classes) or np.any(yv<0) or np.any(yv>=classes)
        or not np.isfinite(X).all() or not np.isfinite(Xv).all()):
        raise ValueError('Datos o dimensiones inválidos')
    if cfg.optimizer not in ('sgd','adam') or cfg.lr<=0 or cfg.l2<0 or cfg.batch<0 or cfg.epochs<1 or cfg.patience<0 or cfg.clip<0:
        raise ValueError('Configuración inválida')
    model=MLP(X.shape[1],cfg.hidden,classes,seed=seed)
    opt=Adam(cfg.lr) if cfg.optimizer=='adam' else SGD(cfg.lr)
    rng=np.random.default_rng(seed+1000)
    best=float('inf'); best_epoch=0; wait=0; history=[]; weights=None
    for epoch in range(cfg.epochs+1):
        tl=cross_entropy(model.forward(X),y); vl=cross_entropy(model.forward(Xv),yv)
        objective=tl+.5*cfg.l2*sum(float(np.sum(l.W*l.W)) for l in model.layers)
        if not np.isfinite([tl,vl,objective]).all(): raise FloatingPointError('Pérdida no finita')
        history.append(dict(epoch=epoch,train_loss=tl,validation_loss=vl,train_objective=objective))
        # Guardar el mínimo real; paciencia se basa en mejoras significativas.
        if vl < best:
            significant=best-vl>cfg.min_delta
            best=vl; best_epoch=epoch; weights=snapshot(model)
            wait=0 if significant else wait+1
        else: wait+=1
        if epoch==cfg.epochs or (cfg.patience and wait>=cfg.patience): break
        order=rng.permutation(len(X)); batch=cfg.batch or len(X)
        for start in range(0,len(X),batch):
            idx=order[start:start+batch]
            gradients(model,X[idx],y[idx],cfg.l2)
            clip_gradients(model.layers,cfg.clip)
            opt.step(model.layers)
    restore(model,weights)
    return model,history,best_epoch


def metrics(y,pred,n):
    y,pred=np.asarray(y),np.asarray(pred)
    cm=np.zeros((n,n),dtype=int); np.add.at(cm,(y,pred),1)
    tp=cm.diagonal(); denom=cm.sum(axis=0)+cm.sum(axis=1)
    f1=np.divide(2*tp,denom,out=np.zeros(n),where=denom!=0)
    return dict(accuracy=float(np.mean(y==pred)),f1_macro=float(f1.mean()),confusion_matrix=cm.tolist())


def selective(probs, threshold=.65, valid=None):
    probs=np.asarray(probs); pred=probs.argmax(axis=1)
    accept=probs.max(axis=1)>=threshold
    if valid is not None: accept &= np.asarray(valid,dtype=bool)
    return np.where(accept,pred,-1)
