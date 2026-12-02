"""Características léxicas y posicionales; vocabulario ajustado solo en train."""
from collections import Counter
import numpy as np
from .preprocessing import tokenize
from .word_encoding import WordEncoder


def text_tokens(text, bigrams=False):
    words=tokenize(text)
    return words+(['BIG:'+a+' '+b for a,b in zip(words,words[1:])] if bigrams else [])


class TextFeatures:
    def __init__(self, mode='bow', bigrams=False):
        self.mode=mode; self.bigrams=bigrams
    def fit(self, docs):
        counts=Counter(t for d in docs for t in set(text_tokens(d,self.bigrams)))
        self.vocabulary={t:i for i,t in enumerate(sorted(counts))}
        if not self.vocabulary: raise ValueError('Vocabulario vacío')
        self.idf=np.array([np.log((1+len(docs))/(1+counts[t]))+1 for t in self.vocabulary])
        return self
    def transform(self, docs):
        X=np.zeros((len(docs),len(self.vocabulary)))
        for i,d in enumerate(docs):
            for t,c in Counter(text_tokens(d,self.bigrams)).items():
                if t in self.vocabulary: X[i,self.vocabulary[t]]=c
        if self.mode=='tfidf':
            X*=self.idf
            X/=np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-12)
        return X


class InternalWordFeatures:
    """Secuencia de índices y one-hot sin perder caracteres ni ocultar la posición.
    Clasificación: relleno a derecha. Compleción: ventana centrada en máscara.
    """
    def __init__(self, mode, width=21):
        if mode not in ('semantic','completion') or width%2!=1 or width<3: raise ValueError('Modo/ancho inválido')
        self.mode=mode; self.width=width; self.symbols=WordEncoder.symbols
        self.vocabulary={c:i for i,c in enumerate(self.symbols)}
    def encode(self, word):
        word=word.strip().casefold()
        if not word or any(c not in WordEncoder.alphabet+'?' for c in word): raise ValueError('Palabra inválida')
        if self.mode=='semantic':
            if '?' in word or len(word)>self.width: raise ValueError('Palabra inválida o extensa')
            ids=[self.vocabulary[c] for c in word]+[0]*(self.width-len(word))
        else:
            if word.count('?')!=1 or word[0]=='?' or word[-1]=='?': raise ValueError('Se exige máscara interna')
            left,right=word.split('?'); h=self.width//2
            if len(left)>h or len(right)>h: raise ValueError('Palabra excede ventana')
            ids=[0]*(h-len(left))+[self.vocabulary[c] for c in left]+[1]+[self.vocabulary[c] for c in right]+[0]*(h-len(right))
        return np.array(ids,dtype=int)
    def fit(self, docs): return self
    def transform(self, docs):
        ids=np.stack([self.encode(d) for d in docs])
        return np.eye(len(self.symbols))[ids].reshape(len(docs),-1)
