"""Codificación posicional de palabras con índices enteros y one-hot."""
import numpy as np
import unicodedata


class WordEncoder:
    alphabet = 'abcdefghijklmnopqrstuvwxyzáéíóúüñ'
    PAD, MASK = 0, 1
    symbols = ('<PAD>', '?', *alphabet)

    def __init__(self, width=10):
        if not isinstance(width, int) or width < 1:
            raise ValueError('width debe ser entero positivo')
        self.width = width
        self.vocabulary = {c: i for i, c in enumerate(self.symbols)}

    def encode(self, word):
        word = unicodedata.normalize('NFC', word.strip().lower())
        if not word or any(c not in self.alphabet + '?' for c in word):
            raise ValueError('Palabra vacía o carácter no permitido')
        if word.count('?') > 1 or ('?' in word and not word.endswith('?')):
            raise ValueError('Solo se permite una máscara al final')
        ids = [self.vocabulary[c] for c in word[-self.width:]]
        return np.array([self.PAD]*(self.width-len(ids))+ids, dtype=np.int64)

    def one_hot(self, sequences):
        ids = np.asarray(sequences)
        if ids.ndim != 2 or ids.shape[1] != self.width or ids.dtype.kind not in 'iu':
            raise ValueError('Se esperan matrices de índices enteros (N, width)')
        if np.any(ids < 0) or np.any(ids >= len(self.symbols)):
            raise ValueError('Índice fuera del alfabeto')
        return np.eye(len(self.symbols), dtype=np.float64)[ids].reshape(len(ids), self.width*len(self.symbols))

    def transform(self, words):
        return self.one_hot(np.array([self.encode(w) for w in words], dtype=np.int64).reshape(-1,self.width))
