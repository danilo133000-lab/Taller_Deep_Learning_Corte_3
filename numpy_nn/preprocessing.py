"""Vectorización de textos con Python estándar y NumPy."""
import re
import unicodedata
import numpy as np


def tokenize(text):
    text = unicodedata.normalize('NFC', text).casefold()
    return re.findall(r'[^\W_]+', text, flags=re.UNICODE)


class TextVectorizer:
    def __init__(self, mode='bow'):
        if mode not in ('bow', 'tfidf'):
            raise ValueError('mode debe ser bow o tfidf')
        self.mode = mode
        self.vocabulary = None

    def fit(self, texts):
        documents = [set(tokenize(t)) for t in texts]
        words = sorted(set().union(*documents))
        if not words:
            raise ValueError('Vocabulario vacío')
        self.vocabulary = {w: i for i, w in enumerate(words)}
        df = np.zeros(len(words))
        for doc in documents:
            for word in doc:
                df[self.vocabulary[word]] += 1
        self.idf = np.log((1 + len(documents)) / (1 + df)) + 1
        return self

    def transform(self, texts):
        if self.vocabulary is None:
            raise RuntimeError('Primero ejecutar fit')
        texts = list(texts)
        X = np.zeros((len(texts), len(self.vocabulary)), dtype=np.float64)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                idx = self.vocabulary.get(token)
                if idx is not None:
                    X[row, idx] += 1
        if self.mode == 'tfidf':
            X *= self.idf
            norm = np.linalg.norm(X, axis=1, keepdims=True)
            X /= np.where(norm == 0, 1, norm)
        return X

    def fit_transform(self, texts):
        texts = list(texts)
        return self.fit(texts).transform(texts)
