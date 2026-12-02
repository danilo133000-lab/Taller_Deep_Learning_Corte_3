import numpy as np
from .activations import softmax


def cross_entropy(logits, y):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return float(-np.mean(log_probs[np.arange(len(y)), y]))


def cross_entropy_gradient(logits, y):
    grad = softmax(logits)
    grad[np.arange(len(y)), y] -= 1
    return grad / len(y)
