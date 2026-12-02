import numpy as np


class Dense:
    def __init__(self, n_inputs, n_outputs, rng):
        self.W = rng.normal(0, np.sqrt(2 / n_inputs), (n_inputs, n_outputs))
        self.b = np.zeros((1, n_outputs))

    def forward(self, X):
        self.X = X
        return X @ self.W + self.b

    def backward(self, grad):
        self.dW = self.X.T @ grad
        self.db = np.sum(grad, axis=0, keepdims=True)
        return grad @ self.W.T
