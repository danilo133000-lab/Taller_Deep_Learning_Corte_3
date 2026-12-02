import numpy as np
from .activations import relu, relu_derivative, softmax
from .layers import Dense
from .losses import cross_entropy, cross_entropy_gradient
from .optimizers import SGD


class MLP:
    def __init__(self, n_inputs, n_hidden, n_outputs, seed=42):
        rng = np.random.default_rng(seed)
        self.hidden = Dense(n_inputs, n_hidden, rng)
        self.output = Dense(n_hidden, n_outputs, rng)
        self.layers = [self.hidden, self.output]

    def forward(self, X):
        self.z1 = self.hidden.forward(X)
        return self.output.forward(relu(self.z1))

    def backward(self, logits, y):
        grad = cross_entropy_gradient(logits, y)
        grad = self.output.backward(grad)
        self.hidden.backward(grad * relu_derivative(self.z1))

    def fit(self, X, y, epochs=1000, learning_rate=0.1):
        optimizer = SGD(learning_rate)
        history = []
        for _ in range(epochs):
            logits = self.forward(X)
            loss = cross_entropy(logits, y)
            if not np.isfinite(loss):
                raise FloatingPointError('Perdida no finita')
            history.append(loss)
            self.backward(logits, y)
            optimizer.step(self.layers)
        history.append(cross_entropy(self.forward(X), y))
        if not np.isfinite(history[-1]):
            raise FloatingPointError('Perdida final no finita')
        return np.array(history)

    def predict_proba(self, X):
        return softmax(self.forward(X))

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)
