import unittest
import numpy as np
from numpy_nn.activations import relu, softmax
from numpy_nn.losses import cross_entropy
from numpy_nn.network import MLP


class TestNetwork(unittest.TestCase):
    def test_activations(self):
        np.testing.assert_array_equal(relu(np.array([-2, 0, 3])), [0, 0, 3])
        p = softmax(np.array([[1000., 1001.], [-1000., -999.]]))
        self.assertTrue(np.isfinite(p).all())
        np.testing.assert_allclose(p.sum(axis=1), 1)

    def test_gradients(self):
        X = np.array([[0.2, 0.7], [0.8, -0.4], [-0.3, 0.6]])
        y = np.array([0, 1, 0])
        model = MLP(2, 3, 2)
        model.backward(model.forward(X), y)
        epsilon = 1e-5
        max_error = 0.0
        for layer in model.layers:
            for param, grad in [(layer.W, layer.dW), (layer.b, layer.db)]:
                numerical = np.zeros_like(param)
                for idx in np.ndindex(param.shape):
                    original = param[idx]
                    param[idx] = original + epsilon
                    plus = cross_entropy(model.forward(X), y)
                    param[idx] = original - epsilon
                    minus = cross_entropy(model.forward(X), y)
                    param[idx] = original
                    numerical[idx] = (plus - minus) / (2 * epsilon)
                max_error = max(max_error, float(np.max(np.abs(grad - numerical))))
                np.testing.assert_allclose(grad, numerical, atol=1e-6, rtol=1e-4)
        print(f'Error maximo de gradientes: {max_error:.3e}', flush=True)

    def test_xor(self):
        X = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
        y = np.array([0, 1, 1, 0])
        model = MLP(2, 8, 2)
        self.assertEqual(model.forward(X).shape, (4, 2))
        history = model.fit(X, y, epochs=1000, learning_rate=0.1)
        predictions = model.predict(X)
        self.assertTrue(np.isfinite(history).all())
        self.assertLess(history[-1], history[0])
        np.testing.assert_array_equal(predictions, y)
        for step in [0, 100, 250, 500, 1000]:
            print(f'Paso {step:4d} | Loss: {history[step]:.6f}', flush=True)
        print('Predicciones:', predictions, flush=True)
        print(f'Accuracy XOR: {np.mean(predictions == y):.2%}', flush=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
