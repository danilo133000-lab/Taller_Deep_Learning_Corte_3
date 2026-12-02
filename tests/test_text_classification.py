import unittest
import numpy as np
from numpy_nn.preprocessing import TextVectorizer, tokenize
from tasks.text_classification import load_data, metrics, train_candidate, ROOT


class TestTextClassification(unittest.TestCase):
    def test_tokenizer(self):
        self.assertEqual(tokenize('¡RED, conexión IP!'), ['red','conexión','ip'])

    def test_bow(self):
        v = TextVectorizer('bow').fit(['red red ip', 'ram'])
        X = v.transform(['red red desconocida', 'desconocida'])
        self.assertEqual(X.shape, (2,3))
        self.assertEqual(X[0,v.vocabulary['red']], 2)
        self.assertFalse(X[1].any())
        self.assertNotIn('desconocida', v.vocabulary)

    def test_tfidf(self):
        v = TextVectorizer('tfidf').fit(['red ip','red ram'])
        self.assertGreater(v.idf[v.vocabulary['ip']], v.idf[v.vocabulary['red']])
        X = v.transform(['red ip','desconocida'])
        self.assertTrue(np.isfinite(X).all())
        np.testing.assert_allclose(np.linalg.norm(X, axis=1), [1,0])

    def test_metrics(self):
        result = metrics(np.array([0,1,2]), np.array([0,1,2]))
        self.assertEqual(result['accuracy'], 1)
        self.assertEqual(result['f1_macro'], 1)
        np.testing.assert_array_equal(result['confusion_matrix'], np.eye(3))

    def test_training(self):
        data = load_data(ROOT/'datasets/pilot/soporte_textos.csv')
        self.assertEqual([len(data[s][0]) for s in data], [60,12,12])
        for mode in ('bow','tfidf'):
            model, v, report = train_candidate(data, mode, epochs=100)
            history = report['history']
            self.assertLess(history[-1]['train_loss'], history[0]['train_loss'])
            self.assertTrue(np.isfinite([h['validation_loss'] for h in history]).all())
            p = model.predict_proba(v.transform(data['validation'][0]))
            self.assertEqual(p.shape, (12,3))
            np.testing.assert_allclose(p.sum(axis=1), 1)
            self.assertGreater(report['validation']['accuracy'], 1/3)


if __name__ == '__main__':
    unittest.main()
