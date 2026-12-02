import unittest
import numpy as np
from numpy_nn.word_encoding import WordEncoder
from tasks.encoded_words import ROOT, LABELS, load_data, input_word, features, train_task, validate_split_encodings


class TestEncodedWords(unittest.TestCase):
    def test_integer_encoding(self):
        enc = WordEncoder(5)
        np.testing.assert_array_equal(enc.encode('Gató?'), [8,2,21,31,1])
        np.testing.assert_array_equal(enc.encode('a'), [0,0,0,0,2])
        self.assertEqual(enc.encode('largamente').shape, (5,))

    def test_one_hot(self):
        enc = WordEncoder(5)
        X = enc.transform(['gato','gat?'])
        self.assertEqual(X.shape,(2,175))
        np.testing.assert_array_equal(X.reshape(2,5,35).sum(axis=2),np.ones((2,5)))
        np.testing.assert_array_equal(X.reshape(2,5,35).argmax(axis=2)[1],enc.encode('gat?'))

    def test_invalid_inputs(self):
        enc=WordEncoder()
        for w in ('','a?b','a??','a1'):
            with self.assertRaises(ValueError): enc.encode(w)
        with self.assertRaises(ValueError): enc.one_hot(np.full((1,10),999))

    def test_disjoint_splits(self):
        data=load_data(ROOT/'datasets/pilot/palabras_codificadas.csv')
        for task,splits in data.items():
            self.assertEqual([len(v[0]) for v in splits.values()],[36,12,12])
            validate_split_encodings(task,splits,WordEncoder())
            for words,y in splits.values():
                np.testing.assert_array_equal(np.bincount(y),np.full(3,len(words)//3))

    def test_mask(self):
        enc=WordEncoder()
        self.assertEqual(input_word('completion','canción'),'canció?')
        self.assertEqual(enc.encode(input_word('completion','canción'))[-1],enc.MASK)
        self.assertEqual(input_word('classification','cantar'),'cantar')

    def test_training(self):
        data=load_data(ROOT/'datasets/pilot/palabras_codificadas.csv')
        for task,splits in data.items():
            model,enc,h,val=train_task(task,splits,epochs=100)
            self.assertLess(h[-1]['train_loss'],h[0]['train_loss'])
            self.assertTrue(np.isfinite([a['validation_loss'] for a in h]).all())
            self.assertGreater(val['accuracy'],1/3)
            p=model.predict_proba(features(task,splits['validation'][0],enc))
            self.assertEqual(p.shape,(12,len(LABELS[task])))
            np.testing.assert_allclose(p.sum(axis=1),1)


if __name__=='__main__': unittest.main()
