import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from numpy_nn.network import MLP
from numpy_nn.features_v4 import TextFeatures, InternalWordFeatures
from numpy_nn.word_encoding import WordEncoder
from numpy_nn.persistence_v5 import Bundle, save_bundle, load_bundle, digest, write_json

class TestPersistenceV5(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.root=Path(self.temp.name)
    def tearDown(self): self.temp.cleanup()
    def text(self):
        docs=['disco hardware','programa software','red ip']; f=TextFeatures('tfidf',True).fit(docs); X=f.transform(docs)
        m=[MLP(X.shape[1],4,3,seed=i) for i in (1,2,3)]
        return Bundle('text',m,f,{'kind':'calibrated','thresholds':[0.,0.,0.,0.]},{},X,{'disco','hardware','programa','software','red','ip'})
    def test_roundtrip_ensemble(self):
        b=self.text(); docs=['disco hardware','red ip','zzz']; p,r=b.predict(docs)
        save_bundle(self.root,'text',b); q,s=load_bundle(self.root,'text').predict(docs)
        np.testing.assert_array_equal(p,q); self.assertEqual(r,s); self.assertEqual(s[-1]['decision'],'ABSTENCION')
    def test_no_retraining_or_vectorizer_fit(self):
        save_bundle(self.root,'text',self.text())
        with patch.object(MLP,'fit',side_effect=AssertionError('fit')),patch.object(TextFeatures,'fit',side_effect=AssertionError('fit')):
            load_bundle(self.root,'text').predict(['red ip'])
    def test_word_roundtrip_and_input(self):
        f=WordEncoder(); b=Bundle('suffix',[MLP(350,8,3)],f,{'kind':'pilot'},{})
        save_bundle(self.root,'suffix',b); loaded=load_bundle(self.root,'suffix'); np.testing.assert_array_equal(b.predict(['canci?'])[0],loaded.predict(['canci?'])[0])
        with self.assertRaises(ValueError): loaded.predict(['cancion'])
    def test_blocked_policy(self):
        f=InternalWordFeatures('completion'); b=Bundle('vowels',[MLP(735,8,5)],f,{'kind':'blocked'},{})
        save_bundle(self.root,'vowels',b); row=load_bundle(self.root,'vowels').predict(['c?sa'])[1][0]; self.assertEqual(row['decision'],'ABSTENCION'); self.assertNotIn('completed',row)
    def test_corruption(self):
        path=save_bundle(self.root,'text',self.text()); (path/'weights.npz').write_bytes(b'broken')
        with self.assertRaisesRegex(ValueError,'SHA-256'): load_bundle(self.root,'text')
    def test_shape_with_valid_hash(self):
        path=save_bundle(self.root,'text',self.text()); meta=json.loads((path/'metadata.json').read_text()); meta['dimensions'][0][1]+=1
        write_json(path/'metadata.json',meta); write_json(path/'manifest.json',{n:digest(path/n) for n in ('metadata.json','weights.npz')})
        with self.assertRaises(ValueError): load_bundle(self.root,'text')
    def test_no_overwrite(self):
        p=save_bundle(self.root,'text',self.text()); h=digest(p/'weights.npz')
        with self.assertRaises(FileExistsError): save_bundle(self.root,'text',self.text())
        self.assertEqual(h,digest(p/'weights.npz'))
    def test_invalid_id(self):
        with self.assertRaises(ValueError): load_bundle(self.root,'../other')
    def test_nan_not_saved(self):
        b=self.text(); b.models[0].layers[0].W[0,0]=np.nan
        with self.assertRaises(ValueError): save_bundle(self.root,'text',b)
        self.assertFalse((self.root/'text').exists())

if __name__=='__main__': unittest.main()
