import unittest
import numpy as np
from numpy_nn.network import MLP
from numpy_nn.losses import cross_entropy
from numpy_nn.advanced import Adam,Config,train,regularized_loss,gradients,clip_gradients,selective
from numpy_nn.features_v4 import TextFeatures,InternalWordFeatures
from tasks.advanced_evaluation import ROOT,TASKS,load_data,metrics,nearest

class TestAdvancedV4(unittest.TestCase):
    def test_adam_two_updates(self):
        model=MLP(2,3,2,seed=7); layer=model.hidden; layer.W[:]=1.; layer.b[:]=1.
        opt=Adam(.01)
        for g in (2.,-1.):
            layer.dW=np.full_like(layer.W,g);layer.db=np.full_like(layer.b,g);opt.step([layer])
        m=(.9*.2-.1)/(1-.9**2);v=(.999*.004+.001)/(1-.999**2)
        expected=1-.01*2/(2+1e-8)-.01*m/(np.sqrt(v)+1e-8)
        np.testing.assert_allclose(layer.W,expected,atol=1e-12);np.testing.assert_allclose(layer.b,expected,atol=1e-12);self.assertEqual(opt.t,2)

    def test_regularized_gradients(self):
        model=MLP(3,4,3,seed=12);X=np.array([[.2,.5,1.],[1.,-.1,.4],[-.4,.3,.9]]);y=np.array([0,1,2]);l2=.03
        gradients(model,X,y,l2)
        for l in model.layers:
            for p in ('W','b'):
                values=getattr(l,p);analytic=getattr(l,'d'+p).copy()
                for idx in np.ndindex(values.shape):
                    orig=values[idx];eps=1e-6
                    values[idx]=orig+eps;a=regularized_loss(model,X,y,l2)
                    values[idx]=orig-eps;b=regularized_loss(model,X,y,l2)
                    values[idx]=orig
                    self.assertAlmostEqual(analytic[idx],(a-b)/(2*eps),places=6)

    def test_clip(self):
        m=MLP(2,3,2);gradients(m,np.eye(2),np.array([0,1]),.1)
        clip_gradients(m.layers,.05)
        norm=np.sqrt(sum(np.sum(l.dW**2)+np.sum(l.db**2) for l in m.layers));self.assertLessEqual(norm,.0500000001)

    def test_early_stop_restore(self):
        X=np.array([[0,0],[0,1],[1,0],[1,1]],float);y=np.array([0,1,1,0]);yv=1-y
        cfg=Config('test',optimizer='adam',lr=.03,batch=3,epochs=100,patience=5)
        m,h,e=train(X,y,X,yv,2,cfg,42)
        self.assertLess(h[-1]['epoch'],cfg.epochs)
        self.assertEqual(e,int(np.argmin([r['validation_loss'] for r in h])))
        self.assertAlmostEqual(cross_entropy(m.forward(X),yv),h[e]['validation_loss'],places=12)

    def test_reproducibility_minibatch(self):
        X=np.array([[0,0],[0,1],[1,0],[1,1]],float);y=np.array([0,1,1,0]);cfg=Config('test',optimizer='adam',lr=.02,batch=3,epochs=120,patience=0)
        a,h,_=train(X,y,X,y,2,cfg,42);b,g,_=train(X,y,X,y,2,cfg,42)
        self.assertEqual(h,g);np.testing.assert_array_equal(a.predict(X),b.predict(X));self.assertLess(h[-1]['train_loss'],h[0]['train_loss'])

    def test_features_train_only(self):
        f=TextFeatures('tfidf',True).fit(['el equipo no arranca','el equipo arranca'])
        X=f.transform(['palabra desconocida','el equipo no arranca'])
        self.assertFalse(X[0].any());self.assertNotIn('desconocida',f.vocabulary);self.assertIn('BIG:no arranca',f.vocabulary);self.assertAlmostEqual(np.linalg.norm(X[1]),1.)

    def test_internal_mask(self):
        f=InternalWordFeatures('completion');a=f.encode('c?sa');b=f.encode('p?so');self.assertEqual(a[10],1);self.assertEqual(b[10],1)
        X=f.transform(['c?sa','p?so']);self.assertEqual(X.shape,(2,735));np.testing.assert_array_equal(X.reshape(2,21,35).sum(axis=2),np.ones((2,21)))
        for word in ('?asa','cas?','ca??','casa','c?9a'):
            with self.assertRaises(ValueError): f.encode(word)

    def test_dataset_integrity(self):
        expected={'text':(72,24,36),'semantic':(90,30,36),'completion':(100,40,50)}
        for task in TASKS:
            data,digest=load_data(task,ROOT/'datasets/advanced');self.assertEqual(len(digest),64)
            self.assertEqual(tuple(len(x) for x,y in data.values()),expected[task])
            for x,y in data.values(): self.assertEqual(len(set(np.bincount(y))),1)

    def test_abstention(self):
        p=np.array([[.9,.1],[.6,.4],[.99,.01]])
        np.testing.assert_array_equal(selective(p,.65,[True,True,False]),[0,-1,-1])

    def test_invalid_inputs(self):
        cfg=Config('test');X=np.eye(2);y=np.array([0,1])
        for a,b in ((np.array([[np.nan,0],[0,1]]),y),(X,np.array([0,2])),(X,np.array([0.,1.]))):
            with self.assertRaises(ValueError):train(a,b,X,y,2,cfg,42)

    def test_baselines_metrics(self):
        y=np.array([0,1,2]);X=np.eye(3)
        np.testing.assert_array_equal(nearest(X,y,X),y);self.assertEqual(metrics(y,y,3)['f1_macro'],1.)
