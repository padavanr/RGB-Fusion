from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from mocap.retarget import animation_layers as al,contact_lock as cl,pivot_layers as pv
from mocap.retarget.layer_weight import weight_at,weighted_layers
if __package__:
    from .test_full_body_ik import _rig
else:
    from test_full_body_ik import _rig


class LayerWeightTests(TestCase):
    def setUp(self):
        self.a=dict(_rig(),frames=13)
        self.m=np.tile(np.eye(4),(13,len(self.a['names'])+1,1,1))
        self.base=dict(version=1,layers=[],contacts=cl.settings(30.,feet=False,grip=False))
        self.keys=[[2,0.],[6,1.],[10,0.]]

    def layer(self,channels):
        return dict(name='Correction',weight=.92,mute=False,keys=channels,weight_keys=deepcopy(self.keys))

    def test_scalar_batch_and_endpoint_hold(self):
        l=self.layer({})
        sample=np.arange(13)
        expected=[0.,0.,0.,.15625,.5,.84375,1.,.84375,.5,.15625,0.,0.,0.]
        np.testing.assert_array_equal(weight_at(l,sample),expected)
        np.testing.assert_array_equal([weight_at(l,f) for f in sample],expected)
        self.assertEqual(weight_at(dict(weight=.3),6),.3)

    def test_same_weights_in_fk_ik_and_export(self):
        orig=dict(name='Other layer',weight=1.,mute=False,keys={'Hips':[[0,0.,0.,9.]]})
        p=dict(self.base,layers=[orig,self.layer({'Root':[[0,0.,0.,4.]],'RightHandIK':[[0,0.,3.,0.]]})])
        base=dict(p,layers=[orig])
        al.validate(p,13,self.a['roles'])
        with patch.object(cl,'frames_for',return_value=self.m):
            curves=al._resolved(self.m,np.arange(13),self.a,p)
            for f,mix in ((2,0),(4,.5),(6,1),(8,.5),(10,0)):
                preview=al.preview_frame(self.m[f],f,self.a,p)
                static=deepcopy(p)
                static['layers'][-1].pop('weight_keys')
                static['layers'][-1]['weight']=mix
                np.testing.assert_allclose(preview,al.preview_frame(self.m[f],f,self.a,static),atol=1.e-10)
                baked=al._pose(self.m[f],f,self.a,{k:v[f] for k,v in curves.items()})
                np.testing.assert_allclose(preview,baked,atol=1.e-10)
                if mix==0:
                    np.testing.assert_array_equal(preview,al.preview_frame(self.m[f],f,self.a,base))

    def test_pivot_uses_influence_without_changing_key(self):
        l=self.layer({pv.MOVE:[[0,0.,4.,0.]]})
        l['pivot']=dict(target='RightHand',offset_cm=[3.,0.,0.],preserve_feet=True)
        p=dict(self.base,layers=[l])
        f0=pv.world_point(l['pivot'],self.m[0],self.a,None,0)
        with patch.object(cl,'frames_for',return_value=self.m):
            for f,dy in [(2,0.),(4,.02),(6,.04),(8,.02),(10,0.)]:
                pose=al.preview_frame(self.m[f],f,self.a,p)
                f1=pv.world_point(l['pivot'],pose,self.a,None,f)
                np.testing.assert_allclose(f1-f0,[0.,dy,0.],atol=1.e-6)
        self.assertEqual(l['keys'][pv.MOVE],[[0,0.,4.,0.]])

    def test_linked_neural_correction_follows_source(self):
        src=self.layer({'Root':[[0,10.,0.,0.]]})
        generated=dict(name='Neural',follows_previous=True,weight=1.,mute=False,
                       keys={'Root':[[0,0.,2.,0.]]})
        p=dict(self.base,layers=[src,generated])
        np.testing.assert_allclose(al._deltas(p,4)['Root'],[.05,.01,0.])
        self.assertEqual(al._deltas(p,2),{})
        src['mute']=True
        self.assertEqual(al._deltas(p,6),{})
        self.assertNotIn('_weight_driver',generated)

    def test_rejects_bad_weight_key_records(self):
        l=self.layer({})
        p=dict(self.base,layers=[l])
        for bad in ([[3,0.],[3,1.]],[[13,.5]],[[0,-.1]],[[2,float('nan')]],[[2,True]],'bad'):
            l['weight_keys']=bad
            with self.assertRaises(ValueError):al.validate(p,13,self.a['roles'])
