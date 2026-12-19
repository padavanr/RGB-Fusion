"""Editable IK pivot layer: same correction in viewer and FBX bake."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from mocap.retarget import animation_layers as al, contact_lock as cl, prop_motion as pm, pivot_layers as pv
if __package__:
    from .test_full_body_ik import _rig
else:
    from test_full_body_ik import _rig


class PivotLayer(TestCase):
    def setUp(self):
        self.a=dict(_rig(),frames=12)
        self.m=np.tile(np.eye(4),(12,len(self.a['names'])+1,1,1))
        self.base=dict(version=1,layers=[],contacts=cl.settings(30.,feet=False,grip=False))
        self.prop=dict(kind='staff', motion='follow', keys=[[0,'both_right']], diameter_mm=32.,
                       length_cm=90., spacing_cm=25., angles=[0.,0.,0.], offset_cm=[0.]*3,stabilize=False)

    def layer(self,target='RightHand',offset=(4.,0.,0.),move=(0.,4.,0.),angle=(0.,0.,0.)):
        return dict(name='Pivot',weight=1.,mute=False,pivot=dict(target=target,offset_cm=list(offset),
                    preserve_feet=True),keys={pv.MOVE:[[0,0.,0.,0.],[5,*move],[11,0.,0.,0.]],
                                             pv.TURN:[[0,0.,0.,0.],[5,*angle],[11,0.,0.,0.]]})

    def test_exact_pivot_algebra(self):
        r=pm._rotation([0.,0.,90.])
        old=np.array([.3,1.,.2]); d=np.array([.04,.02,-.10]); offset=np.array([12.,-8.,3.])
        n,b=pv.transform(old,np.eye(3),offset,d,r)
        np.testing.assert_allclose(n+b@(offset*.01),old+offset*.01+d,atol=1.e-10)

    def test_rotation_keeps_point_in_place_and_uses_same_bake_as_preview(self):
        p=dict(self.base,layers=[self.layer(move=(0.,0.,0.),angle=(0.,0.,25.))])
        al.validate(p,12,self.a['roles'])
        with patch.object(cl,'frames_for',return_value=self.m):
            posed=al.preview_frame(self.m[5],5,self.a,p)
            curves=al._resolved(self.m,np.arange(12),self.a,p)
            baked=al._pose(self.m[5],5,self.a,{k:v[5] for k,v in curves.items()})
        np.testing.assert_allclose(posed,baked,atol=1.e-9)
        spec=p['layers'][0]['pivot']
        goal=pv.world_point(spec,self.m[5],self.a,None,5)
        np.testing.assert_allclose(pv.world_point(spec,posed,self.a,None,5),goal,atol=1.e-5)
        self.assertNotEqual(float(np.linalg.norm(posed-self.m[5])),0.)
        for r in ('LeftFoot','RightFoot'):
            a=self.a['roles'][r]
            np.testing.assert_allclose(posed[a],self.m[5,a],atol=1.e-8)

    def test_pelvis_edit_preserves_both_ankle_targets(self):
        p=dict(self.base,layers=[self.layer(target='Hips',move=(2.,-4.,0.),angle=(0.,0.,5.))])
        al.validate(p,12,self.a['roles'])
        with patch.object(cl,'frames_for',return_value=self.m):
            posed=al.preview_frame(self.m[5],5,self.a,p)
            curves=al._resolved(self.m,np.arange(12),self.a,p)
        baked=al._pose(self.m[5],5,self.a,{k:v[5] for k,v in curves.items()})
        np.testing.assert_allclose(posed,baked,atol=1.e-9)
        for role in ('LeftFoot','RightFoot'):
            i=self.a['roles'][role]
            np.testing.assert_allclose(posed[i] @ self.a['bind'][i],self.a['bind'][i],atol=1.e-7)
        hip=self.a['roles']['Hips']
        self.assertGreater(np.linalg.norm(posed[hip]-np.eye(4)),.01)

    def test_manual_pin_wins(self):
        p=deepcopy(self.base); p['layers']=[self.layer(target='RightFoot')]
        cl.override(p['contacts'],'RightFoot',0,12,'pin',self.a['bind'][self.a['roles']['RightFoot']])
        q=dict(p,layers=[])
        with patch.object(cl,'frames_for',return_value=self.m):
            np.testing.assert_array_equal(al.preview_frame(self.m[5],5,self.a,p),al.preview_frame(self.m[5],5,self.a,q))

    def test_prop_pivot_and_muting_invalidate_cached_transform(self):
        layer=self.layer('Prop',(0.,40.,0.),(0.,2.,0.),(0.,0.,8.))
        p=dict(self.base,prop=self.prop,layers=[layer]); q=dict(p,layers=[])
        al.validate(p,12,self.a['roles'])
        with patch.object(cl,'frames_for',return_value=self.m):
            base=al.preview_frame(self.m[5],5,self.a,q)
            old=pm.transform(base,5,self.a,p['prop']).copy()
            correction=al.preview_frame(self.m[5],5,self.a,p)
            changed=pm.transform(correction,5,self.a,p['prop']).copy()
            self.assertGreater(np.linalg.norm(changed-old),.0001)
            layer['mute']=True
            off=al.preview_frame(self.m[5],5,self.a,p)
            np.testing.assert_array_equal(base,off)
            np.testing.assert_array_equal(old,pm.transform(off,5,self.a,p['prop']))

    def test_prop_pivot_does_not_attach_free_prop(self):
        from mocap.prop_ui import release_at
        p=dict(self.base,prop=release_at(self.prop,8,12,resting=False),
               layers=[self.layer('Prop',move=(0.,0.,0.),angle=(0.,0.,0.))])
        p['layers'][0]['keys'][pv.MOVE]=[[0,0.,0.,0.],[8,0.,0.,0.],[11,0.,30.,0.]]
        q=dict(p,layers=[])
        with patch.object(cl,'frames_for',return_value=self.m):
            got=al.preview_frame(self.m[10],10,self.a,p)
            prop=pm.transform(got,10,self.a,p['prop']).copy()
            baseline=al.preview_frame(self.m[10],10,self.a,q)
            np.testing.assert_array_equal(prop,pm.transform(baseline,10,self.a,q['prop']))

    def test_profile_cannot_add_pivot_keys_to_wrong_layer(self):
        layer=self.layer()
        del layer['pivot']
        with self.assertRaises(ValueError):
            al.validate(dict(self.base,layers=[layer]),12,self.a['roles'])
