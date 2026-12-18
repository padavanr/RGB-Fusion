"""The independent item joint must not inherit hand or root motion twice."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from mocap.retarget import animation_layers as layers, prop_export, prop_motion
from mocap.retarget.grip_subframes import _matrix
from mocap.retarget.mapping import A
if __package__:
    from .test_full_body_ik import _rig
else:
    from test_full_body_ik import _rig


class JointTest(unittest.TestCase):
    def test_native_units_and_moving_root(self):
        axes = np.eye(4)
        axes[:3,:3] = A
        item = np.tile(np.eye(4),(4,1,1))
        item[:,:3,3] = np.array([[.25,1.3,-.4],[.3,1.2,-.4],[.35,.8,-.4],[.4,.15,-.4]])
        item[:,:3,:3] = _matrix(layers._rotation([[0.,45.,v] for v in [130.,170.,200.,240.]]))
        native = np.tile(np.eye(4),(4,1,1))
        native[:,:3,:3] = _matrix(layers._rotation([[t,45.,0.] for t in (0.,25.,50.,75.)]))
        native[:,1,3] = [1.,1.4,1.6,1.8]
        rest = np.eye(4)
        rest[:3,:3] = A
        rest[:3,3] = [.4,17.,-.2]
        for units in (.01,1.):
            root = axes @ native @ np.diag([units]*3+[1.])
            p,q = prop_export._joint_tracks(item,root,rest,units)
            self.assertTrue(np.all(np.sum(q[1:]*q[:-1],axis=1)>0.))
            local = np.tile(np.eye(4),(len(item),1,1))
            local[:,:3,:3] = _matrix(q)
            local[:,:3,3] = p
            actual = axes.T @ root @ np.linalg.inv(rest) @ local
            actual[:,:3,:3] /= units
            np.testing.assert_allclose(actual,item,atol=1.e-10)

    def test_moving_parent_is_cancelled_between_keys_after_release(self):
        motion = np.tile(np.eye(4),(2,1,1))
        motion[:,0,3] = 1.
        values = np.array([[100.,0.,0.,0.,0.,0.],[0.,0.,100.,0.,-90.,0.]])
        extra = prop_export._joint_frames(motion,values,.01)
        self.assertIn(.5,extra)
        p,r = prop_export._joint_between(motion,values,np.array([.5]))
        halfway = _matrix(layers._rotation([[0.,45.,0.]]))[0]
        np.testing.assert_allclose(halfway@p[0],[100.,0.,0.],atol=1.e-8)
        np.testing.assert_allclose(halfway@r[0],np.eye(3),atol=1.e-8)
        self.assertEqual(len(prop_export._joint_frames(motion,np.zeros((2,6)),1.)),0)

    def test_sampler_combines_grip_and_flight_keys_even_without_mesh(self):
        values = np.array([[0.,0.,0.,0.,0.,0.],[0.,0.,0.,20.,30.,50.]])
        motion = np.tile(np.eye(4),(2,1,1))
        motion[:,:3,:3] = _matrix(layers._rotation(values[:,3:6]))
        def grip(data):
            self.assertIs(data[None],values)
            return {None:(np.array([.5,.5625]),None),'RightHand':('existing',)}
        with patch('mocap.retarget.grip_subframes._euler',side_effect=lambda r,ref:ref):
            for refine in (None,grip):
                result = prop_export.joint_sampler('RGB_Prop',motion,refine,1.)({'RGB_Prop':values})
                times,angles,locations = result['RGB_Prop']
                self.assertNotIn(None,result)
                self.assertIn(.5,times)
                self.assertTrue(np.all(np.diff(times)>0))
                self.assertEqual(angles.shape,locations.shape)
                if refine:
                    self.assertIn(.5625,times)
                    self.assertEqual(result['RightHand'],('existing',))

    def test_drop_seek_export_and_return_to_source(self):
        with tempfile.TemporaryDirectory() as root:
            a = dict(_rig(),frames=40,folder=Path(root))
            m = np.tile(np.eye(4),(a['frames'],len(a['names'])+1,1,1))
            np.save(a['folder']/'preview-frames.npy',m)
            prop = dict(kind='rifle',diameter_mm=32.,length_cm=98.,spacing_cm=30.,motion='follow',
                        keys=[[0,'both_right'],[5,'right'],[10,'both_right']],drop_frame=14,
                        grips={'left':dict(angles=[1.,2.,3.],offset_cm=[.1,.2,.3])},
                        angles=[0.]*3,offset_cm=[0.]*3)
            profile = dict(version=1,layers=[],prop=prop)
            layers.validate(profile,len(m))
            def seek(i):
                pose = layers.preview_frame(m[i],i,a,profile)
                return pose,prop_motion.transform(pose,i,a,prop)
            end,rest = seek(39)
            np.testing.assert_allclose(end,m[-1])
            start,item = seek(14)
            releasing,free = seek(15)
            self.assertGreater(item[1,3],rest[1,3]+.3)
            self.assertFalse(np.allclose(releasing,m[15]))
            self.assertTrue(np.all(prop_motion.timing(a,prop,30.)[15:,:2]==0.))
            a.pop('_fall')
            a['_prop_output'] = np.full((len(m),4,4),np.nan)
            layers._resolved(m,np.arange(len(m)),a,profile)
            np.testing.assert_allclose(prop_motion.baked(a,profile)[[14,15,39]],[item,free,rest],atol=1.e-7)
