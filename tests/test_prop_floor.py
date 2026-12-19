import itertools
import unittest
import numpy as np
from mocap.prop_ui import release_at
from mocap.retarget import prop_drop,prop_floor
from mocap.retarget.full_body_ik import _turn

def prop():
    return dict(kind='torch',motion='follow',diameter_mm=30.,spacing_cm=14.,length_cm=46.,
                angles=[0.]*3,offset_cm=[0.]*3,keys=[[0,'right']])

class PhysicalReleaseTests(unittest.TestCase):
    def test_seed_uses_prop_translation_and_rotation(self):
        fps=30.
        frames=[]
        for i in range(5):
            mat=np.eye(4);mat[:3,3]=[i/fps,0.,0.]
            mat[:3,:3]=_turn(np.array([0.,0.,2*i/fps]))
            frames.append(mat)
        v,w=prop_floor.release_velocity(frames,np.zeros(3),fps)
        np.testing.assert_allclose(v,[1.,0.,0.],atol=1.e-9)
        np.testing.assert_allclose(w,[0.,0.,2.],atol=1.e-9)
        v,w=prop_floor.release_velocity(frames[:1],np.zeros(3),fps)
        np.testing.assert_allclose(v,[0.,0.,0.]);np.testing.assert_allclose(w,[0.,0.,0.])

    def test_mesh_shape_changes_ground_motion_and_export_samples_are_seek_safe(self):
        start=np.eye(4);start[1,3]=.75
        box=np.array(list(itertools.product([-.11,.11],[-.06,.06],[-.045,.045])))
        t=np.linspace(0.0,2*np.pi,40,endpoint=False)
        roller=np.array([(np.cos(a)*.07,np.sin(a)*.07,z) for a in t for z in (-.08,.08)])
        v=[1.05,0.,0.];w=[0.,0.,0.]
        paths = [prop_floor.simulate(start,shape,0.,v,w,24.,150) for shape in (box,roller)]
        for shape,poses in zip((box,roller),paths):
            np.testing.assert_array_equal(poses[0],start)
            self.assertTrue(np.all(np.isfinite(poses)))
            self.assertLess(min(m[1,3] for m in poses),.12)
            self.assertGreaterEqual(min(np.min(shape@m[1,:3]+m[1,3]) for m in poses),-1.e-7)
            self.assertTrue(all(abs(np.linalg.det(m[:3,:3])-1.)<1.e-8 for m in poses))
        self.assertGreater(abs(paths[0][-1][0,3]-paths[1][-1][0,3]),.05)
        cfg=release_at(prop(),4,150,resting=False,physical=True)
        a={'_fall':(cfg,None,paths[0],None)}
        np.testing.assert_array_equal(prop_drop.falling(a,cfg,130),paths[0][-1])
        np.testing.assert_array_equal(prop_drop.falling(a,cfg,5),paths[0][2])
        np.testing.assert_array_equal(prop_drop.falling(a,cfg,130),paths[0][-1])

    def test_other_release_modes_and_unsupported_objects(self):
        base=prop()
        released=release_at(base,10,40,physical=True,resting=False)
        self.assertTrue(released['physical_release'])
        self.assertEqual(release_at(released,None,40),base)
        self.assertEqual(release_at(released,10,40),release_at(base,10,40))
        self.assertEqual(release_at(released,10,40,resting=False),release_at(base,10,40,resting=False))
        with self.assertRaises(ValueError):
            release_at(dict(base,joint_sockets={}),10,40,resting=False,physical=True)
        with self.assertRaises(ValueError):
            release_at(base,10,40,resting=True,physical=True)
