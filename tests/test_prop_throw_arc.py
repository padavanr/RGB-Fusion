"""Art-directed throw on a neutral prop; release and legacy fall stay separate."""
import unittest
import numpy as np
from mocap.prop_ui import release_at
from mocap.retarget import prop_drop,prop_motion

def fixture(n=48):
    return dict(kind='torch',motion='follow',diameter_mm=30.,spacing_cm=14.,length_cm=46.,
                angles=[0.]*3,offset_cm=[0.]*3,keys=[[0,'both_right'],[14,'left']])

ARC=dict(x_cm=100,z_cm=-40,rise_cm=60,frames=12)

class ThrowArcTests(unittest.TestCase):
    def test_adjacent_modes_clear_arc_and_keep_old_keys(self):
        old=fixture()
        prop=release_at(old,10,48,resting=False,arc=ARC)
        np.testing.assert_array_equal(prop_motion.timing({'frames':48},prop,24.)[10:,:2],0.)
        self.assertEqual(prop['drop_frame'],9)
        self.assertEqual(prop['keys'],old['keys'])
        self.assertEqual(release_at(prop,None,48),old)
        self.assertEqual(release_at(prop,10,48),release_at(old,10,48))
        self.assertEqual(release_at(prop,10,48,resting=False),release_at(old,10,48,resting=False))
        self.assertIn('throw_arc',prop)

    def test_final_sample_on_floor_and_no_post_landing_movement(self):
        start=np.eye(4);start[:3,3]=[1.,2.,3.]
        vertices=np.array([[0.,-.12,0.],[.10,.10,.20]])
        prop=release_at(fixture(),10,48,resting=False,arc=ARC)
        pts=prop_drop.arc_poses(start,vertices,.13,ARC)
        np.testing.assert_array_equal(pts[0],start)
        np.testing.assert_allclose(pts[-1][:3,3],[2.,.25,2.60])
        np.testing.assert_allclose(pts[6][1,3],.5*(2.+.25)+.60)
        self.assertEqual(len(pts),13)
        a={'_fall':(prop,None,pts,None)}
        np.testing.assert_array_equal(prop_drop.falling(a,prop,31),pts[-1])
        np.testing.assert_array_equal(prop_drop.falling(a,prop,13),pts[4])
        np.testing.assert_array_equal(prop_drop.falling(a,prop,31),pts[-1])
        self.assertGreaterEqual(min(float(np.min(vertices[:,1]+p[1,3])) for p in pts),.13-1e-10)

    def test_reject_incomplete_flight_nonfinite_data_and_non_demo_types(self):
        for bad in (dict(ARC,x_cm=float('nan')),dict(ARC,z_cm=True),dict(ARC,frames=48),
                    dict(ARC,frames=1),dict(ARC,rise_cm=-1.),dict(ARC,unknown=1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                release_at(fixture(),10,48,resting=False,arc=bad)
        with self.assertRaises(ValueError):
            release_at(fixture(),10,48,arc=ARC)
        with self.assertRaises(ValueError):
            release_at(dict(fixture(),kind='staff'),10,48,resting=False,arc=ARC)

if __name__=='__main__':unittest.main()
