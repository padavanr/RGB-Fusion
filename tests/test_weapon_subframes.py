"""FBX grip locations for props with more than one possible hand axis."""
import unittest
from unittest.mock import patch

import numpy as np

from mocap.retarget import grip_subframes as sub
from mocap.retarget import prop_export, prop_motion
from mocap.retarget.full_body_ik import _turn


class WeaponSubframes(unittest.TestCase):
    def test_fore_end_travels_with_turning_item_inside_frame(self):
        a = np.eye(4)
        b = np.eye(4)
        b[:3,:3] = _turn(np.array([0.,np.pi/2.,0.]))
        b[:3,3] = [.1,.2,-.04]
        hand = np.eye(4)
        hand[:3,:3] = _turn(np.array([.8,-.4,.15]))
        hand[:3,3] = [.052,.018,.25]
        line = np.zeros((1,7))
        handle = np.array([[0.,.065,.28,0.,0.,1.,.11]])
        p,r = sub._rigid_grip(hand[None],(b@hand)[None],a[None],b[None],
                              np.array([.5]),line,handle)
        rot = _turn(np.array([0.,np.pi/4.,0.]))
        mid = b[:3,3]*.5
        np.testing.assert_allclose(line[0,:3],mid+rot@handle[0,:3],atol=1.e-10)
        np.testing.assert_allclose(line[0,3:6],rot[:,2],atol=1.e-10)
        self.assertAlmostEqual(line[0,6],.11)
        np.testing.assert_allclose(p[0],mid+rot@hand[:3,3],atol=1.e-10)
        np.testing.assert_allclose(r[0],rot@hand[:3,:3],atol=1.e-10)

    def test_switches_between_fore_end_and_main_grip_by_lead(self):
        item = dict(kind='rifle',spacing_cm=24.,keys=[[0,'both_left'],[2,'both_right']],
                    diameter_mm=32.)
        motion = np.tile(np.eye(4),(4,1,1))
        anchors = dict(frames=4,folder=None,_prop_output=motion)
        with patch('mocap.retarget.grip_surface.prepare', return_value=None):
            baked = prop_export.contacts(anchors,dict(prop=item))
        self.assertNotIn('_contacts',anchors)
        lines = baked['_contacts']['prop_lines']
        for j,hand in enumerate(prop_motion.HANDS):
            main,front = lines[hand][2*j],lines[hand][2-2*j]
            np.testing.assert_allclose(main,[0.,-.004,0.,0.,1.,0.,.154])
            np.testing.assert_allclose(front[:3],[0.,.065,.251])
            np.testing.assert_allclose(abs(front[3:6]),[0.,0.,1.],atol=1.e-10)
            self.assertAlmostEqual(front[6],.168)

    def test_supporting_palm_does_not_create_a_second_pistol_grip(self):
        lines = prop_export._grip_lines(dict(kind='pistol'),np.array([0.,1.]))
        np.testing.assert_allclose(lines['LeftHand'],lines['RightHand'])
        np.testing.assert_allclose(lines['LeftHand'][1],[0.,-.004,0.,0.,1.,0.,.154])

    def test_body_only_take_keeps_one_wrist_without_inventing_finger_contact(self):
        names = ['LeftShoulder','LeftArm','LeftForeArm','LeftHand']
        offset = [[0.,0.,0.],[0.,.1,0.],[.3,0.,0.],[.24,.15,0.]]
        motion = np.tile(np.eye(4),(2,1,1))
        motion[:,:3,3] = [.54,.25,0.]
        motion[1,:3,:3] = _turn(np.array([0.,.25,0.]))
        data = {n:np.tile([*v,0.,0.,0.,1.,1.,1.],(2,1)) for n,v in zip(names,offset)}
        data[None] = np.tile([.54,.25,0.,0.,0.,0.,1.,1.,1.],(2,1))
        data[None][1,4] = np.degrees(.25)
        item = dict(kind='pistol',spacing_cm=0.,keys=[[0,'left']],diameter_mm=32.)
        a = dict(frames=2,roles={n:i for i,n in enumerate(names)},names=names,
                 order=list(range(4)),parents=[-1,0,1,2],folder=None,_prop_output=motion)
        with patch('mocap.retarget.grip_surface.prepare', return_value=None):
            baked = prop_export.contacts(a,dict(prop=item))
        with patch.object(sub,'_euler',side_effect=lambda seq,ref:ref):
            keys = sub._solve(baked,{'edits':{}},[np.eye(4)]*4,data)
        self.assertIn('LeftHand',keys)
        np.testing.assert_array_equal(keys[None][0],keys['LeftHand'][0])
        self.assertFalse(any(name and name.startswith('Right') for name in keys))

    def test_release_checks_displaced_fore_end_instead_of_grip_at_origin(self):
        t = np.array([.25,.5,.75])
        world = np.tile(np.eye(4),(3,1,1))
        world[:,:3,3] = [[.03,.065,.28],[.006,.065,.28],[.03,.065,.28]]
        skin = np.array([0]),np.array([[0.,0.,0.,1.]])
        anchors = dict(bind=np.eye(4)[None],_contacts=dict(surface=(None,None,{'LeftHand':skin})))
        def detour(line):
            return sub._passage(anchors,'LeftHand',{0:world},np.zeros(3,int),t,
                                np.tile(line,(3,1)),np.full(3,.016))
        np.testing.assert_array_equal(detour([0.,-.01,0.,0.,1.,0.,.13]),0.)
        offset = detour([0.,.065,.28,0.,0.,1.,.11])
        self.assertGreater(world[1,0,3]+offset[1,0],.016)
        np.testing.assert_allclose(offset[:,2],0.)


if __name__ == '__main__':
    unittest.main()
