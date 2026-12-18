"""Long blades driven by the captured hands, without a video or detector."""
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mocap import prop_autogrip
from mocap.retarget import contact_lock, prop_custom, prop_steady, prop_motion as motion, sword_grip
from mocap.retarget.full_body_ik import _turn
if __package__:
    from .test_full_body_ik import _rig
else:
    from test_full_body_ik import _rig


class SwordGripTests(unittest.TestCase):
    def setUp(self):
        self.a = dict(_rig(),frames=60)
        custom = prop_custom.pack([[-.02,-.6,0.],[.02,-.6,0.],[.02,.6,0.],[-.02,.6,0.]],
                                  [[0,1,2],[0,2,3]],np.ones((4,3)))
        self.p = dict(kind='sword',custom=custom,motion='follow',diameter_mm=32.,
                      spacing_cm=15.,length_cm=120.,keys=[[0,'both_right']],
                      grip_solver=2,angles=[0.]*3,offset_cm=[0.]*3)
        self.frames = np.tile(np.eye(4),(60,len(self.a['names'])+1,1,1))
        self.middle = np.array([-.05,1.3,.25])
        self.source = motion._basic_hands(self.a,self.p)
        self.y = np.array([0.,1.,0.])
        self.z = np.array([0.,0.,1.])

    def hand(self, frame, j, point, orientation):
        name = motion.HANDS[j]
        socket = self.source[name][0]
        row = self.frames[frame,self.a['roles'][name]]
        row[:3,:3] = orientation @ motion._grasp(self.p,j) @ socket[:3,:3].T
        row[:3,3] = point-row[:3,:3]@socket[:3,3]

    def probe(self, prop, frame=0, smooth=False):
        profile = dict(prop=prop,layers=[])
        r,p = motion.constrain(self.frames[frame],frame,self.a,profile,{},probe=True)
        if smooth:
            return prop_steady.stabilise(self.a,profile,frame,30.,r,p)
        return r,p

    def test_reach_tilts_about_active_grip_and_ignores_free_hand(self):
        for lead in (0,1):
            name = ('left','right')[lead]
            prop = dict(self.p,keys=[[0,name]])
            shoulder = self.a['bind'][self.a['roles'][name.title()+'Arm'],:3,3]
            palm = shoulder+.62*self.z
            self.hand(0,lead,palm,np.eye(3))
            self.hand(0,1-lead,palm+.04*self.z,_turn(np.array([np.pi,0.,0.])))
            r,p = self.probe(prop)
            self.assertGreater(r[2,1],.46)
            self.assertGreater(r[1,1],.7)
            np.testing.assert_allclose(p+.075*r[:,1],palm,atol=1.e-9)
            self.hand(0,1-lead,palm-.5*self.y,np.eye(3))
            other,center = self.probe(prop)
            np.testing.assert_allclose(other,r,atol=1.e-9)
            np.testing.assert_allclose(center,p,atol=1.e-9)
            self.hand(0,lead,shoulder+.2*self.z,np.eye(3))
            np.testing.assert_allclose(self.probe(prop)[0],np.eye(3),atol=1.e-9)

    def test_two_hands_share_the_error_and_crossing_does_not_flip_the_blade(self):
        ray = _turn(.38*self.z) @ self.y
        for lead in (0,1):
            prop = dict(self.p,keys=[[0,'both_'+('left','right')[lead]]])
            self.hand(0,lead,self.middle+.07*ray,np.eye(3))
            self.hand(0,1-lead,self.middle-.07*ray,np.eye(3))
            r,p = self.probe(prop)
            np.testing.assert_allclose(p,self.middle,atol=1.e-9)
            self.assertGreater(r[:,1]@ray,.99)
            self.assertAlmostEqual(np.linalg.det(r),1.)
            for gap in (1.e-8,0.,-.0001,-.15):
                self.hand(0,lead,self.middle+gap*self.y,np.eye(3))
                self.hand(0,1-lead,self.middle,np.eye(3))
                np.testing.assert_allclose(self.probe(prop)[0],np.eye(3),atol=1.e-9)

    def test_nearby_opposing_hand_cannot_trigger_automatic_support(self):
        for j in (0,1):
            side = ('left','right')[j]
            for opposite in (True,False):
                for i in range(len(self.frames)):
                    self.hand(i,j,self.middle,np.eye(3))
                    distance = .7 if i<30 else .15
                    orientation = _turn(np.array([np.pi,0.,0.])) if opposite else np.eye(3)
                    self.hand(i,1-j,self.middle-distance*self.y,orientation)
                with patch.object(contact_lock,'frames_for',return_value=self.frames):
                    actual = prop_autogrip.capture_grip(self.a,self.p,30.)
                expected = [[0,side]]
                if not opposite:
                    expected.append([30,'both_'+side])
                self.assertEqual(actual,expected)

    def test_offline_filter_reduces_jitter_but_keeps_strike_and_seek_order(self):
        self.a['folder'] = Path()
        for i in range(len(self.frames)):
            angle = .16 if i==12 else np.clip((i-24)*.22,0.,3.)
            r = _turn(self.z*angle)
            for j in (0,1):
                self.hand(i,j,self.middle+(.075 if j else -.075)*r[:,1],r)
        with patch.object(contact_lock,'frames_for',return_value=self.frames):
            raw,_ = self.probe(self.p,12)
            smooth,center = self.probe(self.p,12,True)
            self.assertLess(abs(smooth[0,1]),.5*abs(raw[0,1]))
            np.testing.assert_allclose(center,self.middle,atol=1.e-9)
            for i in (33,28,30,31,29):
                r,p = self.probe(self.p,i,True)
                np.testing.assert_allclose(r,self.probe(self.p,i)[0],atol=1.e-9)
                np.testing.assert_allclose(p,self.middle,atol=1.e-9)
            np.testing.assert_array_equal(self.probe(self.p,12,True)[0],smooth)

    def test_manual_rotation_is_applied_after_aim_and_legacy_profiles_keep_old_basis(self):
        ray = _turn(.5*self.z) @ self.y
        self.hand(0,1,self.middle+.08*ray,np.eye(3))
        self.hand(0,0,self.middle-.08*ray,np.eye(3))
        r,p = self.probe(self.p)
        angles = [20.,-14.,21.]
        edited,center = self.probe(dict(self.p,angles=angles))
        np.testing.assert_allclose(edited,r@motion._rotation(angles),atol=1.e-9)
        np.testing.assert_allclose(center,p,atol=1.e-9)
        original = self.p.copy()
        original.pop('grip_solver')
        np.testing.assert_allclose(self.probe(original)[0],np.eye(3),atol=1.e-9)

    def test_explicit_ik_translation_moves_the_two_hand_pivot(self):
        for j in (0,1):
            self.hand(0,j,self.middle+(.075 if j else -.075)*self.y,np.eye(3))
        delta = np.array([-.02,.03,.045])
        goals = {}
        for h in motion.HANDS:
            i = self.a['roles'][h]
            wrist = (self.frames[0,i]@self.a['bind'][i])[:3,3]
            goals[h] = (wrist+delta,None,1.)
        r,p = motion.constrain(self.frames[0],0,self.a,dict(prop=self.p,layers=[]),goals,probe=True)
        np.testing.assert_allclose(p,self.middle+delta,atol=1.e-9)
        np.testing.assert_allclose(r,np.eye(3),atol=1.e-9)

    def test_solo_guard_preserves_each_wrist_including_when_scrubbing(self):
        self.a['folder'] = Path()
        for j,h in enumerate(motion.HANDS):
            p = dict(self.p,grip_solver=3,keys=[[0,('left','right')[j]]])
            bind = self.a['bind']
            roles = self.a['roles']
            shoulder = bind[roles[h[:-4]+'Arm'],:3,3]
            e = roles[h[:-4]+'ForeArm']
            source = self.source[h][0]
            local = source[:3,:3].T@(source[:3,3]-bind[roles[h],:3,3])
            grasp = motion._grasp(p,j)
            wrist = shoulder+.54*self.z
            for i in range(len(self.frames)):
                self.frames[i,e,:3,3] = shoulder+.28*self.z-bind[e,:3,3]
                r = _turn((.08 if i==12 else 0.)*self.z)
                self.hand(i,j,wrist+r@grasp@local,r)
            with patch.object(contact_lock,'frames_for',return_value=self.frames):
                for i in (0,12,10,26,13,12):
                    r,c = self.probe(p,i,True)
                    self.assertGreater(r[2,1],.68)
                    self.assertAlmostEqual(np.linalg.det(r),1.)
                    recovered = c+.075*r[:,1]-r@grasp@local
                    np.testing.assert_allclose(recovered,wrist,atol=1.e-9)
                legacy = self.probe(dict(p,grip_solver=2),0)[0]
                self.assertGreater(self.probe(p,0)[0][2,1],legacy[2,1])

    def test_folding_elbow_keeps_a_forward_grip_without_overbending_or_flipping(self):
        elbow = np.zeros(3)
        wrist = .26*self.z
        x = np.array([1.,0.,0.])
        socket = np.eye(4)
        socket[:3,:3] = _turn(.30*x)
        axis = socket[:3,1]
        result = []
        for bend in np.linspace(0.,1.5,61):
            shoulder = -.28*(_turn(bend*x)@self.z)
            turn = _turn(sword_grip._guard(shoulder,elbow,wrist,socket,axis))
            result.append(turn@axis)
            self.assertGreater(self.z@(turn@socket[:3,2]),np.cos(np.deg2rad(62.)))
        self.assertGreater(result[-1][2],.70)
        self.assertLess(np.linalg.norm(np.diff(result,axis=0),axis=1).max(),.04)
        for shoulder,point in ((elbow,wrist),(-self.z,elbow),(-self.z,-wrist)):
            turn = sword_grip._guard(shoulder,elbow,point,socket,axis)
            np.testing.assert_allclose(turn,0.,atol=1.e-9)

    def test_new_guard_leaves_a_fast_two_hand_strike_unchanged(self):
        self.a['folder'] = Path()
        for i in range(len(self.frames)):
            r = _turn(self.z*np.clip(.45*(i-20),0.,3.))
            for j in (0,1):
                self.hand(i,j,self.middle+(.075 if j else -.075)*r[:,1],r)
        with patch.object(contact_lock,'frames_for',return_value=self.frames):
            current = dict(self.p,grip_solver=3)
            for i in (20,22,25,27,24):
                old = self.probe(self.p,i,True)
                new = self.probe(current,i,True)
                for left,right in zip(old,new):
                    np.testing.assert_array_equal(left,right)


if __name__ == '__main__':
    unittest.main()
