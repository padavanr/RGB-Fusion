"""Verify the support hand through the normal FK, prop and IK paths."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from mocap.retarget import animation_layers as layers, magazine, magazine_hand as mh, prop_motion as motion
if __package__:
    from .test_full_body_ik import _rig
    from .test_prop_hands import _rig as _hands, _preview, fixtures
else:
    from test_full_body_ik import _rig
    from test_prop_hands import _rig as _hands, _preview, fixtures


def _prop(j):
    lead = 'left' if j else 'right'
    return dict(kind='rifle',diameter_mm=32.,length_cm=96.,spacing_cm=28.,motion='guard',
                keys=[[0,'both_'+lead],[12,lead],[44,'both_'+lead]],
                angles=[0.]*3,offset_cm=[0.]*3,
                reload=dict(drop=10,pickup=24,insert=31,seat=35,release=41,hand=j))


class MagazineHandTest(unittest.TestCase):
    def test_mirrored_reload_solved_in_world_space_and_independent_of_seek_order(self):
        for j,hand in enumerate(motion.HANDS):
            a = dict(_rig(),frames=52)
            p = _prop(j)
            base = np.tile(np.eye(4),(len(a['names'])+1,1,1))
            profile = dict(version=1,layers=[],prop=p)
            motion.validate(p,a['frames'])
            plain = deepcopy(profile)
            del plain['prop']['reload']
            before = deepcopy(p)
            for f in (5,10,12,44,50):
                normal = layers.preview_frame(base,f,a,plain)
                np.testing.assert_allclose(layers.preview_frame(base,f,a,profile),normal,atol=1.e-8)
            result = {}
            for f in (24,27,31,35,39,41,43,35,27,24):
                pose = layers.preview_frame(base,f,a,profile)
                self.assertTrue(np.all(np.isfinite(pose)))
                if f in result:
                    np.testing.assert_allclose(pose,result[f],atol=1.e-8)
                result[f] = pose
                if f<=39:
                    pair,local,_ = mh._grip(a,p,j)
                    actual = pose[a['roles'][hand]] @ pair[0]
                    expected = a['_magazine_current'][2] @ local
                    np.testing.assert_allclose(actual,expected,atol=.0002)
            self.assertEqual(p,before)

    def test_finger_keys_hold_during_lift_and_open_for_the_return(self):
        params,_,_ = fixtures.PadFitTest.skinned()
        with TemporaryDirectory() as temp:
            a = _hands(params,Path(temp))
            _preview(params,a['folder'])
            pose = np.tile(np.eye(4),(len(a['bind'])+1,1,1))
            p = _prop(0)
            profile = dict(prop=p)
            fitted,local,_ = mh._grip(a,p,0)
            reference = {r:q.copy() for r,q in fitted[1].items()}
            for f in (24,31,39,41,42,38):
                current = magazine.socket(p)
                current[:3,3] += [.02,.01*f,.15]
                a['_magazine_current'] = (p,f,current)
                dominant = (np.ones(3),np.eye(3),1.)
                goals = {'RightHand':dominant}
                fingers = {'RightHandIndex1':np.array([1.,0.,0.,0.])}
                mh.constrain(pose,f,a,profile,goals,fingers,np.eye(3),np.zeros(3),1)
                self.assertIs(goals['RightHand'],dominant)
                np.testing.assert_array_equal(fingers['RightHandIndex1'],[1.,0.,0.,0.])
                self.assertEqual(len(fingers),16)
                np.testing.assert_allclose(np.linalg.norm(list(fingers.values()),axis=1),1.)
                if f<=39:
                    for role,q in reference.items():
                        self.assertAlmostEqual(abs(q @ fingers[role]),1.)
                else:
                    self.assertTrue(any(abs(q @ fingers[r])<.98 for r,q in reference.items()))
            for role,q in reference.items():
                np.testing.assert_array_equal(fitted[1][role],q)

    def test_spare_can_be_lifted_before_drop_without_forcing_a_second_grip(self):
        a = dict(_rig(),frames=52)
        p = _prop(0)
        p['reload']['drop'] = 27
        p['keys'].pop()
        motion.validate(p,a['frames'])
        pose = np.tile(np.eye(4),(len(a['names'])+1,1,1))
        profile = dict(version=1,layers=[],prop=p)
        active = layers.preview_frame(pose,24,a,profile)
        fitted,local,_ = mh._grip(a,p,0)
        np.testing.assert_allclose(active[a['roles']['LeftHand']] @ fitted[0],
                                   a['_magazine_current'][2] @ local,atol=.0002)
        plain = deepcopy(profile)
        del plain['prop']['reload']
        expected = layers.preview_frame(pose,51,a,plain)
        np.testing.assert_allclose(layers.preview_frame(pose,51,a,profile),expected,atol=1.e-8)
