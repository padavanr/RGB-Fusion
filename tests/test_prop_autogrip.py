"""Grip inference with generated observations, independent of any capture."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from mocap import prop_autogrip as auto
from mocap.retarget import prop_motion


SIZE = [1200,900]


def fixture(kind, left, right, length, count=60, radians=0.):
    """Make a frontoparallel stick figure at 400 px/m and two grip centres."""
    origin = np.array([600.,300.])
    axis = np.array([np.cos(radians),np.sin(radians)])
    normal = np.array([-axis[1],axis[0]])
    end = origin+400.*length*axis
    track = np.tile(np.r_[origin/SIZE,end/SIZE,.85],(count,1))
    body = np.ones((count,12,3))
    hands = np.ones((count,2,21,3))
    for j,(along,off) in enumerate((left,right)):
        shoulder = np.array([600.+(1.-2.*j)*72.,220.])
        body[:,j::2,:2] = shoulder+400.*np.array([[0.,y] for y in (0.,.3,.56,.51,.94,1.37)])
        p = origin+400.*(along*axis+off*normal)
        hands[:,j,:,:2] = p+6.*normal
        hands[:,j,0,:2] = p-34.*normal
        body[:,4+j,:2] = hands[:,j,0,:2]
    return kind,track,body,hands


def estimate(kind,track,body,hands):
    with patch.object(auto,'_read',return_value=(body,hands,30.)):
        result = auto.fit(Path(),SIZE,kind,track)
    prop_motion.validate(result,len(track))
    return result


class AutoGripTests(unittest.TestCase):
    def test_lead_follows_directed_grip_order_with_mirrored_or_rotated_image(self):
        examples = [('rifle',(.58,0.),(.30,.09),1.),
                    ('pistol',(.10,.12),(.04,.10),.22),
                    ('sword',(-.26,0.),(-.10,0.),.85)]
        for kind,left,right,length in examples:
            for angle in (0.,.7,np.pi,1.5*np.pi):
                with self.subTest(kind=kind,angle=angle):
                    a = estimate(*fixture(kind,left,right,length,radians=angle))
                    b = estimate(*fixture(kind,right,left,length,radians=np.pi-angle))
                    self.assertEqual(a['keys'],[[0,'both_right']])
                    self.assertEqual(b['keys'],[[0,'both_left']])
                    self.assertEqual(a['length_cm'],b['length_cm'])
                    self.assertEqual(a['spacing_cm'],b['spacing_cm'])
                    self.assertEqual(a['motion'],'follow')
                    self.assertNotIn('track',a)
                    self.assertEqual(a['diameter_mm'],32.)
                    if kind=='pistol':
                        self.assertEqual(a['spacing_cm'],0.)
                    if kind=='rifle':
                        self.assertTrue(a['shoulder'])

    def test_a_hand_pointing_away_does_not_count_as_support(self):
        for kind,along in [('rifle',.3),('pistol',.04),('sword',-.10)]:
            with self.subTest(kind=kind):
                a = estimate(*fixture(kind,(along,.05),(.25,.68),.85))
                self.assertEqual(a['keys'],[[0,'left']])

    def test_short_dropouts_and_occlusion_do_not_animate_switches(self):
        kind,track,body,hands = fixture('rifle',(.60,0.),(.29,.09),.96)
        hands[10:16,0,:,1] += 300.
        body[10:16,4,1] += 300.
        hands[24:46,0,:,2] = 0.
        body[24:46,4,2] = 0.
        track[28:49,4] = 0.
        track[50,:4] = track[50,[2,3,0,1]]
        self.assertEqual(estimate(kind,track,body,hands)['keys'],[[0,'both_right']])

    def test_clear_release_then_return_of_supporting_hand(self):
        kind,track,body,hands = fixture('pistol',(.11,.11),(.04,.10),.22)
        hands[20:40,0,:,1] += 220.
        body[20:40,4,1] += 220.
        result = estimate(kind,track,body,hands)
        self.assertEqual(result['keys'],[[0,'both_right'],[20,'right'],[40,'both_right']])

    def test_large_objects_and_wide_hands_give_a_larger_valid_preset(self):
        small = estimate(*fixture('rifle',(.44,0.),(.24,.09),.8))
        large = estimate(*fixture('rifle',(.74,0.),(.36,.09),1.2))
        self.assertGreater(large['length_cm'],small['length_cm'])
        self.assertGreater(large['spacing_cm'],small['spacing_cm'])
        guard = estimate(*fixture('sword',(-.26,0.),(-.1,0.),.8))
        pommel = estimate(*fixture('sword',(.09,0.),(.25,0.),1.16))
        self.assertAlmostEqual(guard['length_cm'],pommel['length_cm'],delta=2.)

    def test_load_only_the_matching_capture_and_keep_optional_points(self):
        kind,track,body,hands = fixture('pistol',(.10,.10),(.04,.10),.22)
        with TemporaryDirectory() as path:
            p = Path(path)
            self.assertEqual(auto.landmarks(p,SIZE,len(track)),(None,None))
            timing = dict(width=1200,height=900,fps=30.,frames=len(track))
            (p/'rgb_fusion.json').write_text(json.dumps(dict(timing=timing)),'utf8')
            np.savez(p/'rgb_fusion.npz',hands=hands)
            b,h = auto.landmarks(p,[600,450],len(track))
            self.assertIsNone(b)
            np.testing.assert_allclose(h[...,:2],hands[...,:2]*.5)
            np.testing.assert_allclose(h[...,2],hands[...,2])
            self.assertEqual(auto.fit(p,SIZE,kind,track)['keys'],[[0,'both_right']])
            self.assertEqual(auto.landmarks(p,SIZE,len(track)-1),(None,None))
            self.assertEqual(auto.landmarks(p,[900,1200],len(track)),(None,None))
            np.savez(p/'rgb_fusion.npz',body=body,hands=hands[:,0])
            b,h = auto.landmarks(p,SIZE,len(track))
            self.assertIsNone(h)
            np.testing.assert_allclose(b,body)

    def test_missing_observations_produce_a_valid_stable_preset(self):
        for kind in ('pistol','rifle','sword'):
            a = estimate(kind,np.zeros((6,5)),None,None)
            self.assertEqual(len(a['keys']),1)
            json.dumps(a,allow_nan=False)
        for invalid in ([],[[0.,0.,1.,1.,float('nan')]],[[1.]]):
            with self.assertRaises(ValueError):
                auto.fit(Path(),SIZE,'rifle',invalid)


if __name__ == '__main__':
    unittest.main()
