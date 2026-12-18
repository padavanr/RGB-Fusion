"""A stationary foreground support can move faster than a distant background."""
import unittest

import numpy as np

from mocap.prop_setdown import _last_hold, _nearby, _supported


class SetdownParallaxTests(unittest.TestCase):
    def follow(self, *, support=True, direction=1, mode=None):
        # The crop is panning across a textured support in front of a
        # more distant plane. The prop stops, both palms continue away.
        fps,scale = 30.,200.
        clear,pause = round(.27*fps),round(.09*fps)
        release = 11
        n = release+1+clear
        offsets = np.maximum(0,np.arange(n)-release)
        points = np.column_stack((350.+direction*15.*offsets,
                                  64.+11.*np.minimum(np.arange(n),release-pause)))
        shifts = np.column_stack((direction*11.5*(offsets>0),np.zeros(n)))
        palms = points[:,None]+np.array([[-12.,0.],[-17.,60.]])
        palms[offsets>0,:,0] -= direction*90.
        if mode=='handoff':
            palms[offsets>0,1,0] += direction*85.
        elif mode=='lift':
            points[:,1] -= 3.*offsets
        elif mode=='no_pan':
            shifts *= 0.
        rng = np.random.default_rng(16)
        far = rng.integers(10,160,(360,980),dtype=np.uint8)
        stand = rng.integers(70,210,(136,210),dtype=np.uint8)
        patches = []
        size = np.array([700,360])
        for i,p in enumerate(points):
            start = 140-round(direction*11.5*offsets[i])
            image = far[:,start:start+size[0]].copy()
            if support:
                x = int(p[0])+20
                if mode=='slide':
                    x -= direction*4*offsets[i]
                if mode=='flat':
                    image[150:286,x:x+210] = 100
                else:
                    image[150:286,x:x+210] = stand
            patches.append(_nearby(image,p,size,scale))
        args = points,shifts,palms,np.ones((n,2)),scale,np.array([0.,190.]),fps
        self.assertIsNone(_last_hold(*args))
        return _last_hold(*args,nearby=patches),release

    def test_only_the_textured_foreground_support_confirms_rest(self):
        for direction in [-1,1]:
            with self.subTest(direction=direction):
                result,expected = self.follow(direction=direction)
                self.assertEqual(result,expected)
                self.assertIsNone(self.follow(support=False,direction=direction)[0])

    def test_support_does_not_override_departure_or_rest_requirements(self):
        for mode in ('handoff','lift','slide','no_pan','flat'):
            with self.subTest(mode=mode):
                self.assertIsNone(self.follow(mode=mode)[0])

    def test_require_visible_support_before_accepting_a_terminal_crop(self):
        image = np.random.default_rng(42).integers(0,255,(84,84),dtype=np.uint8)
        seen,missing = [None,image],[None,None]
        self.assertTrue(_supported([seen]*9+[missing]*3,3,8))
        self.assertFalse(_supported([seen]*6+[missing]*6,3,8))
        self.assertFalse(_supported([seen]*9+[missing]*2+[seen],3,8))
