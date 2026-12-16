import unittest

import numpy as np

from mocap.fusion_support import _flight_evidence, support


def sample(fps, kind, fixed):
    """Walking poses with a simulated interval of missing support observations."""
    n = round(fps*1.6)
    pose = np.tile(np.eye(3)[:, :2].ravel(), (n,52,1))
    rest = np.zeros((22,3))
    rest[[1,2],0] = [-.1,.1]
    rest[[4,5],1:] = [-.45,.1]
    rest[[7,8],1:] = [-.9,0]
    rest[[10,11],1:] = [-.955,.15]
    travel = np.zeros((n,3))
    travel[:,1] = .955
    contacts = np.ones((n,4))
    a = round(.5*fps)
    b = a + round(.5*fps)
    contacts[a+1:b] = 0.
    sl = slice(a,b+1)
    u = np.linspace(0.,1.,b-a+1)
    expected = 4.905*((b-a)/fps)**2*u*(1-u)
    if kind == 'steps':
        # Two distinct, short impulses near the edges. No flight in between.
        travel[sl,1] += .04*(np.maximum(0.,1.-abs(u-.15)*7) + np.maximum(0.,1.-abs(u-.85)*7))
    elif kind == 'jump':
        travel[sl,1] += .7*expected
    ex = travel.copy()
    if kind == 'noise':
        ex[sl,1] += expected
    return dict(pose=pose, trans=travel, rest=rest, fps=fps, contacts=contacts, ex_trans=ex,
                ex_orient=np.zeros((n,3)), visible=np.ones(n,bool),
                camera_x=np.zeros(n) if fixed else None), sl, expected


class SupportFlightTests(unittest.TestCase):
    def test_missing_support_cannot_turn_steps_into_a_jump(self):
        for fps in (24,25,30,60,120):
            for fixed in (False,True):
                for kind in ('flat','steps','noise'):
                    with self.subTest(fps=fps,fixed=fixed,kind=kind):
                        data, _, _ = sample(fps,kind,fixed)
                        before = data['trans'].copy()
                        _, actual = support(**data)
                        np.testing.assert_array_equal(actual,before)
                        np.testing.assert_array_equal(data['trans'],before)

    def test_supported_jump_keeps_original_arc_correction(self):
        for fps in (25,30,60,120):
            with self.subTest(fps=fps):
                data, sl, arc = sample(fps,'jump',False)
                expected = data['trans'].copy()
                phase = np.linspace(0.,1.,len(arc))
                expected[sl,1] += .8*.3*arc*np.sin(np.pi*phase)
                _,actual = support(**data)
                np.testing.assert_allclose(actual,expected,rtol=0.,atol=1.e-10)

    def test_ignore_linear_drift_and_fade_in_weak_lift(self):
        phase = np.linspace(0.,1.,31)
        slope = -.17 + .53*phase
        strengths = []
        for lift in np.linspace(0.,.04,81):
            track = slope+4*phase*(1.-phase)*lift
            strengths.append(_flight_evidence(track,track,slope,phase,.2))
        self.assertEqual(strengths[0],0.)
        self.assertEqual(strengths[-1],1.)
        self.assertGreaterEqual(min(np.diff(strengths)),0.)
        self.assertLess(max(np.diff(strengths)),.05)


if __name__ == '__main__':
    unittest.main()
