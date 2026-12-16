import unittest

import numpy as np

from mocap.retarget.fusion_clearance import _swivel
from mocap.retarget.fusion_knee import _envelope, _request


class TestKneeFloor(unittest.TestCase):
    def test_limit_and_skin(self):
        points = np.array([[0., 0., .45], [.3, .25, .02], [.5, 0., .1]])
        skin = points[1:2] - [0., 0., .04]
        self.assertEqual(_request(skin + [0., 0., .03], points), 0.)
        self.assertEqual(_request(skin + [1., 0., 0.], points), 0.)
        angle = _request(skin, points)
        self.assertTrue(0 < angle <= np.deg2rad(12.))
        rotation = _swivel(points[2] - points[0], angle)
        moved = (skin - points[0]) @ rotation.T + points[0]
        self.assertGreater(moved[0, 2], .001)
        foot = rotation @ (points[2] - points[0]) + points[0]
        np.testing.assert_allclose(foot, points[2], atol=1e-8)
        self.assertLessEqual(abs(_request(skin - [0., 0., .10], points)), np.deg2rad(12.))

    def test_temporal_safety(self):
        for fps in (24, 30, 60):
            theta = np.zeros(fps)
            theta[fps//2] = np.deg2rad(12.)
            out = _envelope(theta, fps)
            self.assertEqual(out.max(), theta.max())
            self.assertLess(np.abs(np.diff(out)).max()*fps, np.deg2rad(76.))
            self.assertEqual(out[0] + out[-1], 0.)
            theta[fps//2 + 1] = -theta.max()
            self.assertFalse(_envelope(theta, fps).any())

    def test_longer_ease_only_if_limited_correction_cannot_clear(self):
        points = np.array([[0., 0., .45], [.3, .11, .025], [.5, 0., .1]])
        skin = points[1:2] - [0., 0., .056]
        standard = _request(skin, points)
        larger = _request(skin, points, extended=True)
        self.assertAlmostEqual(np.degrees(standard), 12.)
        self.assertTrue(12. < np.degrees(larger) <= 24.5)
        theta = np.zeros(61)
        theta[30] = larger
        out = _envelope(theta, 30, extended=True)
        self.assertAlmostEqual(out[30], larger)
        self.assertLessEqual(np.degrees(np.abs(np.diff(out))).max()*30, 76.)
        self.assertEqual(_request(skin - [0., 0., .07], points, extended=True), 0.)
