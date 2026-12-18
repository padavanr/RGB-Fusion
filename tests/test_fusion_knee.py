import unittest

import numpy as np

from mocap.retarget.fusion_brace import _clear_head
from mocap.retarget.fusion_clearance import _cc_legs, _swivel
from mocap.retarget.fusion_knee import _envelope, _request


class TestKneeFloor(unittest.TestCase):
    def test_cc_requires_both_mapped_leg_chains(self):
        names = [f'Bone{i}' for i in range(22)]
        for i, side in enumerate('LR'):
            for j, part in ((1, 'Thigh'), (4, 'Calf'), (7, 'Foot'), (10, 'ToeBase')):
                names[j + i] = f'Rig:CC_Base_{side}_{part}'
        self.assertTrue(_cc_legs(names))
        names[5] = 'CC_Base_R_CalfTwist01'
        self.assertFalse(_cc_legs(names))

    def test_cc_extension_clears_a_deep_knee_without_shifting_ankle(self):
        points = np.array([[0., 0., .20], [.35, .05, .025], [.70, 0., .20]])
        skin = points[1:2] - [0., 0., .075]
        self.assertEqual(_request(skin, points, extended=True), 0.)
        theta = _request(skin, points, extended=True, cc=True)
        self.assertTrue(24.5 < np.degrees(theta) <= 38.)
        delta = _swivel(points[2] - points[0], theta)
        moved = (skin - points[0]) @ delta.T + points[0]
        self.assertGreater(moved[0, 2], .002)
        np.testing.assert_allclose(delta @ (points[2]-points[0]), points[2]-points[0])
        for fps in (24, 30, 60):
            curve = np.zeros(2 * fps + 1)
            curve[fps] = np.deg2rad(38.)
            eased = _envelope(curve, fps, extended=True, cc=True)
            self.assertAlmostEqual(eased[fps], curve[fps])
            self.assertLessEqual(np.degrees(abs(np.diff(eased))).max() * fps, 76.)

    def test_cc_brace_clears_head_with_fixed_ankle_and_no_change_at_distance(self):
        n = 61
        leg = np.tile([[0., 0., .80], [.31, 0., .42], [0., 0., .08]], (n, 1, 1))
        head = leg[:, 1] + [0., .4, 0.]
        original = np.tile(np.eye(3), (n, 2, 1, 1))
        active = np.ones(n, dtype=bool)
        weight = np.ones(n)
        before, _ = _clear_head(leg, original, active, head, weight, 30)
        np.testing.assert_array_equal(before, original)
        head[30] = leg[30, 1] + [0., .125, 0.]
        turns, _ = _clear_head(leg, original, active, head, weight, 30)
        steps = np.diff(leg, axis=1)
        moved = (turns @ steps[..., None])[..., 0]
        np.testing.assert_allclose(moved.sum(1), steps.sum(1), atol=1e-8)
        np.testing.assert_allclose(np.linalg.norm(moved, axis=2), np.linalg.norm(steps, axis=2))
        self.assertGreater(np.linalg.norm(head[30] - leg[30, 0] - moved[30, 0]), .15)
        np.testing.assert_array_equal(turns[[0, -1]], original[[0, -1]])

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
