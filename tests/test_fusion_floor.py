import unittest

import numpy as np

from mocap.retarget import fusion_floor as floor
from mocap.retarget import fusion_brace as brace


class FloorSupportTests(unittest.TestCase):
    def pose(self):
        points = np.zeros((90, 22, 3))
        points[:, 10:12, 1] = .012
        points[:, 16:18, 1] = .43
        points[:, 20:22, 1] = .33
        points[30:57, 20:22, 1] = -.035
        curls = np.full((90, 2, 5, 3), 34.)
        return curls, points, dict(hands=[dict(evidence=0), dict(evidence=0)])

    def test_sustained_support_opens_both_hands_with_fade(self):
        curls, points, grasp = self.pose()
        result = floor.support_curls(curls, points, 30, grasp)
        self.assertTrue((result[42, :, 1:] < 4.).all())
        self.assertLess(abs(np.diff(result, axis=0)).max(), 7.)
        np.testing.assert_array_equal(result[[0, -1]], curls[[0, -1]])
        self.assertTrue((curls == 34.).all())

    def test_preserve_manual_closed_one_handed_and_translated_takes(self):
        for case in ('one_hand', 'manual', 'closed', 'offset', 'brief', 'unknown'):
            with self.subTest(case=case):
                curls, points, grasp = self.pose()
                if case == 'one_hand':
                    points[:, 21, 1] = .32
                if case == 'manual':
                    grasp['manual'] = True
                if case == 'closed':
                    grasp['hands'][1]['evidence'] = 1
                if case == 'offset':
                    points[:, :, 1] -= .2
                if case == 'brief':
                    points[33:, 20:22, 1] = .3
                if case == 'unknown':
                    grasp.clear()
                np.testing.assert_array_equal(floor.support_curls(curls, points, 30, grasp), curls)

    def test_vertical_support_preserves_lengths_and_reaches_the_wrist(self):
        n = 71
        pose = np.tile([[0., 0., .45], [.09, -.07, .235], [.03, .04, 0.]], (n, 1, 1))
        lift = floor._envelope(np.r_[np.full(35, -.15), .089, np.full(35, -.15)], 60)
        zero = np.zeros((n, 3))
        delta = floor._arm_ik(pose, lift, zero, 60, zero)
        steps = np.diff(pose, axis=1)
        after = (delta @ steps[..., None])[..., 0]
        np.testing.assert_allclose(np.linalg.norm(after, axis=2), np.linalg.norm(steps, axis=2), atol=1e-8)
        np.testing.assert_allclose((after-steps).sum(1), np.stack([np.zeros(n), np.zeros(n), lift], 1), atol=1e-8)
        self.assertGreaterEqual(lift[35], .089)
        self.assertEqual(lift[0], 0.)

    def test_straight_elbow_does_not_invent_a_pole(self):
        pose = np.array([[[0., 0., .5], [0., 0., .25], [0., 0., 0.]]])
        zero = np.zeros((1, 3))
        self.assertIsNone(floor._arm_ik(pose, np.array([.04]), zero, 30, zero))

    def test_no_flip_for_uncertain_or_brief_palm_orientation(self):
        norm = np.zeros((40, 3))
        norm[21:23] = [.6, 0., -.8]
        turn = floor._palm_rotation(norm, np.full(40, .12), 60)
        np.testing.assert_array_equal(turn, np.tile(np.eye(3), (40, 1, 1)))

    def test_supported_palm_stays_rigid(self):
        normal = np.tile([0., .6, -.8], (90, 1))
        depth = np.full(90, -.1)
        depth[20:70] = .12
        turn = floor._palm_rotation(normal, depth, 60)
        np.testing.assert_allclose(turn[45] @ normal[45], [0., 0., -1.], atol=1e-6)
        np.testing.assert_allclose(np.linalg.det(turn), 1., atol=1e-8)
        np.testing.assert_allclose(turn[0], np.eye(3), atol=1e-8)

    def test_sideways_clearance_and_unreachable_target(self):
        points = np.tile([[0., 0., .45], [.09, -.07, .235], [.03, .04, 0.]], (90, 1, 1))
        zero = np.zeros((90, 3))
        lift = np.full(90, .10)
        lateral = np.tile([.05, .02, 0.], (90, 1))
        ik = floor._arm_ik(points, lift, zero, 60, lateral)
        vec = np.diff(points, axis=1)
        target = ((ik @ vec[..., None])[..., 0]-vec).sum(1)
        np.testing.assert_allclose(target, lateral+[0., 0., .10], atol=1e-7)
        self.assertIsNone(floor._arm_ik(points, lift, zero, 60, lateral*15))


class BraceTests(unittest.TestCase):
    def test_requires_continuous_bilateral_support(self):
        y = np.zeros((120, 22))
        y[:, 16:18] = .52
        y[:, 20:22] = .35
        y[12:80, 20:22] = .18
        y[30:44, 20:22] = .01
        self.assertEqual(list(brace._windows(y, 30)), [(12, 80)])
        self.assertEqual(list(brace._windows(y, 60)), [(12, 80)])
        y[37:44, 21] = .2
        self.assertEqual(list(brace._windows(y, 60)), [])
        y[30:44, 21] = .35
        self.assertEqual(list(brace._windows(y, 30)), [])

    def test_rejects_reaching_down_and_brief_floor_taps(self):
        y = np.zeros((100, 22))
        y[:, 16:18] = .18
        y[:, 20:22] = .04
        self.assertEqual(list(brace._windows(y, 30)), [])
        y[:, 16:18] = .6
        self.assertEqual(list(brace._windows(y, 30)), [])
        y[:, 20:22] = .4
        y[10:20, 20:22] = .005
        self.assertEqual(list(brace._windows(y, 30)), [])

    def test_contact_plane_includes_heel_and_finger_pads(self):
        span = .09
        xy = np.array([[.01, 0.]]+[[.155, d*span] for d in (-.35, -.115, .115, .35)])
        for sign in (-1., 1.):
            z = .037 - xy[:, 0]*.105 + sign*xy[:, 1]*.03
            skin = np.column_stack((xy, z))
            rotation, height = brace._fit(skin, span)
            np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-7)
            self.assertAlmostEqual(np.linalg.det(rotation), 1.)
            np.testing.assert_allclose(height - skin @ rotation[2], .0017, atol=1e-7)
