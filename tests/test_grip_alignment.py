"""Verify the world cylinder obtained after the IK weight is applied once."""
from unittest.mock import patch
import unittest

import numpy as np

from mocap.retarget import grip_alignment, grip_lock
from mocap.retarget.full_body_ik import Approach, _quat, _turn, _weighted_turn


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        n = 100
        roles = {}
        self.bind = np.tile(np.eye(4), (6, 1, 1))
        self.bind[:, :3, :3] *= .01
        self.samples = np.zeros((n, 2, 7), np.float32)
        self.frames = np.tile(np.eye(4), (n, 7, 1, 1))
        self.shaft = np.tile([0., 1., .1, 1., 0., 0., .6], (n, 1))
        for j, name in enumerate(('LeftHand', 'RightHand')):
            roles.update({name: j, name+'Index1': 2+j, name+'Pinky1': 4+j})
            sign = 1.-2*j
            self.bind[j, :3, 3] = [.13*sign, 1., 0.]
            self.bind[j+2, 0, 3] = .08
            self.samples[:, j, :3] = self.bind[j, :3, 3]+[0., 0., .1]
            self.samples[:, j, 3] = sign
            self.samples[:, j, 6] = 1.
        self.anchors = dict(roles=roles, bind=self.bind, frames=n)

    def solve(self):
        with patch.object(grip_lock, '_read', return_value=(self.samples, .032)):
            return grip_lock.build(None, self.frames, self.anchors, 60., shaft=self.shaft)

    def centres(self, tracks, side):
        pos, rot, w = tracks[('LeftHand', 'RightHand')[side]]
        start = self.bind[side, :3, 3]
        points = start+w[:, None]*(pos-start)
        for i in np.flatnonzero((w>0.) & (w<1.)):
            q = _quat(rot[i])
            norm = np.linalg.norm(q[1:])
            rot[i] = _turn(q[1:]*(2.*np.arctan2(norm, q[0])*w[i]/max(norm, 1.e-10)))
        return points + (rot @ (self.samples[:, side, :3]-start)[:, :, None])[:, :, 0]

    def test_paired_finite_axis_and_opposing_anatomical_directions(self):
        self.shaft[:, :3] += [.4, .11, -.07]
        self.shaft[:, 3:6] = [.8, 0., .6]
        original = self.samples.copy()
        tracks = self.solve()
        centres = []
        for side, role in enumerate(('LeftHand', 'RightHand')):
            axis = self.shaft[:, 3:6]
            c = self.centres(tracks, side) - self.shaft[:, :3]
            centres.append(c)
            np.testing.assert_allclose(np.cross(c, axis), 0., atol=1e-8)
            np.testing.assert_allclose(tracks[role][1][:, :, 0], axis, atol=1e-8)
            self.assertLessEqual(np.linalg.norm(c, axis=1).max(), .3-.55*.08+1.e-8)
        self.assertGreaterEqual(np.linalg.norm(centres[0]-centres[1], axis=1).min(), .088-1.e-8)
        np.testing.assert_array_equal(original, self.samples)

    def test_storage_sign_flips_and_perpendicular_crossing_preserve_rotation(self):
        self.samples[:, 1, 6] = 0.
        angle = np.radians(np.linspace(45., 125., len(self.samples)))
        self.shaft[:, 3:5] = np.column_stack((np.cos(angle), np.sin(angle)))
        self.shaft[1::2, 3:6] *= -1.
        rotation = self.solve()['LeftHand'][1]
        np.testing.assert_allclose(rotation[:, 0, 0], np.cos(angle), atol=1.e-8)
        self.assertLess(np.linalg.norm(np.diff(rotation, axis=0), axis=(1, 2)).max(), .025)

    def test_edit_crossing_half_turn_uses_one_arc_during_approach(self):
        z = np.array([0., 0., 1.])
        swing = _turn(z*np.radians(140.))
        target = np.tile(np.eye(3), (7, 1, 1))
        turns = np.tile(swing, (7, 1, 1))
        points = np.zeros((7, 3))
        leads = grip_alignment._approach(np.arange(7)==6, 60., points, turns,
                                         np.ones(7, bool), points, target)
        poses = []
        for i, angle in enumerate([-53., -47., -41., -36., -32., -28.]):
            _, _, orientation, amount = leads[i]
            current = _turn(z*np.radians(angle))
            actual = _weighted_turn(current, orientation, amount) @ current
            expected = _turn(z*np.radians(angle+(140.-angle)*amount))
            np.testing.assert_allclose(actual, expected, atol=1.e-10)
            poses.append(actual)
        self.assertLess(np.linalg.norm(np.diff(poses, axis=0), axis=(1, 2)).max(), 1.2)

    def test_small_wrist_edits_never_turn_the_long_way(self):
        z = np.array([0., 0., 1.])
        reference = _turn(z*np.radians(179.99))
        for angle in (-10., -1., 0., 1., 10.):
            small = _turn(z*np.radians(angle))
            got = _weighted_turn(np.eye(3), Approach(small, reference), .5)
            np.testing.assert_allclose(got, _turn(z*np.radians(.5*angle)), atol=1.e-10)

    def test_approach_is_eased_once_about_palm_then_free(self):
        self.samples[:, 1, 6] = 0.
        self.samples[:6, 0, 6] = [0., .1, .2, .5, .8, 1.]
        self.samples[60:70, 0, 6] = 0.
        self.shaft[:, 3:6] = [.6, 0., .8]
        self.shaft[70:, 3:6] *= -1.
        tracks = self.solve()
        p = self.samples[:, 0, :3].astype(float)
        d = self.shaft[:, 3:6]
        c = self.shaft[:, :3]
        target = c+np.sum((p-c)*d, axis=1)[:, None]*d
        w = self.samples[:, 0, 6:]
        np.testing.assert_allclose(self.centres(tracks, 0), p+w*(target-p), atol=1.e-8)
        self.assertNotIn('RightHand', tracks)

    def test_weak_incoming_hand_does_not_displace_closed_hand(self):
        self.samples[:, 1, :3] = self.samples[:, 0, :3]
        self.samples[:10, 1, 6] = .2
        tracks = self.solve()
        left, right = (self.centres(tracks, j) for j in (0, 1))
        np.testing.assert_allclose(left[:10], self.samples[:10, 0, :3], atol=1.e-8)
        np.testing.assert_allclose(np.linalg.norm(left[10:]-right[10:], axis=1), .088, atol=1.e-8)

    def test_missing_axis_keeps_wrist_and_invalid_track_is_rejected(self):
        self.shaft[:] = 0.
        pos, rot, _ = self.solve()['LeftHand']
        np.testing.assert_allclose(pos, np.tile(self.bind[0, :3, 3], (len(pos), 1)))
        np.testing.assert_array_equal(rot, self.frames[:, 0, :3, :3])
        self.shaft[5, 6] = .5
        with self.assertRaises(ValueError):
            self.solve()
