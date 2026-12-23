"""Rotation-only calibration on straight, lowered, folded and asymmetric arms."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

from mocap.retarget import solver
from mocap.retarget.fusion_reference import arm_reference


class FusionReferenceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.source = rng.uniform(-.1, .1, (22, 3))
        self.raw = np.zeros((52, 3))
        self.hands = np.zeros((2, 4, 3))
        for side, sign in enumerate((1, -1)):
            self.source[16 + side:22:2] = np.array([[.2, 1., 0.], [.5, 1., 0.], [.8, 1., 0.]]) * [sign, 1, 1]
            self.hands[side] = [[sign*.08, 0, z] for z in (.03, .01, -.01, -.03)]
            self.raw[20 + side] = self.source[20 + side]
            ids = np.array([22, 25, 31, 28]) + side*15
            self.raw[ids] = self.raw[20 + side] + self.hands[side]

    def test_existing_t_pose_is_identity(self):
        rotations = arm_reference(self.source, self.source, self.raw, self.hands)
        np.testing.assert_array_equal(rotations, np.tile(np.eye(3), (6, 1, 1)))

    def test_different_proportions_and_arbitrary_elbows_preserve_motion(self):
        rng = np.random.default_rng(24)
        source_world = Rotation.random(22*4, random_state=rng).as_matrix().reshape(4,22,3,3)
        source_world[0] = np.eye(3)
        originals = source_world.copy()
        for turns in (Rotation.from_euler('z', [-55, 42, -55, 42, -55, 42], degrees=True).as_matrix(),
                      Rotation.from_euler('z', [180, -180, 90, 0, 10, 32], degrees=True).as_matrix(),
                      *Rotation.random(60, random_state=rng).as_matrix().reshape(-1,6,3,3)):
            target = self.source.copy()
            for j in range(16, 20):
                target[j+2] = target[j] + turns[j-16] @ (self.source[j+2]-self.source[j]) * (.72 + .12*(j-16))
            before = target.copy()
            hands = self.hands @ turns[4:].transpose(0,2,1)
            correction = arm_reference(self.source, target, self.raw, hands)
            np.testing.assert_allclose(np.linalg.det(correction), 1., atol=1e-10)
            local = solver.baseline(source_world, self.source, target, arms=correction)
            points, world = solver.fk(local, target, np.zeros((4,3)))
            for j in range(16,20):
                d = self.source[j+2]-self.source[j]
                expected = source_world[:,j] @ (d/np.linalg.norm(d))
                segment = points[:,j+2]-points[:,j]
                np.testing.assert_allclose(segment, expected*np.linalg.norm(target[j+2]-target[j]), atol=1e-10)
            actual = hands @ world[:,20:22].swapaxes(-2,-1)
            expected = self.hands @ source_world[:,20:22].swapaxes(-2,-1)
            np.testing.assert_allclose(actual, expected, atol=1e-10)
            np.testing.assert_array_equal(target, before)
            np.testing.assert_array_equal(source_world, originals)

    def test_legacy_or_degenerate_hand_keeps_minimum_swing(self):
        target = self.source.copy()
        target[20] += [.01, -.1, .12]
        clip = np.tile(np.eye(3), (2,22,1,1))
        old = solver.baseline(clip, self.source, target)
        for hands in (None, np.zeros_like(self.hands), np.full_like(self.hands, np.nan)):
            arms = arm_reference(self.source, target, self.raw, hands)
            np.testing.assert_array_equal(old, solver.baseline(clip, self.source, target, arms=arms))
        target[20] = target[18]
        with self.assertRaisesRegex(ValueError, 'mapping'):
            arm_reference(self.source, target)
