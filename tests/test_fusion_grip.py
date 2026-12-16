import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from mocap.fusion_grip import hold_fingers


def sample(fps=60):
    n = 2*fps
    pose = np.broadcast_to(np.eye(3)[:, :2].reshape(6), (n, 52, 6)).copy()
    phase = np.linspace(0., 1., n)
    motion = Rotation.from_euler('z', phase).as_matrix()[:, :, :2].reshape(n, 6)
    pose[:, 20:22] = motion[:, None]
    pose[:, 22:37] = Rotation.from_euler('z', -1.).as_matrix()[:, :2].reshape(6)
    pose[:, 37:] = motion[:, None]
    hands = np.ones((n, 2, 21, 3))
    hands[:, :, :, 0] = np.array([300., 850.])[:, None]
    hands[:, :, :, 1] = 330. + 2.*np.arange(21)
    boxes = np.tile([200., 20., 920., 700.], (n, 1))
    return pose, hands, boxes, np.ones(n, bool), (1280, 720), fps


class GripTest(unittest.TestCase):
    def test_confident_points_on_other_hand(self):
        data = sample()
        pose, hands = data[:2]
        hands[25:60, 0, 2:] = hands[25:60, 1, 2:]
        pose[25:60, 22:37] = pose[25:60, :15]
        original = pose.copy()
        result, report = hold_fingers(*data)
        self.assertEqual(len(report["left"]), 1)
        self.assertFalse(report["right"])
        np.testing.assert_array_equal(result[:, :22], pose[:, :22])
        np.testing.assert_array_equal(result[:, 37:], pose[:, 37:])
        np.testing.assert_array_equal(result[25:60, 22:37], result[:35, 22:37])
        np.testing.assert_array_equal(pose, original)

    def test_opens_on_reacquisition_at_both_rates(self):
        for fps in (30, 60):
            data = sample(fps)
            pose, hands = data[:2]
            hands[fps//2:fps, 0, 1:, 2] = .05
            pose[fps//2:, 22:37] = pose[fps//2:, :15]
            out, _ = hold_fingers(*data)
            np.testing.assert_array_equal(out[fps-1, 22], pose[0, 22])
            np.testing.assert_array_equal(out[-1, 22], pose[-1, 22])
            angle = np.arctan2(out[:, 22, 2], out[:, 22, 0])
            self.assertLess(float(np.max(np.diff(angle))), .39)
            self.assertGreaterEqual(float(np.min(np.diff(angle))), -1e-8)

    def test_long_loss_waits_for_confirmed_return(self):
        data = sample(30)
        pose, hands = data[:2]
        hands[13:42, 0, :, 2] = .05
        hands[42:47, 0, :, 2] = .35
        pose[13:, 22:37] = Rotation.from_euler('z', .57).as_matrix()[:, :2].reshape(6)
        result, _ = hold_fingers(*data)
        np.testing.assert_array_equal(result[46, 22], pose[0, 22])
        np.testing.assert_array_equal(result[-1, 22], pose[-1, 22])
        angle = np.arctan2(result[:, 22, 2], result[:, 22, 0])
        self.assertLess(float(np.max(np.abs(np.diff(angle)))), .42)

    def test_cropped_end_and_single_frame(self):
        data = sample()
        pose, hands = data[:2]
        hands[30, 1, 0, 0] = -1
        hands[99:, 1, :, 1] += 500
        result, report = hold_fingers(*data)
        self.assertEqual(len(report["right"]), 2)
        np.testing.assert_array_equal(result[30, 37:], pose[29, 37:])
        np.testing.assert_array_equal(result[100, 37:], result[-1, 37:])

    def test_visible_open_hand_passes_unchanged(self):
        data = sample()
        pose = data[0]
        pose[45:, 22:37] = pose[45:, :15]
        result, report = hold_fingers(*data)
        np.testing.assert_array_equal(result, pose)
        self.assertEqual(report, {"left": [], "right": []})

    def test_no_anchor_or_no_observations(self):
        for visibility in ("lost", "missing", "low", "leading"):
            data = list(sample())
            if visibility == "lost":
                data[3][:] = False
            elif visibility == "missing":
                data[1] = None
            elif visibility == "low":
                data[1][..., 2] = .1
            else:
                data[1][:20, ..., 2] = .1
            out, _ = hold_fingers(*data)
            np.testing.assert_array_equal(out, data[0])

