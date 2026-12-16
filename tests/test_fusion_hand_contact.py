"""Hand clearance checks with synthetic joints and no licensed model files."""
import unittest
from unittest.mock import patch

import numpy as np

from mocap.fusion_collision import _fk
from mocap import fusion_hand_contact as contact


def fixture(frames=81):
    pose = np.broadcast_to(np.eye(3)[:, :2].reshape(6), (frames, 52, 6)).astype(np.float32)
    rest = np.zeros((52, 3))
    rest[12] = [0., 1.4, 0.]
    rest[15] = [0., 1.5, 0.]
    for side, sign in ((0, 1), (1, -1)):
        rest[13+side] = [sign*.08, 1.36, 0.]
        rest[16+side] = [sign*.16, 1.36, 0.]
        rest[18+side] = [sign*.31, 1.20, .14]
        rest[20+side] = [sign*.19, 1.42, .17]
    return pose, np.zeros((frames, 3)), rest, 60., np.zeros(16)


class HandClearance(unittest.TestCase):
    def test_surface_orientation_and_neck_boundary(self):
        # A patch of skin with its outward normal pointing forward.
        v = np.array([[-.1, -.1, 0.], [.1, -.1, 0.], [.1, .1, 0.],
                      [-.1, .1, 0.], [0., 0., 0.], [0., 0., -.012], [0., 0., .012]])
        faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
        groups = faces, np.ones(4, bool), [[5], [6]]
        planes = contact._contact(v, groups, [True, True])
        np.testing.assert_allclose(planes[0], [0., 0., 1., .012], atol=1e-8)
        np.testing.assert_array_equal(planes[1], 0.)
        np.testing.assert_array_equal(contact._contact(v, groups, [False, True]), 0.)

    def test_clear_pose_and_invalid_input(self):
        args = fixture()
        with patch.object(contact, "_planes", return_value=np.zeros((81, 2, 4))):
            out, info = contact.correct_hand_contacts(*args)
        np.testing.assert_array_equal(out, args[0])
        self.assertEqual(info['affected_frames'], 0)
        args[0][0, 20, 1] = np.nan
        with self.assertRaises(ValueError):
            contact.correct_hand_contacts(*args)

    def test_smooth_bounded_and_rigid(self):
        args = fixture()
        pose, trans, rest, _, _ = args
        for depth in (.018, .15):
            planes = np.zeros((len(pose), 2, 4))
            planes[35:46, 0, :] = [0., 0., 1., depth]
            with patch.object(contact, "_planes", return_value=planes):
                out, report = contact.correct_hand_contacts(*args)
            before, rb = _fk(pose, trans, rest)
            after, ra = _fk(out, trans, rest)
            np.testing.assert_array_equal(out[:, :16], pose[:, :16])
            np.testing.assert_array_equal(out[:, 22:], pose[:, 22:])
            np.testing.assert_array_equal(out[:, [17, 19, 21]], pose[:, [17, 19, 21]])
            np.testing.assert_array_equal(out[[0, -1]], pose[[0, -1]])
            np.testing.assert_allclose(rb[:, 20], ra[:, 20], atol=1e-6)
            for joint in (18, 20):
                def distance(points):
                    return np.linalg.norm(points[:, joint]-points[:, joint-2], axis=-1)
                np.testing.assert_allclose(distance(before), distance(after), atol=1e-7)
            self.assertGreater(after[40, 20, 2]-before[40, 20, 2], .012)
            self.assertLessEqual(report['max_wrist_shift_mm'], 40.)
            self.assertLess(report['max_shift_step_mm'], 10.)


if __name__ == '__main__':
    unittest.main()

