"""Synthetic SMPL-H capsule tests independent of model files or a GPU."""
import json
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from mocap.fusion_collision import _closest, _fk, correct_arm_collisions


def clip(scene="clear", n=33):
    # Place the desired test configuration directly in the rest skeleton.
    rest = np.zeros((52, 3))
    rest[[3, 6, 9, 12, 15], 1] = [.11, .24, .30, .51, .58]
    for side, sign in enumerate((1, -1)):
        rest[[1+side, 4+side, 7+side, 10+side]] = [
            [.07*sign, -.09, 0], [.10*sign, -.47, 0],
            [.09*sign, -.86, 0], [.10*sign, -.92, .08]]
        rest[[13+side, 16+side, 18+side, 20+side]] = [
            [.08*sign, .42, 0], [.17*sign, .45, 0],
            [.43*sign, .45, 0], [.68*sign, .45, 0]]
    if scene == "torso":
        rest[[18, 20]] = [[.23, .34, .16], [.025, .19, .09]]
    elif scene == "head":
        rest[[18, 20]] = [[.25, .48, .17], [.08, .615, .066]]
    elif scene == "leg":
        rest[[18, 20]] = [[.265, .2, .11], [.13, -.04, .08]]
    elif scene == "palms":
        rest[[18, 20, 19, 21]] = [
            [.28, .29, .15], [.12, .32, .28], [-.28, .29, .15], [-.12, .32, .28]]
    elif scene == "forearms":
        rest[[18, 20, 19, 21]] = [
            [.21, .29, .25], [-.08, .32, .25], [-.21, .29, .30], [.08, .32, .30]]
    for side, sign in enumerate((1, -1)):
        direction = [-sign, 0, 0] if scene == "palms" else [0, 0, 1]
        rest[22+side*15:37+side*15] = rest[20+side] + .1*np.array(direction)
    pose = np.broadcast_to(np.eye(3, dtype=np.float32)[:, :2].ravel(), (n, 52, 6)).copy()
    trans = np.zeros((n, 3), dtype=np.float32)
    return pose, trans, rest


class CollisionTests(unittest.TestCase):
    def test_clear_pose_is_bit_identical_at_any_duration(self):
        for frames in (0, 1, 7, 400):
            p, trans, rest = clip(n=frames)
            result, report = correct_arm_collisions(p, trans, rest, 60)
            np.testing.assert_array_equal(result, p)
            self.assertEqual(report["affected_frames"], 0)
            self.assertEqual(report["before_mm"], 0.)

    def test_overlap_reduced_and_world_hand_orientation_preserved(self):
        for scene in ("torso", "head", "leg", "palms", "forearms"):
            with self.subTest(scene=scene):
                p, trans, rest = clip(scene)
                # Whole-body rotation and moving origin must not change the IK.
                p[:, 0] = Rotation.from_euler("y", np.linspace(-1, 1, len(p))).as_matrix()[:, :, :2].reshape(-1, 6)
                trans[:, 0] = np.linspace(-1., 1., len(p))
                inputs = (p.copy(), trans.copy(), rest.copy())
                result, report = correct_arm_collisions(p, trans, rest, 60)
                self.assertGreater(report["before_mm"], 0)
                self.assertLess(report["after_mm"], .30*report["before_mm"])
                self.assertEqual(result.dtype, p.dtype)
                self.assertTrue(np.isfinite(result).all())
                json.dumps(report, allow_nan=False)
                for source, original in zip((p, trans, rest), inputs):
                    np.testing.assert_array_equal(source, original)
                np.testing.assert_array_equal(result[:, :16], p[:, :16])
                np.testing.assert_array_equal(result[:, 22:], p[:, 22:])
                j, w = _fk(p, trans, rest)
                k, x = _fk(result, trans, rest)
                np.testing.assert_allclose(w[:, 20:22], x[:, 20:22], atol=2e-6)
                self.assertLessEqual(np.linalg.norm(j-k, axis=-1).max(), .065001)
                for joint in (16, 17, 18, 19):
                    np.testing.assert_allclose(np.linalg.norm(j[:, joint+2]-j[:, joint], axis=-1),
                                               np.linalg.norm(k[:, joint+2]-k[:, joint], axis=-1), atol=1e-6)

    def test_contact_fades_without_block_boundary_or_off_clip_drift(self):
        p, t, rest = clip("torso", 800)
        angle = np.clip((np.abs(np.arange(800)-385)-9)*.055, 0, .9)
        p[:, 16] = Rotation.from_euler("y", angle).as_matrix()[:, :, :2].reshape(-1, 6)
        result, _ = correct_arm_collisions(p, t, rest, 60)
        middle, _ = correct_arm_collisions(p[300:470], t[300:470], rest, 60)
        np.testing.assert_allclose(middle, result[300:470], atol=1e-7)
        np.testing.assert_array_equal(result[:300], p[:300])
        np.testing.assert_array_equal(result[470:], p[470:])
        np.testing.assert_array_equal(result[:, [17, 19, 21]], p[:, [17, 19, 21]])
        shift = (_fk(result, t, rest)[0]-_fk(p, t, rest)[0])[:, 20]
        self.assertLess(np.linalg.norm(np.diff(shift, axis=0), axis=-1).max(), .009)

    def test_capsule_parallel_crossing_and_zero_length(self):
        a = np.zeros((3, 3))
        b = np.array([[1., 0, 0], [1., 0, 0], [0., 0, 0]])
        c = np.array([[.25, 1, 0], [.5, -1, 0], [0., .5, 0]])
        d = np.array([[1., 1, 0], [.5, 1, 0], [0., .5, 0]])
        dist, fraction = _closest(a, b, c, d)
        np.testing.assert_allclose(np.linalg.norm(dist, axis=-1), [1., 0., .5])
        np.testing.assert_allclose(fraction[:, 0], [.25, .5, 0.])

    def test_finite_limited_response_for_coincident_palms(self):
        p, t, rest = clip("palms")
        rest[20] = rest[21] = [0., .32, .28]
        result, report = correct_arm_collisions(p, t, rest, 30)
        self.assertTrue(np.isfinite(result).all())
        self.assertLessEqual(report["max_wrist_shift_mm"], 65.001)
        self.assertLessEqual(report["after_mm"], report["before_mm"]+1e-6)

    def test_reject_invalid_geometry_or_rate(self):
        p, t, rest = clip()
        for bad in ((p, t, rest, 0), (p, t[1:], rest, 25), (p, t, rest[:21], 25),
                    (p*np.nan, t, rest, 60), (p*0, t, rest, 60)):
            with self.assertRaises(ValueError):
                correct_arm_collisions(*bad)


if __name__ == "__main__":
    unittest.main()
