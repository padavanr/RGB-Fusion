import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from mocap.retarget.fusion_fingers import (
    _basis, _crossing, _minimum_roll, _rigid_surfaces, _roll_matrix, apply,
)


def sample():
    points = {"left": [0., 0., 0.], "right": [0., 0., 0.]}
    tips = {}
    mapping = {}
    for side, sign in (("Left", 1), ("Right", -1)):
        for finger, x in zip(("Thumb", "Index", "Middle", "Ring", "Pinky"),
                             (.029, .030, .010, -.010, -.030)):
            for joint in range(3):
                name = f"custom_{len(points)}"
                mapping[f"{side}Hand{finger}{joint+1}"] = name
                if finger == "Thumb":
                    points[name] = [sign*(x+.015*joint), .020+.023*joint, -.012*joint]
                else:
                    points[name] = [sign*x, .090+.030*joint, 0.]
            tips[name] = np.asarray(points[name]) + [0., .020, 0.]
    data = {"names": [""]*20 + ["left", "right"], "world": np.tile(np.eye(3), (3, 22, 1, 1))}
    angles = np.zeros((3, 2, 5, 3))
    angles[1:] = [75., 93., 54.]
    angles[1:, :, 0] = [42., 55., 40.]
    rig = {"semantic": {"easy_fingers": mapping}}
    return dict(rig=rig, rest=np.asarray(list(points.values())),
                indices={key: i for i, key in enumerate(points)}, A=np.eye(3), data=data,
                hand_angles=angles, thumb_spread=np.tile([0., 40., 40.], (2, 1)), tips=tips)


class FingersTest(unittest.TestCase):
    def test_mirrored_hands_open_and_closed(self):
        params = sample()
        key = params["rig"]["semantic"]["easy_fingers"]
        result = {}
        apply(**params, extra=result)
        self.assertEqual(len(result), 30)
        for matrices in result.values():
            np.testing.assert_allclose(np.linalg.det(matrices), 1., atol=1e-8)
            np.testing.assert_allclose(matrices[1], matrices[2], atol=1e-8)
        for side in ("Left", "Right"):
            for name in ("Index", "Middle", "Ring", "Pinky"):
                m = result[key[side + "Hand" + name + "1"]]
                self.assertGreater(m[0, 1, 1], .97)
                self.assertLess(m[1, 2, 1], -.75)

    def test_rest_axes_and_unreliable_tails(self):
        params = sample()
        original, rotated = {}, {}
        apply(**params, extra=original)
        rot = np.array([[0., -1., 0.], [0., 0., 1.], [-1., 0., 0.]])
        params["rest"] = params["rest"] @ rot.T
        params["tips"] = {key: rot @ tip for key, tip in params["tips"].items()}
        params["tails"] = params["rest"] + [.05, 0., 0.]
        apply(**params, extra=rotated)
        for name, matrices in original.items():
            np.testing.assert_allclose(rotated[name], rot @ matrices @ rot.T, atol=1e-8)

    def test_incomplete_mapping_uses_valid_segments(self):
        params = sample()
        key = params["rig"]["semantic"]["easy_fingers"]
        for role in ("LeftHandThumb3", "LeftHandRing2", "LeftHandPinky1",
                     "LeftHandPinky2", "LeftHandPinky3", "RightHandIndex1"):
            del key[role]
        params["tails"] = params["rest"] + [0., .025, 0.]
        result = {}
        apply(**params, extra=result)
        self.assertEqual(set(result), set(key.values()))
        for matrices in result.values():
            self.assertTrue(np.isfinite(matrices).all())
            np.testing.assert_allclose(np.linalg.det(matrices), 1., atol=1e-8)

    def test_wide_two_link_thumb_closes_only_on_grasp(self):
        params = sample()
        key = params["rig"]["semantic"]["easy_fingers"]
        del key["LeftHandThumb3"]
        n1, n2 = key["LeftHandThumb1"], key["LeftHandThumb2"]
        i1, i2 = params["indices"][n1], params["indices"][n2]
        params["rest"][i1] = [.050, .025, 0.]
        params["rest"][i2] = [.060, .050, 0.]
        params["tips"][n2] = np.array([.062, .075, -.006])
        params["hand_angles"][:, 0, 0] = [26., 20., 12.]
        params["thumb_spread"][0] = [0., 0., 40.]
        result = {}
        apply(**params, extra=result)
        axis = params["rest"][i2] - params["rest"][i1]
        matrices = result[n1]
        direction = matrices @ (axis / np.linalg.norm(axis))
        open_angle = np.degrees(np.arcsin(direction[0, 0]))
        self.assertAlmostEqual(open_angle, 28. + 10.*(1. - 26./55.), delta=.6)
        np.testing.assert_array_equal(matrices[0], matrices[1])
        self.assertLess(direction[2, 0], direction[0, 0])
        self.assertLess(direction[2, 2], direction[0, 2])

    def test_unreliable_skin_tip_falls_back_to_parent_axis(self):
        params = sample()
        key = params["rig"]["semantic"]["easy_fingers"]["LeftHandMiddle3"]
        head = params["rest"][params["indices"][key]]
        params["tips"][key] = head + [.003, .001, -.003]
        params["tails"] = params["rest"] + [.05, 0., 0.]
        result = {}
        apply(**params, extra=result)
        self.assertGreater(result[key][0, 1, 1], .99)

    def test_smooth_close_release_is_sampling_independent(self):
        def track(fps):
            params = sample()
            n = 4 * fps + 1
            u = .5 - .5 * np.cos(np.linspace(0., 2. * np.pi, n))
            # Include a full wrist rotation around the finger axes.
            spins = np.linspace(0., 2. * np.pi, n)
            world = np.tile(np.eye(3), (n, 22, 1, 1))
            for hand, sign in ((20, 1.), (21, -1.)):
                world[:, hand, 0, 0] = world[:, hand, 1, 1] = np.cos(spins)
                world[:, hand, 1, 0] = sign * np.sin(spins)
                world[:, hand, 0, 1] = -sign * np.sin(spins)
            closed = params["hand_angles"][1]
            opened = np.tile([5., 6., 3.], (2, 5, 1))
            opened[:, 0] = [16., 12., 6.]
            params["data"]["world"] = world
            params["hand_angles"] = opened + u[:, None, None, None] * (closed - opened)
            params["thumb_spread"] = np.tile(40. * (1. - (1. - u)**3), (2, 1))
            result = {}
            apply(**params, extra=result)
            for role, name in params["rig"]["semantic"]["easy_fingers"].items():
                hand = 20 if role.startswith("Left") else 21
                # A continuous grip must produce the same local pose on release.
                local = world[:, hand].swapaxes(-1, -2) @ result[name]
                np.testing.assert_allclose(local, local[::-1], atol=1e-8)
                delta = local[1:] @ local[:-1].swapaxes(-1, -2)
                cosine = .5 * (np.trace(delta, axis1=-2, axis2=-1) - 1.)
                self.assertGreater(float(cosine.min()), np.cos(np.radians(8.)))
            return result
        low, high = track(30), track(60)
        for key in low:
            np.testing.assert_allclose(low[key], high[key][::2], atol=1e-8)

    def test_one_sided_hand_motion_does_not_change_other_hand(self):
        params = sample()
        params["hand_angles"][:, 1] = params["hand_angles"][0, 1]
        params["thumb_spread"][1] = 0.
        original = params["hand_angles"].copy()
        result = {}
        apply(**params, extra=result)
        np.testing.assert_array_equal(params["hand_angles"], original)
        for role, name in params["rig"]["semantic"]["easy_fingers"].items():
            if role.startswith("Right"):
                np.testing.assert_array_equal(result[name][0], result[name][1])

    def test_degenerate_rest_keeps_existing_controls(self):
        params = sample()
        params["rest"][:] = 0.
        original = {"custom_5": object()}
        result = original.copy()
        apply(**params, extra=result)
        self.assertEqual(result, original)


class RigidFingerTest(unittest.TestCase):
    @staticmethod
    def object_with_link(extra=(), bridge=False):
        class Triangles(list):
            def foreach_get(self, channel, output):
                assert channel == "vertices"
                output[:] = np.asarray(self).ravel()

        groups = [SimpleNamespace(index=i, name=n) for i, n in enumerate(
            ("base", "second", "third", "palm"))]
        weights = [[(0, 1.)]] * 3 + [extra or [(3, 1.)]]
        pts = [(0., 0., 0.), (1., 0., 0.), (0., 1., 0.), (0., 0., 1.)]
        vertices = [
            SimpleNamespace(index=i, co=point,
                            groups=[SimpleNamespace(group=g, weight=w) for g, w in row])
            for i, (point, row) in enumerate(zip(pts, weights))
        ]
        triangles = Triangles([(0, 1, 2)])
        if bridge:
            triangles.append((1, 2, 3))
        mesh = SimpleNamespace(vertices=vertices, loop_triangles=triangles,
                               calc_loop_triangles=lambda: None)
        return SimpleNamespace(vertex_groups=groups, data=mesh, matrix_world=np.eye(4))

    def test_only_disconnected_rigid_links_are_eligible(self):
        mapping = {"LeftHandIndex1": "base", "LeftHandIndex2": "second",
                   "LeftHandIndex3": "third"}
        for extra, bridge, eligible in (
            ((), False, True),
            ((), True, False),
            ([(0, .6), (1, .4)], False, False),
            ([(0, .002), (3, .998)], False, False),
            ([(0, .002), (1, .55), (2, .448)], False, True),
            ([(0, .002), (1, .55), (2, .448)], True, False),
        ):
            with self.subTest(extra=extra, bridge=bridge):
                obj = self.object_with_link(extra, bridge)
                surfaces = _rigid_surfaces([obj], mapping, np.eye(3))
                self.assertEqual("base" in surfaces, eligible)

    def test_contact_requires_crossing_both_surfaces(self):
        face = [[0, 1, 2]]
        a = (np.array([[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]]), face)
        b = (np.array([[0., 0., -1.], [0., 0., 1.], [0., 2., 0.]]), face)
        self.assertTrue(_crossing(a, b, [(0, 0)]))
        self.assertFalse(_crossing(a, b, []))
        self.assertFalse(_crossing(a, a, [(0, 0)]))
        b[0][0, 2] = 0.
        self.assertFalse(_crossing(a, b, [(0, 0)]))

    def test_least_roll_respects_all_neighbours(self):
        angles = np.arange(-2., 3.)
        allowed = np.ones((3, len(angles), len(angles)), dtype=bool)
        np.testing.assert_array_equal(_minimum_roll(angles, allowed), np.zeros(4))
        allowed[1] = False
        allowed[1, 2, 3] = True
        allowed[1, 0, 2] = True
        # The locally cheapest middle pair forces a larger correction
        # on the pinky. A solution must minimise over the entire hand.
        allowed[2, 3, 1:] = False
        np.testing.assert_array_equal(_minimum_roll(angles, allowed), [0., -2., 0., 0.])
        allowed[0] = False
        self.assertIsNone(_minimum_roll(angles, allowed))

    def test_single_local_roll_preserves_axes_and_angular_motion(self):
        params = sample()
        key = params["rig"]["semantic"]["easy_fingers"]
        name = key["LeftHandMiddle1"]
        index = params["indices"]
        rest = params["rest"]
        axis = rest[index[key["LeftHandMiddle2"]]] - rest[index[name]]
        frame = _basis(axis, np.array([1., 0., 0.]))
        roll = frame @ _roll_matrix(25.) @ frame.T
        before, after = {}, {}
        apply(**params, extra=before)
        with patch("mocap.retarget.fusion_fingers._rigid_rolls", return_value={name: roll}):
            apply(**params, extra=after)
        for bone in before:
            if bone != name:
                np.testing.assert_array_equal(before[bone], after[bone])
        a, b = before[name], after[name]
        np.testing.assert_allclose(a @ axis, b @ axis, atol=1e-10)
        np.testing.assert_allclose(a.swapaxes(-1, -2) @ b,
                                   np.broadcast_to(roll, a.shape), atol=1e-10)
        np.testing.assert_allclose(a[1:] @ a[:-1].swapaxes(-1, -2),
                                   b[1:] @ b[:-1].swapaxes(-1, -2), atol=1e-10)


if __name__ == "__main__":
    unittest.main()
