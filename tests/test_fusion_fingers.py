import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from mocap.retarget.fusion_fingers import (
    _basis, _crossing, _minimum_roll, _rigid_surfaces, _roll_matrix, apply,
)
from mocap.retarget.fusion_handle import handle_frame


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
    def test_short_cc_hand_relief_is_local_and_requires_a_confirmed_fist(self):
        params = sample()
        mapping = params["rig"]["semantic"]["easy_fingers"]
        indices = params["indices"]
        rest = params["rest"]
        for side in ("Left", "Right"):
            # Short first links relative to the second ones, mirrored hands.
            for finger, ratio in (("Index", 1.15), ("Thumb", .75)):
                a, b, c = [indices[mapping[side + "Hand" + finger + str(j)]] for j in (1, 2, 3)]
                rest[c] = rest[b] + (rest[b] - rest[a]) / ratio
        params["thumb_spread"][:, 1] = 0.
        original = params["hand_angles"].copy()
        ordinary, cc = {}, {}
        apply(**params, extra=ordinary)
        old_names = mapping.copy()
        for role, name in old_names.items():
            side, suffix = role.split("Hand")
            new = f"Rig:CC_Base_{side[0]}_{suffix}"
            mapping[role] = new
            indices[new] = indices.pop(name)
            if name in params["tips"]:
                params["tips"][new] = params["tips"].pop(name)
        apply(**params, extra=cc)
        np.testing.assert_array_equal(original, params["hand_angles"])
        for role, name in mapping.items():
            before, after = ordinary[old_names[role]], cc[name]
            np.testing.assert_array_equal(before[:2], after[:2])
            if role.endswith(("Index2", "Index3")):
                # Only the middle hinge opens. Both downstream directions
                # rotate together without changing fingertip flexion.
                delta = before[2] @ after[2].T
                self.assertAlmostEqual(np.degrees(np.arccos((np.trace(delta) - 1.) / 2.)), 20.)
            else:
                np.testing.assert_array_equal(before, after)

        # A manual take has no automatic grasp track, even for a closed pose.
        params["thumb_spread"] = None
        manual = {}
        apply(**params, extra=manual)
        for role, name in mapping.items():
            if "Index" in role:
                np.testing.assert_array_equal(ordinary[old_names[role]], manual[name])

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


class HandleGripTest(unittest.TestCase):
    @staticmethod
    def pose(params, diameter, weights=None):
        extra = {}
        grip = dict(diameter_mm=diameter, weights=np.ones((2, 3)) if weights is None else weights)
        apply(**params, extra=extra, handle_grip=grip)
        return extra

    def test_release_and_regrip_independent_of_captured_curl(self):
        params = sample()
        mapping = params["rig"]["semantic"]["easy_fingers"]
        original = params["hand_angles"].copy()
        free = {}
        apply(**params, extra=free)
        poses = self.pose(params, 32, [[1., 0., 1.], [0., 0., 0.]])
        for role, name in mapping.items():
            if role.startswith("Right"):
                np.testing.assert_array_equal(poses[name], free[name])
            else:
                np.testing.assert_array_equal(poses[name][1], free[name][1])
                np.testing.assert_allclose(poses[name][0], poses[name][2], atol=1e-10)
                self.assertFalse(np.allclose(poses[name][0], free[name][0]))
        np.testing.assert_array_equal(original, params["hand_angles"])

    def test_wrap_and_transition_follow_the_flexion_arc(self):
        params = sample()
        params["hand_angles"][:] = 0.
        params["thumb_spread"][:] = 0.
        mapping = params["rig"]["semantic"]["easy_fingers"]
        for side in ("Left", "Right"):
            bone = mapping[side + "HandMiddle3"]
            bends = []
            for diameter in (12., 32., 70.):
                result = self.pose(params, diameter, [[0., .5, 1.]] * 2)
                for matrices in result.values():
                    np.testing.assert_allclose(np.linalg.det(matrices), 1., atol=1e-8)
                # The last phalanx must curl through the palm side, even
                # if a shorter route to the final angle exists backwards.
                delta = result[bone] @ [0., 1., 0.]
                angle = np.unwrap(np.arctan2(-delta[:, 2], delta[:, 1]))
                self.assertAlmostEqual(angle[1], .5 * angle[2], places=7)
                self.assertGreater(angle[1], 0.)
                bends.append(angle[2])
            self.assertGreater(bends[0], np.pi)
            self.assertGreater(bends[0], bends[1])
            self.assertGreater(bends[1], bends[2])

    def test_link_length_changes_only_downstream_bends(self):
        params = sample()
        mapping = params["rig"]["semantic"]["easy_fingers"]
        before = self.pose(params, 32.)
        for joint in (2, 3):
            name = mapping["LeftHandMiddle" + str(joint)]
            params["rest"][params["indices"][name], 1] += .008
        params["tips"][name][1] += .008
        after = self.pose(params, 32.)
        for role, name in mapping.items():
            if role in ("LeftHandMiddle2", "LeftHandMiddle3"):
                self.assertFalse(np.allclose(before[name], after[name]))
            else:
                np.testing.assert_allclose(before[name], after[name], atol=1e-10)

    def test_rod_frame_tracks_wrist_and_knuckles(self):
        points = np.array([[.03, .09, 0.], [.01, .09, 0.], [-.01, .09, 0.], [-.03, .08, 0.]])
        center, axis = handle_frame(np.zeros(3), points, 1, 32.)
        self.assertAlmostEqual(np.linalg.norm(axis), 1.)
        self.assertGreater(axis[0], .9)
        wide, _ = handle_frame(np.zeros(3), points, 1, 52.)
        np.testing.assert_allclose(wide - center, [0., 0., -.01])
        rotations = np.array([np.eye(3), _roll_matrix(64.)])
        wrists = np.array([[1., 2., 3.], [-2., 3., 1.]])
        moved = points @ rotations.transpose(0, 2, 1) + wrists[:, None]
        centers, axes = handle_frame(wrists, moved, 1, 32.)
        np.testing.assert_allclose(centers, rotations @ center + wrists, atol=1e-12)
        np.testing.assert_allclose(axes, rotations @ axis, atol=1e-12)
        _, bad_axis = handle_frame(np.zeros(3), np.zeros_like(points), 1, 32.)
        self.assertFalse(bad_axis.any())

    def test_stale_or_invalid_track_keeps_free_motion(self):
        params = sample()
        ordinary = {}
        apply(**params, extra=ordinary)
        for diameter, weights in ((0., None), (float("nan"), None), (32., [[1.], [1.]]),
                                  (32., [[0., np.nan, 1.], [0., 0., 0.]])):
            result = self.pose(params, diameter, weights)
            for name in ordinary:
                np.testing.assert_array_equal(result[name], ordinary[name])


class PadFitTest(unittest.TestCase):
    def test_projected_faces_cover_hidden_edge_and_axis_hits(self):
        from mocap.retarget.finger_fit import _triangle_distance
        # All corner distances exceed one, but the first edge passes through
        # the cylinder and the second triangle contains the rod axis.
        xy = np.array([[[.5, -2.], [.5, 2.], [3., 1.]],
                       [[-2., -2.], [2., -2.], [0., 2.]],
                       [[2., -2.], [2., -2.], [2., 2.]]])
        self.assertGreater(np.linalg.norm(xy, axis=2).min(), 1.)
        faces = np.array([[0, 1, 2], [2, 1, 0]])
        dist = _triangle_distance(xy.transpose(0, 2, 1), faces)
        np.testing.assert_allclose(dist, [[.25, .25], [0., 0.], [4., 4.]])

    @staticmethod
    def skinned():
        params = sample()
        mapping = params["rig"]["semantic"]["easy_fingers"]
        params['tips'][mapping["LeftHandThumb3"]] = np.array([.066, .076, -.035])
        points = {name: params["rest"][i] for name, i in params["indices"].items()}
        groups, verts = [], []
        for digit, radius in (("Thumb", .011), ("Index", .012), ("Middle", .010),
                              ("Ring", .010), ("Pinky", .008)):
            bones = [mapping["LeftHand"+digit+str(i)] for i in (1, 2, 3)]
            for k, name in enumerate(bones):
                j = len(groups)
                groups.append(SimpleNamespace(index=j, name=name))
                a = points[name]
                b = points[bones[k+1]] if k < 2 else params["tips"][name]
                frame = _basis(b-a, np.array([1., 0., 0.]))
                for fraction in (0., .5, 1.):
                    weights = [(j, 1.)] if fraction or not k else [(j-1, .45), (j, .55)]
                    for angle in np.linspace(0., 2.*np.pi, 16, endpoint=False):
                        v = a+fraction*(b-a)+frame @ [0., radius*np.cos(angle), radius*np.sin(angle)]
                        verts.append(SimpleNamespace(co=v, index=len(verts), groups=[
                            SimpleNamespace(group=i, weight=w) for i, w in weights]))
        class Faces(list):
            def foreach_get(self, channel, output):
                assert channel == 'vertices'
                output[:] = np.asarray(self).ravel()

        faces = Faces()
        for base in range(0, len(verts), 48):
            for j in range(32):
                u = base+j
                v = u+1 if j % 16 < 15 else u-15
                faces.extend(((u, v, u+16), (v, v+16, u+16)))
        mesh = SimpleNamespace(vertices=verts, loop_triangles=faces, calc_loop_triangles=lambda: None)
        obj = SimpleNamespace(vertex_groups=groups, data=mesh, matrix_world=np.eye(4))
        params['skin_objects'] = [obj]
        w = np.zeros(48)
        w[13:20] = [.03, .3, .7, 1., .7, .3, .03]
        w[31:38] = w[13:20]
        params['data']['world'] = np.repeat(params['data']['world'][1:2], len(w), axis=0)
        params['hand_angles'] = np.repeat(params['hand_angles'][1:2], len(w), axis=0)
        params['thumb_spread'] = np.full((2, len(w)), 40.)
        return params, points, w

    @staticmethod
    def distances(params, points, rotations, diameter):
        obj = params['skin_objects'][0]
        names = [g.name for g in obj.vertex_groups]
        roots = [points[name] for name in names[3::3]]
        c, axis = handle_frame(np.zeros(3), roots, 1, diameter)
        origins, vertices = [], []
        for i, name in enumerate(names):
            if i % 3:
                prev = names[i-1]
                origins.append(origins[-1]+rotations[prev] @ (points[name]-points[prev]))
            else:
                origins.append(points[name])
        for v in obj.data.vertices:
            position = sum(g.weight*(origins[g.group] + rotations[names[g.group]] @
                                     (v.co-points[names[g.group]])) for g in v.groups)
            vertices.append(position)
        xyz = np.asarray(vertices)
        corners = xyz[np.asarray(obj.data.loop_triangles)]
        for part in (xyz, corners.mean(1), (corners[:, 1]+corners[:, 2])*.5):
            gaps = np.linalg.norm(np.cross(part-c, axis), axis=-1)*1000.-diameter*.5
            yield gaps.reshape(5, -1, len(position)).min(1)

    def test_partial_and_full_grips_clear_real_skin_including_thumb(self):
        params, points, weights = self.skinned()
        original = params['hand_angles'].copy()
        free = {}
        apply(**params, extra=free)
        for diameter in (12., 32., 55., 70.):
            with self.subTest(diameter=diameter):
                grip = dict(diameter_mm=diameter, weights=[weights, weights*0.], fps=60.)
                result = {}
                apply(**params, extra=result, handle_grip=grip)
                gap = np.minimum.reduce(list(self.distances(params, points, result, diameter)))
                self.assertGreater(gap[:, weights > 0.].min(), 0.)
                self.assertLess(gap[:, weights == 1.].max(), 3.)
                for role, name in params['rig']['semantic']['easy_fingers'].items():
                    if role.startswith('Right'):
                        np.testing.assert_array_equal(result[name], free[name])
                    else:
                        np.testing.assert_array_equal(result[name][[0, 25, -1]], free[name][[0, 25, -1]])
                        np.testing.assert_allclose(result[name][8:25], result[name][26:43], atol=1e-8)
                        np.testing.assert_allclose(result[name][8:25], result[name][24:7:-1], atol=1e-8)
                    np.testing.assert_allclose(np.linalg.det(result[name]), 1., atol=1e-8)
        np.testing.assert_array_equal(params['hand_angles'], original)

    def test_anticipation_limited_in_time_and_only_for_conflicts(self):
        for fps, frames in ((25., 2), (60., 5)):
            params, _, weights = self.skinned()
            name = params['rig']['semantic']['easy_fingers']['LeftHandIndex3']
            for closed in (True, False):
                if not closed:
                    params['hand_angles'][:] = 0.
                free, held = {}, {}
                apply(**params, extra=free)
                apply(**params, extra=held, handle_grip=dict(
                    diameter_mm=55., weights=[weights, weights*0.], fps=fps))
                delta = np.linalg.norm(held[name]-free[name], axis=(1, 2))
                np.testing.assert_array_equal(delta[:13-frames], 0.)
                if closed:
                    self.assertTrue(np.all(np.diff(delta[12-frames:14]) > 0.))
                else:
                    np.testing.assert_array_equal(delta[:13], 0.)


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
