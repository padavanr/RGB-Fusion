import unittest

import numpy as np

from mocap.retarget import fusion_clearance as clearance
from mocap.retarget import fusion_arm_pairs as paired
from mocap.retarget.mapping import PARENTS


class TargetClearanceTest(unittest.TestCase):
    def test_dense_palm_contact_still_tests_small_corrections(self):
        contacts = np.zeros((3, 4), dtype=int)
        contacts[1, 2] = 440
        radii = paired._radii(contacts)
        self.assertIn(.006, radii)
        self.assertIn(.010, radii)
        self.assertLessEqual(max(radii), .012)
        contacts[1, 0] = 30
        self.assertEqual(paired._radii(contacts)[0], .015)

    def test_fast_crossings_allow_more_room_only_with_dense_observed_contacts(self):
        contacts = np.zeros((4, 4), dtype=int)
        contacts[0, 2] = 60
        self.assertEqual(paired._spread_limit(.1, contacts, True), .025)
        self.assertLessEqual(max(paired._radii(contacts, True)), .012)
        contacts[0, 2] = 150
        self.assertEqual(paired._spread_limit(.1, contacts, True), .045)
        self.assertEqual(max(paired._radii(contacts, True)), .027)
        self.assertLessEqual(max(paired._radii(contacts, False)), .012)

    def test_crossing_prefers_a_clear_path_with_a_margin(self):
        hits = np.zeros((16, 4), dtype=int)
        hits[:, 2] = 50
        self.assertEqual(paired._proxy_scales(hits, .2), (1.,))
        hits[1, 0] = 20
        self.assertEqual(paired._proxy_scales(hits, .2), (.9, 1.))
        self.assertEqual(paired._proxy_scales(hits, .08), (1.,))
        hits[2, 3] = 10
        self.assertEqual(paired._proxy_scales(hits, .2), (1.,))

    def test_only_a_brief_fast_dense_hand_crossing_gets_a_second_attempt(self):
        counts = np.zeros((5, 4), dtype=int)
        counts[:, 2] = 155
        self.assertEqual(list(paired._spread_passes(.1, counts, True, .05)), [.045, .050])
        self.assertEqual(list(paired._spread_passes(.1, counts, True, .07)), [.045])
        self.assertEqual(list(paired._spread_passes(.1, counts, False, .05)), [.025])
        self.assertEqual(list(paired._spread_passes(.17, counts, True, .05)), [.025])
        counts[0, 3] = 5
        self.assertEqual(list(paired._spread_passes(.1, counts, True, .05)), [.045])
        counts[0, 0] = 45
        self.assertEqual(list(paired._spread_passes(.1, counts, True, .05)), [.045])
        self.assertEqual(list(paired._spread_passes(.04, counts, True, .05)), [.065])

    def test_paired_crossing_profile_handles_subframes_and_tapers(self):
        x = np.arange(-12., 12.25, .25)
        weight = paired._weight(x, -.75, .75, 4.)
        np.testing.assert_array_equal(weight[abs(x) <= .75], 1.)
        np.testing.assert_array_equal(weight[abs(x) >= 4.75], 0.)
        np.testing.assert_allclose(weight, weight[::-1])
        self.assertTrue((np.diff(weight[x >= 0]) <= 0.).all())

    def test_paired_redistribution_is_bounded_and_requires_crossing(self):
        touches = np.zeros((3, 4), dtype=int)
        touches[1, 2] = 40
        self.assertEqual(paired._spread_limit(.035, touches), .025)
        touches[2, 0] = 50
        self.assertEqual(paired._spread_limit(.035, touches), .065)
        self.assertEqual(paired._spread_limit(.1, touches), .045)
        self.assertEqual(paired._spread_limit(.24, touches), .025)

    def test_paired_kinematics_reject_jump_and_large_offset(self):
        change = np.zeros((4, 17, 2, 3))
        change[1, :, 1, 2] = .051
        change[2, 8, 1, 2] = .015
        change[3, :, 1, 2] = .02 * paired._weight(np.arange(17), 7, 9, 6.)
        np.testing.assert_array_equal(paired._within_limits(change, 30), [True, False, False, True])

    def test_missing_armature_is_a_noop(self):
        for profile in ('ue5', 'mixamo', 'custom', None):
            self.assertEqual(clearance.apply(None, {'kind': 'mixamo', 'preset_profile': profile}, 60), {})

    @staticmethod
    def body():
        names = [f'arbitrary_{i}' for i in range(len(PARENTS))]
        parents = {name: (names[parent] if parent >= 0 else None)
                   for name, parent in zip(names, PARENTS)}
        return names, parents

    def test_skin_roles_follow_manual_mapping_and_intermediate_bones(self):
        names, parents = self.body()
        parents['extra_neck'] = names[12]
        parents[names[15]] = 'extra_neck'
        parents['extra_spine'] = names[6]
        parents[names[9]] = 'extra_spine'
        parents['metacarpal'] = names[20]
        parents['index'] = 'metacarpal'
        parents['right_digit'] = names[21]
        parents['twist'] = names[18]
        parents['clothing'] = 'twist'
        parents['control'] = None
        parts = clearance._parts(parents, names)
        self.assertEqual(parts['extra_neck'], 0)
        self.assertEqual(parts['extra_spine'], 1)
        self.assertEqual(parts['index'], 2)
        self.assertEqual(parts['right_digit'], 3)
        self.assertEqual(parts['clothing'], 4)
        self.assertEqual(parts['control'], 4)

    def test_invalid_assignments_skip_the_entire_solve(self):
        names, parents = self.body()
        self.assertIsNone(clearance._parts(parents, names[:-1]))
        self.assertIsNone(clearance._parts(parents, names[:-1] + [names[-2]]))
        self.assertIsNone(clearance._parts(parents, names[:-1] + ['missing']))
        self.assertIsNone(clearance._parts(parents, names[:-2] + names[-2:][::-1]))
        parents.update(a='b', b='a')
        self.assertIsNone(clearance._parts(parents, names))

    def test_forearm_owns_twist_helpers_but_not_digits(self):
        names, parents = self.body()
        parents['left_twist'] = names[18]
        parents['right_cuff'] = names[19]
        parents['left_finger'] = names[20]
        parts = clearance._parts(parents, names, forearms=True)
        self.assertEqual(parts['left_twist'], 0)
        self.assertEqual(parts['right_cuff'], 1)
        self.assertEqual(parts['left_finger'], 2)
        self.assertEqual(parts[names[21]], 3)
        self.assertEqual(parts[names[12]], 4)

    def test_no_swivel_when_the_forearms_clear_the_hands(self):
        angles = np.arange(-42., 42.1, 2.)
        hits = np.full((60, len(angles)), 22)
        hits[:, len(angles)//2] = 0
        out = clearance._trajectory(hits, angles, 30)
        np.testing.assert_array_equal(out, np.zeros(60))

    def test_swivel_preserves_hand_position_and_bends_continuously(self):
        fps = 30
        points = np.tile([[0., 0., 0.], [.3, 0., 0.], [.3, .25, 0.]], (60, 1, 1))
        angles = np.arange(-42., 42.1, 2.)
        hits = np.zeros((60, len(angles)), dtype=int)
        hits[24:36, angles < 10.] = 100
        path = clearance._trajectory(hits, angles, fps)
        theta, rot = clearance._limited_swivel(points, path, fps)
        self.assertGreater(theta[30], 9.)
        self.assertAlmostEqual(theta[0], 0.)
        self.assertAlmostEqual(theta[-1], 0.)
        moved = (rot[:, None] @ np.diff(points, axis=1)[..., None])[..., 0]
        np.testing.assert_allclose(moved.sum(1), points[:, 2], atol=1e-8)
        np.testing.assert_allclose(clearance._norm(moved), clearance._norm(np.diff(points, axis=1)), atol=1e-8)
        self.assertLessEqual(clearance._norm(np.diff(moved[:, 0], axis=0)).max() * fps, .6)

    def test_swivel_is_suppressed_on_straight_arm(self):
        points = np.tile([[0., 0., 0.], [.3, 0., 0.], [.55, 0., 0.]], (24, 1, 1))
        theta, rot = clearance._limited_swivel(points, np.full(24, 20.), 24)
        np.testing.assert_array_equal(theta, np.zeros(24))
        np.testing.assert_array_equal(rot, np.tile(np.eye(3), (24, 1, 1)))

    def test_simultaneous_neck_and_chest_use_minimum_joint_offset(self):
        depth, normal = clearance._combine([.012, .016], np.eye(3)[:2])
        self.assertAlmostEqual(depth, .020)
        np.testing.assert_allclose(depth * normal, [.012, .016, 0.])
        axis = np.array([0., 1., 0.])
        depth, normal = clearance._combine([.02, .014], [axis, axis])
        np.testing.assert_allclose(depth * normal, .02 * axis)
        depth, normal = clearance._combine([.02, .014], [axis, -axis])
        self.assertEqual(depth, 0.)

    def test_no_contact_does_not_move_the_arm(self):
        normal = np.zeros((60, 3))
        normal[:, 0] = 1
        out = clearance._smooth(np.full(60, -.01), normal, 60)
        np.testing.assert_array_equal(out, np.zeros_like(out))

    def test_smooth_contact_is_local_and_bounded(self):
        for fps in (24, 30, 60):
            depth = np.zeros(2 * fps)
            depth[fps] = .12
            normal = np.zeros((len(depth), 3))
            normal[fps, 0] = 1
            out = clearance._smooth(depth, normal, fps)
            self.assertAlmostEqual(out[fps, 0], .05)
            self.assertLessEqual(clearance._norm(out).max(), .0500001)
            self.assertLessEqual(clearance._norm(np.diff(out, axis=0)).max() * fps, .5)
            self.assertGreater(out[fps - 1, 0], .03)
            np.testing.assert_array_equal(out[[0, -1]], np.zeros((2, 3)))

    def test_reversed_observations_do_not_snap(self):
        depth = np.zeros(60)
        normal = np.zeros((60, 3))
        depth[29:31] = .05
        normal[29:31, 0] = (1, -1)
        out = clearance._smooth(depth, normal, 60)
        np.testing.assert_array_equal(out, np.zeros_like(out))

    def test_sustained_deep_contact_can_use_bent_arm_clearance(self):
        for fps in (24, 30, 60):
            points = np.tile([[0., 0., 0.], [.3, 0., 0.], [.3, .25, 0.]], (4 * fps, 1, 1))
            depth = np.zeros(len(points))
            depth[fps:fps + 4] = .061
            depth[3*fps] = .012
            normal = np.zeros((len(depth), 3))
            normal[:, 2] = 1.
            base = clearance._smooth(depth, normal, fps)
            out = clearance._moves(points, depth, normal, fps)
            self.assertGreater(float(out[fps:fps+4, 2].min()), .061)
            self.assertLessEqual(clearance._norm(out).max(), .13 * .55)
            self.assertLessEqual(clearance._norm(np.diff(out, axis=0)).max() * fps, .5)
            np.testing.assert_array_equal(out[2*fps:], base[2*fps:])

    def test_isolated_or_unreachable_contact_keeps_the_standard_cap(self):
        points = np.tile([[0., 0., 0.], [.3, 0., 0.], [.3, .25, 0.]], (60, 1, 1))
        normal = np.zeros((60, 3))
        normal[:, 0] = 1.
        depth = np.zeros(60)
        depth[30] = .07
        out = clearance._moves(points, depth, normal, 30)
        self.assertLessEqual(clearance._norm(out).max(), .05 + 1e-10)
        points[:, 2] = [.54, .02, 0.]
        depth[29:33] = .07
        out = clearance._moves(points, depth, normal, 30)
        self.assertLessEqual(clearance._norm(out).max(), .05 + 1e-10)

    def test_two_bone_solution_preserves_lengths_and_reaches_target(self):
        points = np.array([[[0., 0., 0.], [.3, 0., 0.], [.3, .25, 0.]]])
        move = np.array([[.02, -.01, .03]])
        delta, active = clearance._solve(points, move)
        self.assertTrue(active[0])
        initial = np.diff(points, axis=1)
        segments = (delta @ initial[..., None])[..., 0]
        np.testing.assert_allclose(clearance._norm(segments), clearance._norm(initial), atol=1e-8)
        np.testing.assert_allclose(segments.sum(1), points[:, 2] + move, atol=1e-8)
        np.testing.assert_allclose(np.linalg.det(delta), 1., atol=1e-8)

    def test_straight_or_folded_arm_does_not_flip(self):
        points = np.array([[[0., 0., 0.], [.3, 0., 0.], [x, 0., 0.]] for x in (0., .6)])
        delta, active = clearance._solve(points, np.full((2, 3), .02))
        self.assertFalse(active.any())
        np.testing.assert_array_equal(delta, np.tile(np.eye(3), (2, 2, 1, 1)))

    def test_minor_triangle_noise_does_not_force_a_longer_wrist_detour(self):
        def score(hits, shift):
            counts = np.zeros((2, 12), dtype=int)
            counts[:, 1] = hits
            return clearance._contact_score(0, counts, np.array([shift, 0., 0.]))

        shorter = score([40, 60], .02)
        self.assertLess(shorter, score([38, 59], .03))
        self.assertGreater(shorter, score([30, 40], .03))
        self.assertGreater(shorter, score([0, 100], .04))
        self.assertGreater(shorter, score([0, 0], .05))

    def test_wrist_clearance_avoids_new_contacts_and_preserves_palms(self):
        before = np.zeros((5, 12), dtype=int)
        before[2, 1] = 60
        before[1, -1] = 32
        after = before.copy()
        after[2, 1] = 0
        self.assertTrue(clearance._better_contact(before, after, 2, 1))
        for column in range(12):
            new = after.copy()
            new[3, column] = 1
            self.assertFalse(clearance._better_contact(before, new, 2, 1))
        after[1, -1] += 1
        self.assertFalse(clearance._better_contact(before, after, 2, 1))

    def test_cuffs_need_close_crossings_to_relax_separation(self):
        gap = np.full(31, .12)
        contacts = np.zeros(31, dtype=bool)
        gap[15] = .05
        np.testing.assert_array_equal(clearance._separation_limit(gap, contacts, .09, 50), .025)
        contacts[15] = True
        np.testing.assert_array_equal(clearance._separation_limit(gap, contacts, .04, 50), .025)
        limit = clearance._separation_limit(gap, contacts, .09, 50)
        self.assertAlmostEqual(limit.max(), .045)
        self.assertGreater(limit[20], .025)
        self.assertEqual(limit[23], .025)
        np.testing.assert_allclose(limit, limit[::-1])
        self.assertAlmostEqual(clearance._separation_limit(gap, contacts, .055, 50).max(), .030)

    def test_span_uses_the_cuff_not_the_fingertips(self):
        joints = np.tile([[0., 0., 0.], [0., .3, 0.], [0., .55, 0.]], (2,1,1))
        band = np.tile([.032, .55, 0.], (24,1))
        tips = np.tile([.08, .68, 0.], (120,1))
        xyz = np.vstack([band, tips])
        regions = [(np.arange(24), None)]*2 + [(np.arange(24,len(xyz)), None)]*2
        self.assertAlmostEqual(clearance._wrist_span(xyz, regions, joints), .064)
        regions[0] = (np.arange(4), None)
        self.assertEqual(clearance._wrist_span(xyz, regions, joints), 0.)

    def test_accumulated_shifts_and_rapid_changes_are_rejected(self):
        points = np.tile([[0., 0., 0.], [.3, 0., 0.], [.3, .25, 0.]], (41,1,1))
        fixed = points[:,2] + [0., .12, 0.]
        gap = np.full(41, .12)
        shift = clearance._pulse(41, 20, np.array([0., 0., .02]), 30)
        result = clearance._feasible(points, shift, 20, points, fixed, gap, points, 30)
        self.assertIsNotNone(result)
        start = points.copy()
        start[:,2,2] -= .04
        self.assertIsNone(clearance._feasible(points, shift, 20, start, fixed, gap, points, 30))
        spike = np.zeros_like(shift)
        spike[20] = shift[20]
        self.assertIsNone(clearance._feasible(points, spike, 20, points, fixed, gap, points, 30))

    def test_offset_eases_away_from_existing_palm_contacts(self):
        for fps in (24, 25, 30, 60, 120):
            offset = np.array([0., 0., .044])
            later = clearance._pulse(2*fps+1, fps, offset, fps, 1)
            earlier = clearance._pulse(2*fps+1, fps, offset, fps, -1)
            np.testing.assert_allclose(later, earlier[::-1], atol=1e-10)
            self.assertGreater(later[fps+1,2], later[fps-1,2])
            self.assertLessEqual(clearance._norm(np.diff(later,axis=0)).max()*fps, .5)
            np.testing.assert_array_equal(later[[0,-1]], 0.)
