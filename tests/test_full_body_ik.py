"""Verify IK by applying the returned local deltas through the real layer FK."""
import unittest

import numpy as np

from mocap.retarget import animation_layers as layers
from mocap.retarget.full_body_ik import solve
from mocap.retarget.mapping import NAMES, PARENTS


def _rotation(angle):
    a = np.radians(angle)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def _rig():
    # A straight T-pose, centimetre scale, different bone rolls. Root and
    # Hips share one palette entry (common in rigs without a trajectory bone).
    points = dict(Hips=[0, 1, 0], Spine=[0, 1.1, 0], Spine1=[0, 1.28, 0],
                  Spine2=[0, 1.4, 0], Neck=[0, 1.58, 0], Head=[0, 1.65, 0])
    for side, sign in [('Left', 1.), ('Right', -1.)]:
        for name, x, y, z in [('UpLeg', .1, 1., 0), ('Leg', .1, .53, 0), ('Foot', .1, .08, 0),
                              ('ToeBase', .1, .02, .13), ('Shoulder', .04, 1.5, 0),
                              ('Arm', .19, 1.5, 0), ('ForeArm', .47, 1.5, 0), ('Hand', .73, 1.5, 0)]:
            points[side+name] = [sign*x, y, z]
    names = sorted(NAMES)
    roles = {r: names.index(r) for r in names}
    roles['Root'] = roles['Hips']
    parents = [-1]*len(names)
    bind = np.tile(np.eye(4), (len(names), 1, 1))
    for j, r in enumerate(NAMES):
        i = roles[r]
        if j:
            parents[i] = roles[NAMES[PARENTS[j]]]
        bind[i, :3, 3] = points[r]
        bind[i, :3, :3] = .01*_rotation(i*31.)
    return dict(names=names, roles=roles, bind=bind, parents=parents, order=layers._order(parents), frames=1)


class FullBodyIKTests(unittest.TestCase):
    def setUp(self):
        self.rig = _rig()
        self.m = np.tile(np.eye(4), (len(NAMES)+1, 1, 1))

    def pose(self, m):
        return {r: m[i] @ self.rig['bind'][i] for r, i in self.rig['roles'].items()}

    def run_ik(self, targets):
        before = self.m.copy()
        deltas = solve(self.m, self.rig, targets)
        np.testing.assert_array_equal(before, self.m)
        for r, q in deltas.items():
            if r != 'Root':
                self.assertAlmostEqual(np.linalg.norm(q), 1.)
        after = self.pose(layers._pose(self.m, 0, self.rig, deltas))
        prior = self.pose(self.m)
        for i, r in enumerate(NAMES[1:], 1):
            parent = NAMES[PARENTS[i]]
            def length(p):
                return np.linalg.norm(p[r][:3, 3]-p[parent][:3, 3])
            self.assertAlmostEqual(length(prior), length(after), places=8)
        return after, deltas

    def test_inactive_and_identical_targets_are_noops(self):
        p = self.pose(self.m)['LeftFoot']
        for t in [{}, {'LeftHand': ([10., 8., 15.], None, 0.)},
                  {'LeftFoot': (p[:3, 3], p[:3, :3], 1.)}]:
            self.assertEqual(solve(self.m, self.rig, t), {})

    def test_weighted_contact_after_fk_including_scaled_world_orientation(self):
        self.m = layers._pose(self.m, 0, self.rig, {
            'Hips': layers._rotation(np.array([1., 73., -4.])),
            'Root': np.array([3., 1., -2.]),
            'LeftArm': layers._rotation(np.array([20., 15., -7.]))})
        p = self.pose(self.m)
        hand, base = p['LeftHand'], p['LeftArm']
        target = .6*hand[:3, 3]+.4*base[:3, 3]
        rotation = _rotation(120.) @ hand[:3, :3] @ np.diag([2., .8, 3.])
        after, deltas = self.run_ik({'LeftHand': (target, rotation, .5)})
        np.testing.assert_allclose(after['LeftHand'][:3, 3], (hand[:3, 3]+target)/2, atol=1e-8)
        np.testing.assert_allclose(after['LeftHand'][:3, :3], _rotation(60.) @ hand[:3, :3], atol=1e-8)
        np.testing.assert_array_equal(after['RightHand'], p['RightHand'])
        self.assertEqual(set(deltas), {'LeftArm', 'LeftForeArm', 'LeftHand'})

    def test_straight_limbs_have_repeatable_anatomical_bend(self):
        for z in [-1e-6, 0., 1e-6]:
            targets = {}
            for side, x in [('Left', 1.), ('Right', -1.)]:
                targets[side+'Foot'] = ([.1*x, .23, z], None, 1.)
                targets[side+'Hand'] = ([.61*x, 1.5, z], None, 1.)
            after, deltas = self.run_ik(targets)
            self.assertNotIn('Root', deltas)
            for r, (goal, _, _) in targets.items():
                np.testing.assert_allclose(after[r][:3, 3], goal, atol=1e-8)
                self.assertNotIn(r, deltas)
            for side in ('Left', 'Right'):
                self.assertGreater(after[side+'Leg'][2, 3], .1)
                self.assertLess(after[side+'ForeArm'][1, 3], 1.4)
                self.assertLess(after[side+'ForeArm'][2, 3], -.05)

    def test_both_feet_planted_during_two_hand_reach(self):
        p = self.pose(self.m)
        offset = {'LeftHand': [-.01, 0., .2], 'RightHand': [.01, 0., .2]}
        targets = {r: (p[r][:3, 3]+offset.get(r, 0.),
                       _rotation(180.) @ p[r][:3, :3], 1.)
                   for r in ('LeftHand', 'RightHand', 'LeftFoot', 'RightFoot')}
        after, deltas = self.run_ik(targets)
        for required in ('Root', 'Spine', 'Spine1', 'LeftShoulder', 'RightShoulder'):
            self.assertIn(required, deltas)
        for r, (goal, rotation, _) in targets.items():
            np.testing.assert_allclose(after[r][:3, 3], goal, atol=2e-5)
            np.testing.assert_allclose(after[r][:3, :3], rotation, atol=1e-8)

    def test_stance_change_needs_pelvis_translation(self):
        targets = {'LeftFoot': ([.22, .08, .3], None, 1.),
                   'RightFoot': ([-.18, .08, -.2], None, 1.)}
        after, deltas = self.run_ik(targets)
        self.assertLess(deltas['Root'][1], -.01)
        self.assertNotIn('Spine', deltas)
        for r, (goal, _, _) in targets.items():
            np.testing.assert_allclose(after[r][:3, 3], goal, atol=1e-7)

    def test_nearly_parallel_legs_can_bend_without_sideways_root_jump(self):
        targets = {'LeftFoot': ([.12, .05, 0.], None, 1.),
                   'RightFoot': ([-.12, .065, 0.], None, 1.)}
        after, deltas = self.run_ik(targets)
        self.assertLess(abs(deltas['Root'][0]), .002)
        self.assertGreater(after['RightLeg'][2, 3], .05)
        for r, (goal, _, _) in targets.items():
            np.testing.assert_allclose(after[r][:3, 3], goal, atol=1e-7)

    def test_impossible_hand_target_cannot_stretch_bones_or_drag_feet(self):
        p = self.pose(self.m)
        targets = {r: (p[r][:3, 3], p[r][:3, :3], 1.) for r in ('LeftFoot', 'RightFoot')}
        targets['LeftHand'] = ([9., 7., 8.], np.eye(3), 1.)
        after, deltas = self.run_ik(targets)
        self.assertLess(np.linalg.norm(deltas['Root']), .4)
        self.assertGreater(after['LeftHand'][0, 3], p['LeftHand'][0, 3])
        for r in ('LeftFoot', 'RightFoot'):
            np.testing.assert_allclose(after[r], p[r], atol=1e-7)

    def test_folded_chain_and_reversed_arm_are_finite(self):
        after, _ = self.run_ik({'LeftHand': ([.19, 1.5, 0.], None, 1.),
                                'RightHand': ([.35, 1.5, 0.], None, 1.)})
        self.assertTrue(np.isfinite(list(after.values())).all())


if __name__ == '__main__':
    unittest.main()
