"""Support detection from immutable animation frames, without SciPy or Blender."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from mocap.retarget.foot_lock import build, floor_info, floor_lift
from mocap.retarget.mapping import NAMES


def clip(n):
    roles = {r: i for i, r in enumerate(NAMES)}
    bind = np.tile(np.eye(4), (len(roles), 1, 1))
    bind[:, :3, :3] *= .01
    for side, x in enumerate((-.15, .15)):
        bind[7+side, :3, 3] = [x, .08, 0.]
        bind[10+side, :3, 3] = [x, .03, .14]
    return np.tile(np.eye(4), (n, len(roles)+1, 1, 1)), dict(bind=bind, roles=roles, frames=n)


class FootLockTests(unittest.TestCase):
    def test_floor_lift_respects_air_gap_and_existing_below_floor_pose(self):
        base, anchors = clip(4)
        height = np.array([-.02, 0., .015, .30])
        base[:, [7, 10], 1, 3] = height[:, None]
        base.flags.writeable = False
        info = floor_info(None, base, anchors)
        for i in range(len(base)):
            self.assertEqual(floor_lift(info, 'LeftFoot', i, base[i]), 0.)
            posed = base[i].copy()
            posed[:, 1, 3] += .02
            self.assertEqual(floor_lift(info, 'LeftFoot', i, posed), 0.)
            posed[:, 1, 3] -= .05
            self.assertAlmostEqual(floor_lift(info, 'LeftFoot', i, posed), [.03, .03, .015, 0.][i])
            self.assertAlmostEqual(floor_lift(info, 'RightFoot', i, posed), .03)

    def test_floor_lift_uses_lowest_weighted_vertex_after_fk(self):
        base, anchors = clip(3)
        with TemporaryDirectory() as home:
            path = Path(home)
            vertices = np.array([[-.15, .001, -.035], [-.15, .02, .13], [-.15, .005, .19]])
            skin = np.zeros((3, len(NAMES)))
            skin[:, 7] = [1., .50, .25]
            skin[:, 10] = [0., .50, .75]
            np.savez(path/'mixamo-contact-geometry.npz', foot_v0=vertices, foot_w0=skin, heel0=[0], toe0=[1])
            info = floor_info(path, base, anchors)
        posed = base[1].copy()
        angle = .18
        posed[10, 1, 1:3] = [np.cos(angle), -np.sin(angle)]
        posed[10, 2, 1:3] = [np.sin(angle), np.cos(angle)]
        # The lowest edited point is outside the heel/forefoot registration
        # groups. Apply the actual blend of toe and ankle transformations.
        height = .25*.005 + .75*(.005*np.cos(angle)-.19*np.sin(angle))
        self.assertAlmostEqual(floor_lift(info, 'LeftFoot', 1, posed), -height)
        self.assertEqual(floor_lift(info, 'RightFoot', 1, posed), 0.)

    def test_blank_and_old_take_preserve_both_feet_and_bone_scale(self):
        for n in (1, 2, 60):
            matrices, anchors = clip(n)
            matrices.flags.writeable = False
            result = build(None, matrices, anchors, 60)
            for role in ('LeftFoot', 'RightFoot'):
                positions, basis, weights = result[role]
                bind = anchors['bind'][anchors['roles'][role]]
                np.testing.assert_array_equal(weights, 1.)
                np.testing.assert_allclose(positions, np.tile(bind[:3, 3], (n, 1)))
                np.testing.assert_allclose(basis, np.tile(bind[:3, :3], (n, 1, 1)))

    def test_jump_and_high_hold_are_free_even_with_stale_saved_contacts(self):
        for fps in (24, 30, 60, 120):
            n = fps*2
            matrices, anchors = clip(n)
            t = np.arange(n)/fps
            lift = np.maximum(0., .3*(1.-((t-1.)/.35)**2))
            matrices[:, [7, 8, 10, 11], 1, 3] = lift[:, None]
            matrices[t >= 1.5, 7, 1, 3] = .25
            matrices[t >= 1.5, 10, 1, 3] = .25
            with TemporaryDirectory() as home:
                np.savez(Path(home)/'motion-source-contacts.npz', active=np.ones((n, 4), bool), fps=fps)
                result = build(home, matrices, anchors, fps)
            for role, (positions, axes, weights) in result.items():
                self.assertEqual(weights[0], 1.)
                np.testing.assert_array_equal(weights[lift > .05], 0.)
                original = matrices[:, anchors['roles'][role]] @ anchors['bind'][anchors['roles'][role]]
                np.testing.assert_allclose(positions[weights == 0], original[weights == 0, :3, 3])
                np.testing.assert_allclose(axes[weights == 0], original[weights == 0, :3, :3])
            self.assertEqual(result['LeftFoot'][2][-1], 0.)
            self.assertEqual(result['RightFoot'][2][-1], 1.)

    def test_flat_foot_drift_locks_but_sliding_and_opposite_swing_do_not(self):
        matrices, anchors = clip(90)
        stride = np.r_[np.linspace(0., .01, 30), np.linspace(.02, .32, 30), np.linspace(.33, .34, 30)]
        matrices[:, [7, 10], 0, 3] = stride[:, None]
        matrices[:, [8, 11], 1, 3] = .22
        positions, _, weights = build(None, matrices, anchors, 30)['LeftFoot']
        self.assertEqual(weights[0], 1.)
        self.assertEqual(weights[-1], 1.)
        np.testing.assert_array_equal(weights[38:52], 0.)
        np.testing.assert_allclose(np.ptp(positions[:25], axis=0), 0., atol=1e-8)
        np.testing.assert_allclose(np.ptp(positions[-25:], axis=0), 0., atol=1e-8)
        self.assertGreater(positions[-1, 0]-positions[0, 0], .3)
        np.testing.assert_array_equal(build(None, matrices, anchors, 30)['RightFoot'][2], 0.)

    def test_pivot_on_forefoot_preserves_heel_lift_and_original_rotation(self):
        matrices, anchors = clip(40)
        angle = np.linspace(0., 1., 40)
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.tile(np.eye(3), (40, 1, 1))
        rotation[:, 1, 1] = rotation[:, 2, 2] = c
        rotation[:, 1, 2], rotation[:, 2, 1] = -s, s
        pivot = np.array([-.15, 0., .14])
        for i in [7, 10]:
            matrices[:, i, :3, :3] = rotation
            matrices[:, i, :3, 3] = pivot-rotation@pivot
        pos, axes, w = build(None, matrices, anchors, 30)['LeftFoot']
        np.testing.assert_array_equal(w, 1.)
        np.testing.assert_allclose(axes, rotation*.01, atol=1e-9)
        np.testing.assert_allclose(pos+rotation@[0., -.08, .14], np.tile(pivot, (40, 1)), atol=1e-9)
        self.assertGreater(pos[-1, 1]-pos[0, 1], .05)

    def test_registered_shoe_points_identify_heel_turn_and_avoid_pinning_ankle(self):
        matrices, anchors = clip(45)
        pivot = np.array([-.15, 0., -.07])
        angle = np.linspace(0., np.pi*.7, len(matrices))
        c, s = np.cos(angle), np.sin(angle)
        turn = np.tile(np.eye(3), (len(matrices), 1, 1))
        turn[:, 0, 0] = turn[:, 2, 2] = c
        turn[:, 0, 2], turn[:, 2, 0] = s, -s
        for i in (7, 10):
            matrices[:, i, :3, :3] = turn
            matrices[:, i, :3, 3] = pivot-turn@pivot
        with TemporaryDirectory() as home:
            folder = Path(home)
            archive = {}
            for side in (0, 1):
                points = np.array([pivot, pivot+[0., 0., .24]])+[.3*side, 0., 0.]
                skin = np.zeros((2, len(NAMES)))
                skin[0, 7+side] = skin[1, 10+side] = 1.
                archive.update({'foot_v'+str(side): points, 'foot_w'+str(side): skin,
                                'heel'+str(side): [0], 'toe'+str(side): [1]})
            np.savez(folder/'mixamo-contact-geometry.npz', **archive)
            np.save(folder/'preview-frames.npy', matrices)
            base = np.load(folder/'preview-frames.npy', mmap_mode='r')
            pos, axes, weight = build(folder, base, anchors, 30.)['LeftFoot']
            np.testing.assert_array_equal(base, matrices)
            del base
        np.testing.assert_array_equal(weight, 1.)
        np.testing.assert_allclose(axes, turn*.01, atol=1e-9)
        np.testing.assert_allclose(pos+turn@[0., -.08, -.07], np.tile(pivot, (len(turn), 1)), atol=1e-9)
