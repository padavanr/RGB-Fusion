"""Temporal pole references must travel with the rig and keep exact contacts."""
import unittest

import numpy as np

from mocap.retarget import animation_layers as layers, full_body_ik as ik

if __package__:
    from .test_full_body_ik import _rig, _rotation
else:
    from test_full_body_ik import _rig, _rotation


def _chain(bends):
    p = np.tile([[0.,0.,0.], [.5,0.,0.], [1.,0.,0.]], (len(bends),1,1))
    p[:,1,2] = bends
    return p, np.tile(np.eye(3), (len(bends),1,1))


def _take():
    rig = _rig()
    rig['frames'] = 19
    poses = np.tile(np.eye(4), (19,len(rig['names'])+1,1,1))
    roles = rig['roles']
    # Keep both segment lengths constant across one straight-arm sample.
    bend = np.full(19,.065)
    bend[9] = 0.
    x = np.sqrt(.28**2-bend**2)
    poses[:,roles['LeftForeArm'],0,3] = x-.28
    poses[:,roles['LeftForeArm'],2,3] = bend
    poses[:,roles['LeftHand'],0,3] = x+np.sqrt(.26**2-bend**2)-.54
    rig['_contacts'] = dict(bend=ik.prepare_poles(rig, poses, 60.))
    return rig, poses


class SoftIKTests(unittest.TestCase):
    def test_vote_in_rotating_parent_space_survives_scale_and_translation(self):
        x, _ = _chain([.12]*8+[0.]+[.12]*8)
        rotation = np.stack([_rotation(a) for a in np.linspace(-120.,120.,len(x))])
        points = x @ rotation.transpose(0,2,1) + np.arange(len(x))[:,None,None]*.01
        axes = rotation @ np.diag([.01,.02,.03])
        before = points.copy()
        hints = ik.bend_reference(points, axes, 60.)
        np.testing.assert_array_equal(points, before)
        np.testing.assert_allclose(hints, np.tile([0.,0.,1.], (len(points),1)), atol=1.e-10)

    def test_ambiguous_neighbours_and_long_holds_have_no_direction(self):
        for bends in ([.12]*10+[0.]+[-.12]*10, [.12]*4+[0.]*30+[.12]*4):
            x, axes = _chain(bends)
            hints = ik.bend_reference(x, axes, 60.)
            np.testing.assert_array_equal(hints[len(hints)//2], 0.)
        for bends in ([0.]*18, [.12]*18):
            x, axes = _chain(bends)
            self.assertIsNone(ik.bend_reference(x, axes, 30.))

    def test_hold_duration_scales_with_frame_rate(self):
        x, axes = _chain([.12]*12+[0.]*12)
        slow = ik.bend_reference(x, axes, 24.)
        fast = ik.bend_reference(x, axes, 60.)
        np.testing.assert_array_equal(slow[17], 0.)
        np.testing.assert_allclose(fast[17], [0.,0.,1.])

    def test_bend_does_not_cross_a_cut_in_either_direction(self):
        x, axes = _chain([.12]*10+[0.]*4+[-.12]*10)
        x[10:,:,0] += 10.
        x[14:,:,0] += 10.
        for scale in (.01,1.,2.):
            hints = ik.bend_reference(x*scale, axes, 60.)
            np.testing.assert_allclose(hints[9], [0.,0.,1.])
            np.testing.assert_array_equal(hints[10:14], 0.)
            np.testing.assert_allclose(hints[14], [0.,0.,-1.])

    def test_straight_elbow_uses_hint_with_exact_reach_after_fk(self):
        rig, poses = _take()
        self.assertEqual(list(rig['_contacts']['bend']), ['LeftHand'])
        self.assertFalse(ik.prepare_poles(rig, poses[:2], 60.))
        arm, elbow, hand = [rig['roles']['Left'+r] for r in ('Arm','ForeArm','Hand')]
        solved = {}
        for frame in (9,10,8,9):
            turn = _rotation(83.)
            skin = poses[frame].copy()
            skin[:,:3,:] = turn @ skin[:,:3,:]
            before = skin[:-1] @ rig['bind']
            goal = before[hand].copy()
            goal[:3,3] -= .11*turn[:,0]
            target = {'LeftHand': (goal[:3,3], goal[:3,:3], 1.)}
            result = ik.solve(skin, rig, target, frame)
            actual = layers._pose(skin, frame, rig, result)[:-1] @ rig['bind']
            np.testing.assert_allclose(actual[hand], goal, atol=1.e-8)
            for i,j in [(arm,elbow),(elbow,hand)]:
                self.assertAlmostEqual(np.linalg.norm(actual[i,:3,3]-actual[j,:3,3]),
                                       np.linalg.norm(before[i,:3,3]-before[j,:3,3]), places=8)
            local = turn.T @ actual[elbow,:3,3]
            self.assertGreater(local[2], .15)
            if frame in solved:
                np.testing.assert_array_equal(local, solved[frame])
            solved[frame] = local
        self.assertLess(np.linalg.norm(solved[8]-solved[9]), .02)

    def test_detached_or_unedited_goals_leave_existing_pose_unchanged(self):
        rig, poses = _take()
        hand = rig['roles']['LeftHand']
        origin = rig['bind'][hand,:3,3]
        for target in ((origin,None,1.), (origin-[.2,0.,0.],None,0.)):
            self.assertEqual(ik.solve(poses[9], rig, {'LeftHand':target}, 9), {})
        target = {'LeftHand': (origin-[.11,0.,0.],None,.5)}
        fallback = ik.solve(poses[9], rig, target)
        plain = dict(rig, _contacts={})
        for role, q in ik.solve(poses[9], plain, target, 9).items():
            np.testing.assert_array_equal(q, fallback[role])
        result = ik.solve(poses[9], rig, target, 9)
        actual = layers._pose(poses[9],9,rig,result)[hand] @ rig['bind'][hand]
        np.testing.assert_allclose(actual[:3,3], origin-[.055,0.,0.], atol=1.e-8)
