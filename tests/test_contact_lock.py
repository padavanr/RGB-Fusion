"""Layer FK, contact overrides, IK and batch export must compose in this order."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from mocap.retarget import animation_layers as layers, contact_lock as lock
from mocap.retarget.mapping import NAMES, PARENTS


class ContactLayerTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        roles = {r: j for j, r in enumerate(NAMES)}
        roles['Root'] = roles['Hips']
        bind = np.tile(np.eye(4), (len(NAMES), 1, 1))
        torso = ('Hips', 'Spine', 'Spine1', 'Spine2', 'Neck', 'Head')
        for r, h in zip(torso, (1., 1.1, 1.3, 1.4, 1.57, 1.7)):
            bind[roles[r], 1, 3] = h
        for side, sign in [('Left', 1.), ('Right', -1.)]:
            for joint, x, y, z in [('UpLeg', .1, 1., 0.), ('Leg', .1, .54, .12),
                                   ('Foot', .1, .08, 0.), ('ToeBase', .1, .025, .14),
                                   ('Shoulder', .07, 1.46, 0.), ('Arm', .2, 1.45, 0.),
                                   ('ForeArm', .38, 1.25, .02), ('Hand', .37, 1.28, .27)]:
                bind[roles[side+joint], :3, 3] = [sign*x, y, z]
        self.a = dict(names=NAMES, roles=roles, bind=bind, parents=PARENTS, frames=30,
                      order=layers._order(PARENTS), folder=folder)
        self.m = np.tile(np.eye(4), (30, len(NAMES)+1, 1, 1))
        np.save(folder/'preview-frames.npy', self.m)
        self.keys = dict(Root=[[0, 0, 0, 0], [20, 2, -6, 3]], Spine1=[[0, 0, 8, 2]])
        self.cfg = lock.settings(30, grip=False)
        self.p = dict(version=1, contacts=self.cfg,
                      layers=[dict(name='Keys', keys=self.keys, mute=False, weight=1.)])

    def pose(self, frame, role):
        i = self.a['roles'][role]
        return layers.preview_frame(self.m[frame], frame, self.a, self.p)[i] @ self.a['bind'][i]

    def test_pin_free_restore_and_cache_invalidation(self):
        role = 'RightHand'
        self.keys['RightHandIK'] = [[0, 0, -3, 1]]
        free = self.pose(12, role)
        pose = self.a['bind'][self.a['roles'][role]]
        lock.override(self.cfg, role, 5, 29, 'pin', pose)
        np.testing.assert_allclose(self.pose(12, role), pose, atol=1e-8)
        lock.override(self.cfg, role, 10, 15, 'free')
        np.testing.assert_allclose(self.pose(12, role), free, atol=1e-8)
        np.testing.assert_allclose(self.pose(15, role), pose, atol=1e-8)
        lock.override(self.cfg, role, 13, 30, 'auto')
        self.assertEqual([x[:2] for x in self.cfg['edits'][role]], [[5,10], [10,13]])
        self.assertNotIn(role, lock.targets(15, self.a, dict(self.p, layers=[]), self.m[15]))
        lock.override(self.cfg, role, 0, 30, 'auto')
        self.assertEqual(self.cfg['edits'], {})

    def test_horizontal_ik_preserves_foot_fade_and_floor(self):
        role = 'LeftFoot'
        self.keys['LeftFoot'] = [[0, 0, 30, 0]]
        self.keys['Root'] = [[0, 0, -6, 0]]
        # A fade followed by a low swing after a user lowered the pelvis.
        plan = lock.plan(self.a, self.cfg)
        plan[role][2][19:23] = [1., .66, .22, 0.]
        before = np.stack([self.pose(f, role) for f in range(19,23)])
        self.keys['LeftFootIK'] = [[0, 1.5, 0, -.5]]
        after = np.stack([self.pose(f, role) for f in range(19,23)])
        np.testing.assert_allclose(after[:, :3, :3], before[:, :3, :3], atol=1e-8)
        np.testing.assert_allclose(after[:, 1, 3], .08, atol=1e-8)
        np.testing.assert_allclose(after[:, 0, 3], before[:, 0, 3]+.015, atol=1e-8)
        for offset in (-.001, .001, 0.):
            self.keys['LeftFootIK'][0][2] = offset
            self.assertAlmostEqual(self.pose(22, role)[1, 3], .08+offset*.01, places=7)
        lock.override(self.cfg, role, 19, 23, 'free')
        self.assertAlmostEqual(self.pose(20, role)[1, 3], .02, places=7)

    def test_batch_and_scalar_match_out_of_order_with_duplicates(self):
        role = 'LeftHand'
        self.keys['LeftArm'] = [[0, 10, -5, 9]]
        self.keys['LeftFootIK'] = [[2, 0, 0, 0], [21, 2, .5, 1]]
        lock.override(self.cfg, role, 8, 24, 'pin', self.pose(10, role))
        frames = np.array([14, 1, 9, 21, 9, 28])
        layers.validate(self.p, 30, self.a['roles'])
        curves = layers._resolved(self.m, frames, self.a, self.p)
        for j, f in enumerate(frames):
            batch = layers._pose(self.m[f], f, self.a, {r: v[j] for r,v in curves.items()})
            single = layers.preview_frame(self.m[f], f, self.a, self.p)
            np.testing.assert_allclose(batch, single, atol=1e-8)

    def test_partial_contact_diagnostic_uses_effective_position(self):
        i = self.a['roles']['LeftFoot']
        track = lock.plan(self.a, self.cfg)['LeftFoot']
        track[2][20] = .25
        self.keys['Root'] = [[0, 20, 0, 0]]
        self.keys['LeftFootIK'] = [[0, 2, 0, 0]]
        points = {}
        layers.preview_frame(self.m[20], 20, self.a, self.p, points)
        self.assertAlmostEqual(points['LeftFoot'][0], self.a['bind'][i,0,3]+.15+.02)

    def test_lowering_hand_cannot_drive_unplanted_foot_through_floor(self):
        i = self.a['roles']['LeftFoot']
        self.keys.clear()
        self.keys['RightHandIK'] = [[0, 0, -60, 0]]
        lock.plan(self.a, self.cfg)['LeftFoot'][2][15] = 0.
        self.m[15, [i,self.a['roles']['LeftToeBase']], 1,3] = .005
        protected = self.pose(15, 'LeftFoot')
        self.assertAlmostEqual(protected[1,3], .08, places=7)
        lock.override(self.cfg, 'LeftFoot', 15, 16, 'free')
        self.assertLess(self.pose(15, 'LeftFoot')[1,3], .06)

    def test_invalid_ranges_and_pin_matrices(self):
        for bad in ([[3,5,None], [4,7,None]], [[1,31,None]], [[0,3,[0.]*12]],
                    [[0,3,[float('nan')]*12]], [[0,3,[1.]*11]], [[0,False,None]]):
            self.cfg['edits']['LeftFoot'] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                layers.validate(self.p, 30)

    def test_legacy_and_disabled_do_not_require_preview_cache(self):
        self.cfg['feet'] = False
        del self.a['folder']
        old = dict(self.p)
        del old['contacts']
        np.testing.assert_array_equal(layers.preview_frame(self.m[15], 15, self.a, self.p),
                                      layers.preview_frame(self.m[15], 15, self.a, old))
        self.assertNotIn('_contacts', self.a)
