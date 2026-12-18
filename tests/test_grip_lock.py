"""Editable wrist holds use the unedited, moving hand frame in preview metres."""
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from mocap.retarget import grip_lock, rod_bake


class GripLockTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.n = n = 60
        self.roles = dict(Root=0, Hips=1, LeftHand=2, RightHand=3, LeftFoot=4, RightFoot=5)
        bind = np.tile(np.eye(4), (6, 1, 1))
        bind[:, :3, :3] *= .01
        bind[:, :3, 3] = [[0, 0, 0], [0, .9, 0], [-.21, 1.15, 0], [.21, 1.15, 0],
                          [-.12, .06, 0], [.12, .06, 0]]
        self.anchors = dict(roles=self.roles, bind=bind, frames=n, parents=[-1, 0, 1, 1, 1, 1])
        self.frames = frames = np.tile(np.eye(4, dtype=np.float32), (n, 7, 1, 1))
        # A translating and rotating two-handed grasp. Its wrist offset
        # matters, especially on FBX characters with centimetre bind scale.
        t = np.linspace(0., 1., n)
        c, s = np.cos(t), np.sin(t)
        frames[:, 2:4, 0, 0] = frames[:, 2:4, 2, 2] = c[:, None]
        frames[:, 2:4, 0, 2] = s[:, None]
        frames[:, 2:4, 2, 0] = -s[:, None]
        frames[:, 2:4, :3, 3] = np.column_stack((.08*t, .03*s, -.04*t))[:, None, :]
        self.samples = samples = np.zeros((n, 2, 7), np.float32)
        for j in (0, 1):
            centres = bind[2+j, :3, 3] + [0., .04, .08]
            samples[:, j, :3] = frames[:, 2+j, :3, :3] @ centres + frames[:, 2+j, :3, 3]
            samples[:, j, 3:6] = (1-2*j)*frames[:, 2+j, :3, 0]
        control = dict(start=0., frames=n, fps=60., ranges=[[[0, 32], [40, n]], [[12, 45]]])
        samples[..., 6] = rod_bake.weights(control, 0., 60., n).T
        self.save()

    def save(self, diameter=32.):
        np.save(self.folder/rod_bake.FILE, self.samples)
        grip = dict(diameter_mm=diameter, weights=self.samples[..., 6].T.tolist())
        (self.folder/'fusion-grasp.json').write_text(json.dumps(dict(handle_grip=grip)), encoding='utf8')

    def targets(self):
        return grip_lock.build(self.folder, self.frames, self.anchors, 60.)

    def test_world_targets_match_each_wrist_on_every_frame(self):
        original = self.frames.copy()
        targets = self.targets()
        self.assertEqual(set(targets), {'LeftHand', 'RightHand'})
        for j, role in enumerate(('LeftHand', 'RightHand')):
            pos, rot, w = targets[role]
            base = self.frames[:, 2+j] @ self.anchors['bind'][2+j]
            np.testing.assert_array_equal(pos, base[:, :3, 3])
            np.testing.assert_allclose(rot, base[:, :3, :3]*100., atol=1e-6)
            np.testing.assert_allclose(np.linalg.det(rot), 1., atol=1e-12)
            np.testing.assert_array_equal(w, self.samples[:, j, 6])
            self.assertGreater(np.ptp(pos[:, 2]), .08)
        self.assertTrue(np.all(targets['LeftHand'][2][32:40] == 0))
        self.assertTrue(np.all(targets['RightHand'][2][32:40] == 1))
        np.testing.assert_array_equal(self.frames, original)

    def test_second_grasp_and_free_flight(self):
        self.samples[:, 1, 6] = 0.
        self.samples[:, 0, 6] = self.samples[:, 0, 6] > 0.
        self.save()
        targets = self.targets()
        self.assertNotIn('RightHand', targets)
        w = targets['LeftHand'][2]
        self.assertEqual(w[0], 1.)
        self.assertEqual(w[-1], 1.)
        self.assertTrue(np.all(np.diff(w[27:33]) < 0))
        self.assertTrue(np.all(np.diff(w[39:45]) > 0))
        grip = grip_lock.preview(self.folder, self.frames, self.anchors)
        self.assertIsNone(grip_lock.segment(grip, self.frames[35], 35))
        p, axis, diameter, _ = grip_lock.segment(grip, self.frames[45], 45)
        np.testing.assert_allclose(p, self.samples[45, 0, :3], atol=2e-7)
        np.testing.assert_allclose(axis, self.samples[45, 0, 3:6], atol=2e-7)
        self.assertAlmostEqual(diameter, .032)

    def test_display_reacts_to_current_palettes_and_keeps_original_lock_targets(self):
        self.save(55.)
        grip = grip_lock.preview(self.folder, self.frames, self.anchors)
        targets = self.targets()
        for t in (18, 19, 20, 42):
            pose = self.frames[t].copy()
            delta = np.array([-.12, .28, .02])
            pose[2:4, :3, 3] += delta
            centre, axis, d, length = grip_lock.segment(grip, pose, t)
            self.assertAlmostEqual(d, .055)
            np.testing.assert_allclose(np.linalg.norm(axis), 1.)
            locked = grip_lock.segment(grip, pose, t, locked=True)
            np.testing.assert_allclose(locked[0], centre-delta, atol=2e-7)
            np.testing.assert_allclose(locked[1], axis, atol=2e-7)
            for j in np.flatnonzero(self.samples[t, :, 6] == 1.):
                offset = self.samples[t, j, :3]+delta-centre
                self.assertLess(np.linalg.norm(np.cross(axis, offset)), 2e-7)
                self.assertLess(abs(offset @ axis), length*.5)
        np.testing.assert_array_equal(targets['LeftHand'][0], self.targets()['LeftHand'][0])

    def test_missing_and_stale_handle_files(self):
        meta = self.folder/'fusion-grasp.json'
        meta.unlink()
        self.assertEqual(self.targets(), {})
        self.assertIsNone(grip_lock.preview(self.folder, self.frames, self.anchors))
        self.save(99.)
        with self.assertRaises(ValueError):
            self.targets()
        self.save()
        self.samples[17, 0, 6] = 0.
        np.save(self.folder/rod_bake.FILE, self.samples)
        with self.assertRaises(ValueError):
            self.targets()
        self.samples[17, 0, 6] = np.nan
        np.save(self.folder/rod_bake.FILE, self.samples)
        with self.assertRaises(ValueError):
            self.targets()
        np.save(self.folder/rod_bake.FILE, self.samples[:-1])
        with self.assertRaises(ValueError):
            self.targets()

    def test_partial_rigs_manual_grasp_and_invalid_basis(self):
        desc = self.folder/'fusion-grasp.json'
        original = json.loads(desc.read_text(encoding='utf8'))
        desc.write_text(json.dumps(dict(original, manual=True)), encoding='utf8')
        self.assertEqual(self.targets(), {})
        desc.write_text(json.dumps(original), encoding='utf8')
        # A tracked right-hand interval can exist without mapped fingers.
        self.samples[:, 1] = 0.
        np.save(self.folder/rod_bake.FILE, self.samples)
        self.assertEqual(set(self.targets()), {'LeftHand'})
        self.anchors['bind'][2, 0, 0] *= -1.
        self.assertIsNone(self.targets()['LeftHand'][1])
        self.frames[25, 2, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.targets()
        self.samples[:, 0] = 0.
        np.save(self.folder/rod_bake.FILE, self.samples)
        self.assertEqual(self.targets(), {})

    def test_coincident_grips_and_degenerate_axes(self):
        self.samples[:, 1, :3] = self.samples[:, 0, :3]
        self.save()
        grip = grip_lock.preview(self.folder, self.frames, self.anchors)
        centre, axis, _, length = grip_lock.segment(grip, self.frames[22], 22, locked=True)
        np.testing.assert_array_equal(centre, self.samples[22, 0, :3])
        self.assertAlmostEqual(np.linalg.norm(axis), 1.)
        self.assertGreater(length, 0.)
        self.samples[22, 0, 3:6] = 0.
        self.save()
        with self.assertRaises(ValueError):
            self.targets()

    def test_hand_and_foot_ik_drags_are_in_world_centimetres(self):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QApplication
        from mocap.keyframe_view import KeyframeView
        app = QApplication.instance() or QApplication([])
        np.save(self.folder/'preview-frames.npy', self.frames)
        np.savez(self.folder/'preview.npz',
                 vertices=np.array([[0,.5,0],[.4,.5,0],[0,1.4,0]], np.float32),
                 colors=np.ones((3,3), np.float32), faces=np.array([[0,1,2]], np.uint32),
                 rows=np.array([[0,1],[1,1],[2,1]], np.uint32),
                 weights=np.array([[1.,1.],[1.,1.],[1.,1.]], np.float32))
        w = KeyframeView()
        try:
            w.resize(820, 680)
            w.load(self.folder, self.folder, self.anchors)
            w.show()
            app.processEvents()
            w.set_ik(True)
            w.set_locked({'LeftHand', 'RightFoot'})
            signals = []
            w.dragged.connect(lambda axis, delta: signals.append((axis, delta)))
            for role in ('LeftHand', 'RightHand', 'LeftFoot', 'RightFoot'):
                w.set_pose(self.frames[18], 18, role)
                for axis, (line, _, scale) in enumerate(w._handles()):
                    self.assertEqual(len(line), 2)
                    idx, motion = w._hit(line.mean(0))
                    self.assertEqual(idx, axis)
                    self.assertAlmostEqual((line[1]-line[0]) @ motion, scale*100.)
                    self.assertIsNone(w._drag_plane(axis))
                line = w._handles()[0][0]
                start = QPoint(*np.rint(line.mean(0)).astype(int))
                end = start+QPoint(10, 0)
                QTest.mousePress(w, Qt.LeftButton, Qt.NoModifier, start)
                QTest.mouseMove(w, end)
                QTest.mouseRelease(w, Qt.LeftButton, Qt.NoModifier, end)
            self.assertEqual([axis for axis, _ in signals], [0]*4)
            self.assertTrue(all(delta > 0 for _, delta in signals))
            self.assertIsNotNone(w._rod_mesh())
            w.set_handle_lock(True)
            base = w._rod_mesh()[0]
            shifted = self.frames[18].copy()
            shifted[2:4, 0, 3] += 1.
            w.set_pose(shifted, 18, 'RightFoot')
            np.testing.assert_array_equal(w._rod_mesh()[0], base)
            w.set_handle_lock(False)
            np.testing.assert_allclose(w._rod_mesh()[0], base+[1., 0., 0.], atol=2e-7)
            self.assertFalse(w.grab().isNull())
            self.assertIsNone(w.error)
            w.set_handle(False)
            self.assertIsNone(w._rod_mesh())
            w.set_ik(False)
            self.assertGreater(len(w._handles()[0][0]), 2)
        finally:
            w.cleanup()
            w.close()
            w.deleteLater()
            app.processEvents()
