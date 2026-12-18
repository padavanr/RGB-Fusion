"""Mouse interaction in the standalone pose editor, without a model installation."""
import math
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from mocap.keyframe_view import KeyframeView

APP = QApplication.instance() or QApplication([])


class PoseViewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name)
        bind = np.tile(np.eye(4), (5, 1, 1))
        bind[:, :3, 3] = [[0, 0, 0], [0, .8, 0], [0, 1.65, 0], [.35, 1.25, 0], [.6, 1.0, 0]]
        bind[3, :3, :3] = [[0,-1,0],[1,0,0],[0,0,1]]
        self.anchors = dict(roles=dict(Root=0, Hips=1, Head=2, LeftForeArm=3, LeftHand=4),
                            bind=bind, rest=bind[:, :3, 3], parents=[-1, 0, 1, 1, 3], frames=1)
        self.pose = np.tile(np.eye(4, dtype='float32'), (6, 1, 1))
        np.save(path/'preview-frames.npy', self.pose[None])
        np.savez(path/'preview.npz',
                 vertices=np.array([[0,.5,0],[.4,.5,0],[0,1.4,0]], np.float32),
                 colors=np.ones((3,3), np.float32), faces=np.array([[0,1,2]], np.uint32),
                 rows=np.array([[0,1],[1,1],[2,1]], np.uint32),
                 weights=np.array([[1.,1.],[1.,1.],[1.,1.]], np.float32))
        self.w = w = KeyframeView()
        self.addCleanup(self.close)
        w.resize(820,680)
        w.load(path, path, self.anchors)
        w.show()
        APP.processEvents()

    def close(self):
        self.w.cleanup()
        self.w.close()
        self.w.deleteLater()
        APP.processEvents()

    def test_select_rotate_full_circle_and_group_undo(self):
        w = self.w
        selected, starts, moves = [], [], []
        w.selected.connect(selected.append)
        w.dragStarted.connect(lambda: starts.append(1))
        w.dragged.connect(lambda axis, delta: moves.append((axis, delta)))
        point = QPoint(*np.rint(w._controls()['LeftForeArm']).astype(int))
        QTest.mouseClick(w, Qt.LeftButton, Qt.NoModifier, point)
        self.assertEqual(selected, ['LeftForeArm'])
        w.set_pose(self.pose, 0, 'LeftForeArm')
        # A quarter turn in the bind pose must turn the local basis as well.
        rot = w.world[3, :3, :3]
        np.testing.assert_array_equal(rot, self.anchors['bind'][3, :3, :3])
        circle = w._handles()[2][0]
        pts = [QPoint(*np.rint(x).astype(int)) for x in np.roll(circle[:-1], -10, axis=0)[::4]]
        QTest.mousePress(w, Qt.LeftButton, Qt.NoModifier, pts[0])
        for pt in pts[1:] + pts[:1]:
            QTest.mouseMove(w, pt)
        QTest.mouseRelease(w, Qt.LeftButton, Qt.NoModifier, pts[0])
        self.assertEqual(starts, [1])
        self.assertEqual({a for a, _ in moves}, {2})
        self.assertAlmostEqual(sum(delta for _, delta in moves), 360., places=4)

    def test_root_uses_world_centimetres_and_preview_accepts_same_frame_edit(self):
        w = self.w
        w.set_pose(self.pose, 0, 'Root')
        for axis, (line, _, scale) in enumerate(w._handles()):
            index, direction = w._hit(line.mean(axis=0))
            self.assertEqual(index, axis)
            self.assertAlmostEqual((line[1]-line[0]) @ direction, scale*100)
        before = w._controls()['Head']
        self.pose[2, 0, 3] += .2
        w.set_pose(self.pose, 0, 'Head')
        self.assertGreater(np.linalg.norm(w._controls()['Head']-before), 10)
        w.set_skeleton(False)
        self.assertFalse(w.grab().isNull())
        self.assertIsNone(w.error)
        self.pose[2, 0, 3] = math.nan
        with self.assertRaises(ValueError):
            w.set_pose(self.pose, 0, 'Head')

    def test_alt_navigation_owns_the_pointer_over_a_handle(self):
        w = self.w
        w.set_pose(self.pose, 0, 'LeftForeArm')
        w.set_tool('rotate')
        moves, selections = [], []
        w.selected.connect(selections.append)
        w.dragged.connect(lambda *a: moves.append(a))

        def camera(button):
            cursor = QPoint(*np.rint(w._handles()[2][0][10]).astype(int))
            end = cursor + QPoint(40, 16)
            QTest.mousePress(w, button, Qt.AltModifier, cursor)
            QTest.mouseMove(w, end)
            QTest.mouseRelease(w, button, Qt.NoModifier, end)

        original = w.center.copy()
        yaw, distance = w.yaw, w.distance
        camera(Qt.LeftButton)
        self.assertNotEqual(w.yaw, yaw)
        np.testing.assert_array_equal(w.center, original)
        camera(Qt.MiddleButton)
        self.assertFalse(np.array_equal(w.center, original))
        panned = w.center.copy()
        self.assertEqual(w.distance, distance)
        camera(Qt.RightButton)
        self.assertLess(w.distance, distance)
        np.testing.assert_array_equal(w.center, panned)
        self.assertFalse(moves or selections)
        self.assertIsNone(w.last)

    def test_shift_on_press_uses_precision_instead_of_panning(self):
        w = self.w
        w.set_pose(self.pose, 0, 'LeftForeArm')
        line = w._handles()[2][0]
        start, end = [QPoint(*np.rint(line[i]).astype(int)) for i in (9, 17)]
        center = w.center.copy()
        moves = []
        w.dragged.connect(lambda axis, delta: moves.append(delta))
        for modifiers in (Qt.NoModifier, Qt.ShiftModifier):
            QTest.mousePress(w, Qt.LeftButton, modifiers, start)
            QTest.mouseMove(w, end)
            QTest.mouseRelease(w, Qt.LeftButton, modifiers, end)
        np.testing.assert_array_equal(w.center, center)
        self.assertEqual(len(moves), 2)
        self.assertAlmostEqual(moves[1], .2*moves[0])

    def test_screen_square_owns_overlapping_joint_and_middle_drag_reuses_plane(self):
        w = self.w
        self.pose[4, :3, 3] = self.anchors['bind'][3, :3, 3]-self.anchors['bind'][4, :3, 3]
        w.set_pose(self.pose, 0, 'LeftHand')
        w.set_tool('translate')
        start = QPoint(*np.rint(w._controls()['LeftHand']).astype(int))
        moves, selections = [], []
        w.selected.connect(selections.append)
        w.planeDragged.connect(moves.append)
        QTest.mouseClick(w, Qt.LeftButton, Qt.NoModifier, start)
        self.assertFalse(moves or selections)
        self.assertEqual(w.axis, w.SCREEN)
        for button, modifiers, pos in [(Qt.LeftButton, Qt.ShiftModifier, start),
                                       (Qt.MiddleButton, Qt.NoModifier, QPoint(27, 21))]:
            end = pos+QPoint(40, -21)
            QTest.mousePress(w, button, modifiers, pos)
            QTest.mouseMove(w, end)
            QTest.mouseRelease(w, button, modifiers, end)
        self.assertEqual(len(moves), 2)
        np.testing.assert_allclose(moves[0], .2*moves[1])
        self.assertAlmostEqual(moves[1] @ w._camera()[1][2], 0.)
        self.assertFalse(selections)

    def test_end_on_middle_drag_keeps_selected_axis(self):
        w = self.w
        w.set_pose(self.pose, 0, 'LeftHand')
        w.set_tool('translate')
        w.yaw = w.pitch = 0.
        w.frame_selected()
        w.axis = 2
        moves = []
        w.dragged.connect(lambda *args: moves.append(args))
        QTest.mousePress(w, Qt.MiddleButton, Qt.NoModifier, QPoint(27, 21))
        QTest.mouseMove(w, QPoint(67, 21))
        QTest.mouseRelease(w, Qt.MiddleButton, Qt.NoModifier, QPoint(67, 21))
        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 2)
        self.assertGreater(moves[0][1], 0.)
        self.assertLess(moves[0][1], 10.)

    def test_select_through_a_ring_and_frame_joint_without_keying(self):
        w = self.w
        w.set_pose(self.pose, 0, 'LeftForeArm')
        w.set_tool('rotate')
        starts = []
        w.dragStarted.connect(lambda: starts.append(1))
        w.selected.connect(lambda role: w.set_pose(self.pose, 0, role))
        # Place the wrist on the projected local Z ring to test hit priority.
        xy = w._handles()[2][0][9]
        eye, basis = w._camera()
        focal = w.height()*.5/math.tan(math.radians(20))
        ray = np.r_[(xy-[w.width()*.5, w.height()*.5])*[1,-1]/focal, 1.]
        self.pose[4, :3, 3] = eye + ray @ basis*w.distance - self.anchors['bind'][4, :3, 3]
        w.set_pose(self.pose, 0, 'LeftForeArm')
        self.assertIsInstance(w._hit(xy), tuple)
        QTest.mouseClick(w, Qt.LeftButton, Qt.NoModifier, QPoint(*np.rint(xy).astype(int)))
        self.assertEqual(w.role, 'LeftHand')
        self.assertEqual(w.tool, 'rotate')
        self.assertFalse(starts)
        w.frame_selected()
        np.testing.assert_allclose(w._controls()['LeftHand'], [w.width()/2, w.height()/2])
        distance = w.distance
        w.fit()
        self.assertGreater(w.distance, distance)
        w.set_tool('select')
        self.assertFalse(w._handles())
        QTest.mouseClick(w, Qt.LeftButton, Qt.NoModifier, QPoint(*np.rint(w._controls()['Head']).astype(int)))
        self.assertEqual(w.role, 'Head')
        self.assertFalse(starts)

    def test_drag_keeps_initial_axis_and_ring_until_release(self):
        w = self.w
        w.set_pose(self.pose, 0, 'LeftForeArm')
        w.set_tool('rotate')
        axis = w._handles()[2][0].copy()
        point = QPoint(*np.rint(axis[9]).astype(int))
        end = QPoint(*np.rint(axis[14]).astype(int))
        QTest.mousePress(w, Qt.LeftButton, Qt.NoModifier, point)
        QTest.mouseMove(w, end)
        before = w.joints[3].copy()
        self.pose[3, :3, :3] = [[0,0,1],[0,1,0],[-1,0,0]]
        self.pose[3, :3, 3] = before-self.pose[3, :3, :3] @ self.anchors['bind'][3, :3, 3]
        w.set_pose(self.pose, 0, 'LeftForeArm')
        w.set_tool('translate')
        self.assertEqual(w.tool, 'rotate')
        np.testing.assert_allclose(w._handles()[2][0], axis, atol=1e-4)
        self.pose[3, 0, 3] += .2
        w.set_pose(self.pose, 0, 'LeftForeArm')
        self.assertGreater(np.linalg.norm(w._handles()[2][0][0]-axis[0]), 8)
        axis = w._handles()[2][0].copy()
        QTest.mouseRelease(w, Qt.LeftButton, Qt.NoModifier, end)
        self.assertFalse(np.array_equal(w._handles()[2][0], axis))
        self.assertEqual(w.axis, 2)
        moves = []
        w.dragged.connect(lambda *a: moves.append(a))
        QTest.mousePress(w, Qt.MiddleButton, Qt.NoModifier, QPoint(27, 21))
        QTest.mouseMove(w, QPoint(67, 21))
        QTest.mouseRelease(w, Qt.MiddleButton, Qt.NoModifier, QPoint(67, 21))
        self.assertEqual(moves, [(2, 20.)])
