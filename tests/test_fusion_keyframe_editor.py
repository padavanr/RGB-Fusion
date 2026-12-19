"""Exercise the actual layer editor and clip hand-off without Blender or a video."""
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QInputDialog, QMessageBox, QWidget

from mocap import keyframe_ui
from mocap.keyframe_editor import KeyframeEditor
from mocap.retarget import animation_layers as layers
from mocap.retarget.mapping import NAMES, PARENTS

APP = QApplication.instance() or QApplication([])


class KeyframeEditorTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = folder = Path(temp.name)
        names = sorted(NAMES)
        roles = {role: names.index(role) for role in NAMES}
        roles['Root'] = roles['Hips']
        parents = [-1]*len(names)
        for role, parent in zip(NAMES[1:], PARENTS[1:]):
            parents[roles[role]] = roles[NAMES[parent]]
        bind = np.tile(np.eye(4), (len(names), 1, 1))
        bind[:, 1, 3] = np.linspace(.05, 1.8, len(names))
        data = dict(version=1, names=names, roles=roles, parents=parents, bind=bind.tolist(), frames=40)
        (folder/'animation-anchors.json').write_text(json.dumps(data), encoding='utf8')
        self.anchors = layers.load_anchors(folder)
        self.base = np.tile(np.eye(4, dtype='float32'), (40, len(names)+1, 1, 1))
        np.save(folder/'preview-frames.npy', self.base)
        np.savez(folder/'preview.npz', vertices=np.array([[0, .5, 0], [.4, .5, 0], [0, 1.4, 0]], np.float32),
                 colors=np.ones((3, 3), np.float32), faces=np.array([[0, 1, 2]], np.uint32),
                 rows=np.array([[0, 1], [1, 1], [2, 1]], np.uint32),
                 weights=np.array([[1., 1.]]*3, np.float32))
        self.owner = QWidget()
        self.addCleanup(self.owner.deleteLater)
        self.owner.character_path = Mock(return_value=folder)
        self.owner.start_character_job = Mock()
        self.character = dict(id='rig', name='Actor', kind='mixamo', asset='rig/asset')
        self.saved = Mock()
        for method in ('information', 'warning'):
            guard = patch.object(QMessageBox, method)
            setattr(self, method, guard.start())
            self.addCleanup(guard.stop)

    def editor(self, profile=None, *, standalone=True, fresh=False):
        dialog = KeyframeEditor(self.owner, 'Take', self.folder, self.folder, self.anchors, 30.,
                                profile, self.saved, standalone=standalone, fresh=fresh)
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.release)
        return dialog

    def active_editor(self):
        d = self.editor()
        d.show()
        d.activateWindow()
        d.view.setFocus()
        APP.processEvents()
        self.addCleanup(d.hide)
        return d

    def test_maya_shortcuts_change_tools_and_camera_without_adding_keys(self):
        d = self.active_editor()
        w = d.view
        QTest.keyClick(w, Qt.Key_Q)
        self.assertEqual(d.tool, 'select')
        self.assertFalse(w._handles())
        QTest.keyClick(w, Qt.Key_W)
        self.assertEqual((d.tool, d.channel), ('translate', 'Root'))
        self.assertEqual(len(w._handles()[0][0]), 2)
        self.assertTrue(d.ik.isChecked())
        d.select('LeftArm')
        self.assertFalse(w._handles())
        self.assertEqual(d.role, 'LeftArm')
        d.select('RightHand')
        self.assertEqual(d.channel, 'RightHandIK')
        QTest.keyClick(w, Qt.Key_F)
        np.testing.assert_allclose(w._controls()['RightHand'], [w.width()/2, w.height()/2])
        QTest.keyClick(w, Qt.Key_A)
        self.assertTrue(w.auto_fit)
        QTest.keyClick(w, Qt.Key_E)
        self.assertEqual((d.tool, d.channel), ('rotate', 'RightHand'))
        self.assertGreater(len(w._handles()[0][0]), 2)
        QTest.keyClick(w, Qt.Key_Space)
        self.assertTrue(d.playback.isActive())
        QTest.keyClick(w, Qt.Key_Space)
        self.assertFalse(d.playback.isActive())
        QTest.keyClick(w, Qt.Key_Space)
        QTest.mouseClick(w, Qt.MiddleButton, Qt.NoModifier, QPoint(19, 27))
        self.assertFalse(d.playback.isActive())
        self.assertEqual(d.layer['keys'], {})
        self.assertFalse(d.dirty)
        self.assertFalse(d.stack)

    def test_number_shortcuts_edit_only_the_active_layer_and_keep_weight_separate(self):
        d = self.active_editor()
        w = d.view
        w.setFocus()
        QTest.keyClick(w, Qt.Key_2)  # No copied pose yet.
        self.assertFalse(d.stack)
        d.seek(3)
        d.changed(0, 7.)
        first = deepcopy(d.layer)
        d.add()
        d.seek(3)
        d.changed(0, 35.)
        QTest.keyClick(w, Qt.Key_1)
        d.seek(12)
        QTest.keyClick(w, Qt.Key_2)
        self.assertEqual(layers.value(d.layer, 'Hips', 12), [35., 0., 0.])
        self.assertTrue(any(f == 12 for f, *_ in d.layer['keys']['Hips']))
        pose_keys = deepcopy(d.layer['keys'])
        QTest.keyClick(w, Qt.Key_4, Qt.KeypadModifier)
        self.assertEqual(d.layer['weight_keys'], [[12, 0.]])
        self.assertEqual(d.layer['keys'], pose_keys)
        QTest.keyClick(w, Qt.Key_3)
        self.assertFalse(any(f == 12 for track in d.layer['keys'].values() for f, *_ in track))
        self.assertEqual(d.layer['weight_keys'], [[12, 0.]])
        self.assertTrue(any(f == 3 for f, *_ in d.layer['keys']['Hips']))
        self.assertEqual(d.profile['layers'][0], first)
        QTest.keyClick(w, Qt.Key_Z, Qt.ControlModifier)
        self.assertEqual(d.layer['keys'], pose_keys)
        QTest.keyClick(w, Qt.Key_Z, Qt.ControlModifier)
        self.assertFalse(d.layer.get('weight_keys'))
        self.assertEqual(d.layer['keys'], pose_keys)

    def test_number_shortcuts_do_not_intercept_frame_input(self):
        d = self.active_editor()
        entry = d.counter.lineEdit()
        entry.setFocus()
        entry.selectAll()
        QTest.keyClicks(entry, '14')
        QTest.keyClick(entry, Qt.Key_Return)
        self.assertEqual(d.frame, 13)
        self.assertFalse(d.clipboard or d.layer.get('weight_keys'))

    def test_escape_reverts_one_drag_and_repeat_reuses_only_completed_transform(self):
        d = self.active_editor()
        w = d.view
        QTest.keyClick(w, Qt.Key_W)
        start, end = QPoint(35, 40), QPoint(80, 40)
        QTest.mousePress(w, Qt.MiddleButton, Qt.NoModifier, start)
        QTest.mouseMove(w, end)
        self.assertIn('Root', d.layer['keys'])
        QTest.keyClick(w, Qt.Key_E)
        self.assertEqual(d.tool, 'translate')
        QTest.keyClick(w, Qt.Key_Escape)
        QTest.mouseRelease(w, Qt.MiddleButton, Qt.NoModifier, end)
        self.assertTrue(d.isVisible())
        self.assertFalse(d.dirty)
        self.assertFalse(d.layer['keys'] or d.stack)
        QTest.keyClick(w, Qt.Key_G)
        self.assertFalse(d.layer['keys'])
        QTest.mousePress(w, Qt.MiddleButton, Qt.NoModifier, start)
        QTest.mouseMove(w, end)
        QTest.mouseRelease(w, Qt.MiddleButton, Qt.NoModifier, end)
        x = d.layer['keys']['Root'][0][1]
        self.assertGreater(x, 0)
        QTest.keyClick(w, Qt.Key_G)
        self.assertAlmostEqual(d.layer['keys']['Root'][0][1], x*2)
        self.assertEqual(len(d.stack), 2)
        d.undo.click()
        QTest.mousePress(w, Qt.MiddleButton, Qt.NoModifier, start)
        QTest.mouseMove(w, end)
        QTest.keyClick(w, Qt.Key_Escape)
        QTest.mouseRelease(w, Qt.MiddleButton, Qt.NoModifier, end)
        self.assertTrue(d.redo.isEnabled())
        self.assertAlmostEqual(d.layer['keys']['Root'][0][1], x)
        d.redo.click()
        self.assertAlmostEqual(d.layer['keys']['Root'][0][1], x*2)
        QTest.keyClick(w, Qt.Key_E)
        QTest.keyClick(w, Qt.Key_G)
        self.assertNotIn('Hips', d.layer['keys'])

    def test_screen_square_drag_is_a_single_undoable_repeatable_transform(self):
        d = self.active_editor()
        w = d.view
        d.set_tool('translate')
        w.yaw, w.pitch = .67, .42
        center = w._controls()['Hips']
        start = QPoint(*np.rint(center).astype(int))
        end = start+QPoint(28, -16)
        QTest.mouseClick(w, Qt.LeftButton, Qt.NoModifier, start)
        self.assertEqual((d.role, d.channel), ('Hips', 'Root'))
        self.assertFalse(d.stack or d.layer['keys'])
        QTest.mousePress(w, Qt.LeftButton, Qt.NoModifier, start)
        QTest.mouseMove(w, end)
        np.testing.assert_allclose(w._controls()['Hips']-center, [28,-16], atol=1.e-4)
        QTest.keyClick(w, Qt.Key_Escape)
        QTest.mouseRelease(w, Qt.LeftButton, Qt.NoModifier, end)
        self.assertFalse(d.dirty or d.stack or d.layer['keys'])
        QTest.mousePress(w, Qt.LeftButton, Qt.NoModifier, start)
        QTest.mouseMove(w, start+QPoint(10, -5))
        QTest.mouseMove(w, end)
        QTest.mouseRelease(w, Qt.LeftButton, Qt.NoModifier, end)
        self.assertEqual(len(d.stack), 1)
        xyz = np.asarray(layers.value(d.layer, 'Root', 0))
        self.assertTrue(np.all(np.abs(xyz) > .001))
        QTest.keyClick(w, Qt.Key_G)
        np.testing.assert_allclose(layers.value(d.layer, 'Root', 0), 2*xyz)
        d.undo.click()
        np.testing.assert_allclose(layers.value(d.layer, 'Root', 0), xyz)
        d.undo.click()
        self.assertFalse(d.layer['keys'])
        d.redo.click()
        np.testing.assert_allclose(layers.value(d.layer, 'Root', 0), xyz)

    def test_ik_channel_is_separate_from_rotation_and_rebuilds_transition(self):
        d = self.editor()
        d.select('LeftHand')
        d.key_pose()
        d.ik.click()
        self.assertEqual(d.channel, 'LeftHandIK')
        self.assertTrue(d.view.ik)
        d.seek(18)
        d.view.dragStarted.emit()
        d.view.dragged.emit(0, 3.)
        self.assertEqual(d.layer['keys']['LeftHandIK'], [[0,0.,0.,0.], [18,3.,0.,0.]])
        d.generate()
        self.assertEqual(d.layer['keys']['LeftHandIK'][-1], [18,0.,0.,0.])
        d.choose(0)
        d.move_keys(18, 19, False)
        self.assertEqual(d.layer['keys']['LeftHandIK'][-1][0], 19)
        d.ik.click()
        self.assertEqual(d.channel, 'LeftHandIK')
        d.tools['rotate'].click()
        self.assertEqual(d.channel, 'LeftHand')
        self.assertEqual(d.layer['keys']['LeftHand'], [[0,0.,0.,0.]])
        self.assertTrue(d.save())

    def test_ring_rotates_in_the_displayed_frame_with_mixed_angles_and_another_layer(self):
        d = self.active_editor()
        w = d.view
        d.select('LeftHand')
        i = w.roles[d.role]
        d.changed(0, 70.)
        for extra in (False, True):
            if extra:
                d.weight.setValue(50)
                d.add()
                d.changed(1, -32.)
                d.choose(0)
            before = w.world[i].copy()
            history = len(d.stack)
            original = deepcopy(d.profile)
            w.axis = 2
            start = QPoint(50, 60)
            QTest.mousePress(w, Qt.MiddleButton, Qt.NoModifier, start)
            for dx in (10, 20, -8, 40):
                QTest.mouseMove(w, start+QPoint(dx, 0))
                angle = np.deg2rad(.5*dx*d.layer['weight'])
                c, s = np.cos(angle), np.sin(angle)
                expected = before[:3, :3] @ [[c,-s,0],[s,c,0],[0,0,1]]
                np.testing.assert_allclose(w.world[i, :3, :3], expected, atol=1.e-6)
            QTest.mouseRelease(w, Qt.MiddleButton, Qt.NoModifier, start+QPoint(40, 0))
            self.assertEqual(len(d.stack), history+1)
            after = deepcopy(d.profile)
            d.undo.click()
            self.assertEqual(d.profile, original)
            d.redo.click()
            self.assertEqual(d.profile, after)

    def test_ring_unwraps_both_directions_and_zero_net_drags_preserve_history(self):
        d = self.active_editor()
        w = d.view
        d.select('LeftHand')
        start = QPoint(100, 60)
        for axis, value in [(0, 179.), (0, -179.), (1, 89.), (1, -89.), (2, 179.), (2, -179.)]:
            d.changed(axis, value)
            before = deepcopy(d.profile)
            history = len(d.stack)
            w.axis = axis
            QTest.mousePress(w, Qt.MiddleButton, Qt.NoModifier, start)
            for dx in (2, 10, 20, -8, -2, 0):
                QTest.mouseMove(w, start+QPoint(dx, 0))
                xyz = layers.value(d.layer, d.channel, d.frame)
                np.testing.assert_allclose(xyz, np.eye(3)[axis]*(value+.5*dx), atol=1.e-7)
            QTest.mouseRelease(w, Qt.MiddleButton, Qt.NoModifier, start)
            self.assertEqual(d.profile, before)
            self.assertEqual(len(d.stack), history)
            d.changed(axis, 0.)

    def test_pin_release_and_automatic_contact_survive_undo(self):
        d = self.editor()
        d.seek(10)
        d.set_contact('LeftHand', 4, 30, 'pin')
        self.assertTrue(d.protected)
        self.assertFalse(d.view._handles())
        self.assertIn('LeftHand', d.view.locked)
        d.set_contact('LeftHand', 9, 17, 'free')
        self.assertFalse(d.protected)
        self.assertTrue(d.view._handles())
        d.undo.click()
        self.assertTrue(d.protected)
        d.redo.click()
        self.assertFalse(d.protected)
        d.seek(17)
        self.assertTrue(d.protected)
        d.set_contact('LeftHand', 0, 40, 'auto')
        self.assertFalse(d.protected)
        self.assertFalse(d.locks['edits'])
        d.feet.click()
        self.assertTrue(d.locks['feet'])
        d.undo.click()
        self.assertFalse(d.locks['feet'])

    def test_click_contact_badge_changes_only_frames_after_the_key(self):
        d = self.active_editor()
        w = d.view
        d.seek(10)
        d.set_contact('LeftHand', 4, 30, 'pin')
        d.set_contact('RightFoot', 8, 12, 'pin')
        other = deepcopy(d.locks['edits']['RightFoot'])

        def click():
            pt = np.rint(w._controls()['LeftHand'] + w.CONTACT_OFFSET).astype(int)
            self.assertEqual(w._contact_badge_hit(pt), 'LeftHand')
            QTest.mouseClick(w, Qt.LeftButton, Qt.NoModifier, QPoint(*map(int, pt)))

        click()
        self.assertEqual(d.locks['edits']['LeftHand'][1], [10, 30, None])
        self.assertEqual(d.locks['keys']['LeftHand'], [[10, 'free']])
        self.assertIn('LeftHand', w.released)
        self.assertNotIn('LeftHand', w.locked)
        d.seek(30)
        self.assertNotIn('LeftHand', w.released)
        d.seek(19)
        click()
        a, b, target = d.locks['edits']['LeftHand'][-1]
        self.assertEqual((a, b), (19, 30))
        d.seek(9)
        self.assertIn('LeftHand', w.locked)
        d.seek(18)
        self.assertIn('LeftHand', w.released)
        d.seek(19)
        self.assertEqual(len(target), 12)
        self.assertIn('LeftHand', w.locked)
        self.assertEqual(d.locks['edits']['RightFoot'], other)
        d.undo.click()
        self.assertIn('LeftHand', w.released)
        d.undo.click()
        self.assertIn('LeftHand', w.locked)

    def test_inserting_a_contact_key_keeps_future_keys(self):
        from mocap.retarget import contact_lock
        config = contact_lock.settings(30.)
        contact_lock.key(config,'LeftFoot',8,40,'free')
        contact_lock.key(config,'LeftFoot',22,40,'auto')
        contact_lock.key(config,'LeftFoot',2,40,'free')
        self.assertEqual(config['keys']['LeftFoot'], [[2,'free'],[8,'free'],[22,'auto']])
        self.assertFalse(contact_lock.released(config,'LeftFoot',1))
        self.assertTrue(contact_lock.released(config,'LeftFoot',21))
        self.assertFalse(contact_lock.released(config,'LeftFoot',22))

    def test_prop_hand_badge_hovers_releases_and_restores_without_editing_grip_keys(self):
        d = self.active_editor()
        w = d.view
        d.profile['prop'] = dict(kind='torch',motion='follow', keys=[[0,'right']],
                                 length_cm=42.,spacing_cm=10.,diameter_mm=30.,
                                 angles=[0.]*3,offset_cm=[0.]*3,stabilize=False)
        d.seek(8)
        d.sync()
        prop = deepcopy(d.profile['prop'])
        self.assertIn('RightHand', w.locked)

        def click():
            pt = np.rint(w._controls()['RightHand'] + w.CONTACT_OFFSET).astype(int)
            self.assertEqual(w._contact_badge_hit(pt), 'RightHand')
            pos = QPoint(*map(int,pt))
            move = QMouseEvent(QEvent.MouseMove, QPointF(pos), QPointF(w.mapToGlobal(pos)),
                               Qt.NoButton, Qt.NoButton, Qt.NoModifier)
            QApplication.sendEvent(w, move)
            self.assertEqual(w.contact_hover, 'RightHand')
            QTest.mouseClick(w, Qt.LeftButton, Qt.NoModifier, pos)

        d.select('RightHand')
        QTest.keyClick(w, Qt.Key_S)
        self.assertEqual(d.locks['keys']['RightHand'], [[8,'auto']])
        d.seek(12)
        click()
        self.assertIn('RightHand', w.released)
        self.assertNotIn('RightHand', w.locked)
        self.assertEqual(d.locks['edits']['RightHand'], [[12,d.n,None]])
        self.assertEqual(d.profile['prop'],prop)
        d.seek(17)
        QTest.keyClick(w, Qt.Key_S)
        self.assertIn(17, d.timeline.keys[0])
        self.assertEqual(d.timeline.contact_keys['RightHand'][17],'free')
        d.seek(25)
        click()
        QTest.keyClick(w, Qt.Key_S)
        self.assertEqual(d.locks['keys']['RightHand'], [[8,'auto'],[12,'free'],[17,'free'],[25,'auto']])
        self.assertEqual(d.profile['prop'],prop)
        snapshot = json.loads(json.dumps(d.checked()))
        fresh = self.editor(snapshot)
        for frame, expected in ((11,True),(12,False),(24,False),(25,True),(38,True),(16,False)):
            fresh.seek(frame)
            self.assertEqual('RightHand' in fresh.view.locked,expected,frame)
        d.undo.click() # pose key only; the return click remains
        self.assertIn('RightHand',w.locked)
        d.undo.click()
        self.assertIn('RightHand',w.released)

    def test_motion_audit_timeline_jump_apply_mute_and_invalidate(self):
        from mocap.motion_audit_ui import AuditDialog
        d = self.active_editor()
        self.assertTrue(d.motions.isEnabled())
        self.assertFalse(self.editor(standalone=False).motions.isEnabled())
        d.layer['keys']['LeftHand'] = [[i,0.,0.,(-1.)**i*2] for i in range(d.n)]
        d.refresh()
        panel = AuditDialog(d)
        self.addCleanup(panel.shutdown)
        for _ in range(500):
            time.sleep(.01)
            APP.processEvents()
            if not panel.timer.isActive():
                break
        self.assertIsNotNone(panel.result,panel.status.text())
        self.assertTrue(panel.apply.isEnabled())
        self.assertFalse(d.dirty)
        with patch('mocap.motion_audit_ui.AuditDialog',return_value=panel), \
                patch.object(panel,'exec',side_effect=panel.commit):
            d.audit.click()
        self.assertEqual(len(d.profile['layers']),2)
        self.assertIs(d.timeline.audit,panel.result['after'])
        d.mute.click()
        self.assertIs(d.timeline.audit,panel.result['before'])
        peak = d.timeline.audit['peaks'][0]
        QTest.mouseClick(d.timeline,Qt.LeftButton,Qt.NoModifier,
                         QPoint(round(d.timeline.x(peak['frame'])),87))
        self.assertEqual((d.frame,d.role),(peak['frame'],peak['role']))
        d.mute.click()
        self.assertIs(d.timeline.audit,panel.result['after'])
        d.changed(0,5.)
        self.assertIsNone(d.timeline.audit)
        self.assertTrue(d.checked())

    def test_layer_order_weight_mute_and_undo_branch(self):
        d = self.editor()
        d.select('Root')
        d.axes[0].setValue(10.)
        d.add()
        with patch.object(QInputDialog, 'getText', return_value=('  Шаг  ', True)):
            d.rename()
        d.axes[0].setValue(20.)
        d.weight.setValue(25)
        root = self.anchors['roles']['Root']
        self.assertAlmostEqual(d.view.pose[root, 0, 3], .15)
        d.mute.click()
        self.assertAlmostEqual(d.view.pose[root, 0, 3], .10)
        d.undo.click()
        self.assertFalse(d.mute.isChecked())
        self.assertAlmostEqual(d.view.pose[root, 0, 3], .15)
        d.up.click()
        self.assertEqual((d.idx, d.layer['name']), (0, 'Шаг'))
        d.remove.click()
        self.assertEqual(len(d.profile['layers']), 1)
        self.assertFalse(d.remove.isEnabled())
        d.undo.click()
        self.assertEqual(d.layer['weight'], .25)
        d.redo.click()
        self.assertAlmostEqual(d.view.pose[root, 0, 3], .10)
        d.undo.click()
        d.axes[0].setValue(40.)
        self.assertFalse(d.redo.isEnabled())
        self.assertAlmostEqual(d.view.pose[root, 0, 3], .20)
        np.testing.assert_array_equal(np.load(self.folder/'preview-frames.npy'), self.base)

    def test_simple_capture_and_keyed_weight(self):
        d=self.editor(standalone=False)
        self.assertFalse(d.advanced.isChecked())
        self.assertTrue(d.neural.isHidden())
        self.assertTrue(d.axes[0].isHidden())
        self.assertFalse(d.local.isChecked())
        d.select('LeftHand')
        d.changed(0,40.)
        d.key_button()
        self.assertEqual(list(d.layer['keys']),['LeftHand'])
        d.set_weight_key(0)
        d.seek(18); d.set_weight_key(100)
        d.seek(36); d.set_weight_key(0)
        self.assertEqual(d.layer['weight_keys'],[[0,0.],[18,1.],[36,0.]])
        for frame,value in [(0,0),(9,50),(18,100),(27,50),(36,0),(39,0)]:
            d.seek(frame)
            self.assertEqual(d.weight.value(),value)
            self.assertEqual(d.weight_key.isChecked(),frame in (0,18,36))
        self.assertEqual(d.timeline.weight_keys,{0,18,36})
        original=deepcopy(d.profile)
        d.move_weight_key(18,20)
        self.assertEqual(d.timeline.weight_keys,{0,20,36})
        d.undo.click()
        self.assertEqual(d.profile,original)
        d.seek(18)
        d.weight.setValue(70)
        self.assertIn([18,.7],d.layer['weight_keys'])
        d.erase_weight_key()
        self.assertNotIn(18,d.timeline.weight_keys)
        d.undo.click()
        self.assertIn([18,.7],d.layer['weight_keys'])
        self.assertTrue(d.save())
        self.assertIn([18,.7],self.saved.call_args.args[0]['layers'][0]['weight_keys'])
        d.advanced.click()
        self.assertFalse(d.neural.isHidden())
        self.assertFalse(d.axes[0].isHidden())

    def test_capture_drag_groups_undo_and_limits_first_edit_in_time(self):
        d = self.editor(standalone=False)
        d.advanced.click()
        d.local.setChecked(True)
        d.counter.setValue(16)
        d.view.selected.emit('LeftHand')
        d.view.dragStarted.emit()
        for delta in (5., 8., -3.):
            d.view.dragged.emit(2, delta)
        self.assertEqual(d.layer['keys']['LeftHand'], [[6, 0, 0, 0], [15, 0, 0, 10], [24, 0, 0, 0]])
        self.assertEqual(d.timeline.keys[1], {6, 15, 24})
        d.undo.click()
        self.assertEqual(d.layer['keys'], {})
        d.redo.click()
        self.assertEqual(d.axes[2].value(), 10.)
        d.skip(1)
        self.assertEqual((d.frame, d.counter.value()), (24, 25))
        d.skip(-1)
        d.erase.click()
        self.assertEqual(d.timeline.keys[1], {6, 24})
        d.seek(100)
        d.select('Root')
        d.axes[1].setValue(5.)
        self.assertEqual(d.layer['keys']['Root'], [[30, 0, 0, 0], [39, 0, 5, 0]])

    def test_pose_copy_and_retime_one_joint_or_whole_layer_without_overwrite(self):
        d = self.editor()
        d.axes[1].setValue(20.)
        d.key_pose()
        self.assertEqual(set(d.layer['keys']), set(d.roles))
        d.copy_pose()
        d.timeline.seek.emit(12)
        d.paste.click()
        timeline = d.timeline
        timeline.resize(1000, 100)

        def drag(start, end, lane):
            source = QPoint(round(timeline.x(start)), lane)
            target = QPoint(round(timeline.x(end)), lane)
            QTest.mousePress(timeline, Qt.LeftButton, Qt.NoModifier, source)
            QTest.mouseMove(timeline, target)
            QTest.mouseRelease(timeline, Qt.LeftButton, Qt.NoModifier, target)

        drag(12, 7, 80)  # Only the selected joint.
        self.assertEqual(d.timeline.keys, ({0, 7, 12}, {0, 7}))
        self.assertEqual(d.layer['keys']['Hips'][1], [7, 0, 20, 0])
        before = deepcopy(d.profile)
        drag(0, 7, 48)  # A conflicting joint blocks the whole pose move.
        self.assertEqual(d.profile, before)
        drag(0, 4, 48)
        self.assertEqual(d.timeline.keys, ({4, 7, 12}, {4, 7}))
        self.assertTrue(all(track[0][0] == 4 for track in d.layer['keys'].values()))
        d.undo.click()
        self.assertEqual(d.profile, before)
        d.redo.click()
        self.assertEqual(d.timeline.keys[0], {4, 7, 12})

    def test_neural_transition_is_separate_and_preserves_authored_poses(self):
        d = self.editor()
        d.key_joint()
        d.generate()
        self.information.assert_called_once()
        self.assertEqual(len(d.profile['layers']), 1)
        d.seek(18)
        d.axes[0].setValue(64.)
        authored = deepcopy(d.layer)
        d.generate()
        self.warning.assert_not_called()
        self.assertEqual(d.idx, 1)
        self.assertEqual(d.profile['layers'][0], authored)
        track = d.layer['keys']['Hips']
        self.assertEqual(track[0], [0, 0, 0, 0])
        self.assertEqual(track[-1], [18, 0, 0, 0])
        self.assertGreater(np.max(np.abs(np.asarray(track)[:, 1:])), .01)
        d.undo.click()
        self.assertEqual(d.profile['layers'], [authored])
        d.redo.click()
        self.assertEqual(d.layer['keys']['Hips'], track)

    def test_linked_dynamics_checkbox_undo_and_regeneration(self):
        d = self.editor()
        d.select('Root')
        d.key_joint()
        d.seek(25)
        d.changed(0, 40.)
        authored = deepcopy(d.layer)
        d.generate()
        linked = deepcopy(d.layer)
        self.assertTrue(linked['follows_previous'] and linked['dynamics'])
        self.assertTrue(d.physics.isChecked())
        d.physics.click()
        plain = deepcopy(d.layer)
        self.assertFalse(plain['dynamics'])
        self.assertNotEqual(plain['keys'], linked['keys'])
        d.undo.click()
        self.assertTrue(d.physics.isChecked())
        self.assertEqual(d.layer, linked)
        d.redo.click()
        self.assertFalse(d.physics.isChecked())
        self.assertEqual(d.layer, plain)
        d.choose(0)
        d.physics.click()
        self.assertEqual(d.follow(), linked)
        d.generate()
        self.warning.assert_not_called()
        self.assertEqual(d.profile['layers'], [authored, linked])

    def test_neural_layer_rebuild_preserves_authored_poses_and_respects_manual_edits(self):
        d = self.editor()
        d.key_pose()
        d.seek(25)
        d.changed(0, 60.)
        d.generate()
        initial = deepcopy(d.layer)
        d.weight.setValue(42)
        d.choose(0)
        d.move_keys(25, 16, True)
        generated = d.profile['layers'][1]
        self.assertNotEqual(initial['keys'], generated['keys'])
        self.assertEqual(generated['keys']['Hips'][-1], [16, 0., 0., 0.])
        self.assertAlmostEqual(generated['weight'], .42)
        d.mute.click()
        self.assertEqual(generated['keys'], {})
        d.mute.click()
        self.assertTrue(generated['keys'])
        d.generate()
        self.assertEqual(len(d.profile['layers']), 2)
        d.seek(11)
        d.changed(2, 21.)
        manual = deepcopy(d.layer)
        d.choose(0)
        d.changed(2, 18.)
        self.assertEqual(d.profile['layers'][1], manual)

    def test_transport_keying_and_history_shortcuts_preserve_active_tool(self):
        d = self.active_editor()
        v = d.view
        d.select('LeftHand')
        QTest.keyClick(v, Qt.Key_W, Qt.ShiftModifier)
        self.assertEqual(list(d.layer['keys']), ['LeftHandIK'])
        self.assertEqual(d.tool, 'rotate')
        d.seek(18)
        QTest.keyClick(v, Qt.Key_E, Qt.ShiftModifier)
        self.assertEqual(d.layer['keys']['LeftHand'][0][0], 18)
        QTest.keyClick(v, Qt.Key_Comma)
        self.assertEqual(d.frame, 0)
        QTest.keyClick(v, Qt.Key_Period)
        self.assertEqual(d.frame, 18)
        QTest.keyClick(v, Qt.Key_Comma, Qt.AltModifier)
        self.assertEqual(d.frame, 17)
        QTest.keyClick(v, Qt.Key_Period, Qt.AltModifier)
        self.assertEqual(d.frame, 18)
        QTest.keyClick(v, Qt.Key_V, Qt.AltModifier)
        self.assertTrue(d.playback.isActive())
        QTest.keyClick(v, Qt.Key_V, Qt.AltModifier | Qt.ShiftModifier)
        self.assertEqual(d.frame, 0)
        self.assertFalse(d.playback.isActive())
        QTest.keyClick(v, Qt.Key_Z)
        self.assertNotIn('LeftHand', d.layer['keys'])
        QTest.keyClick(v, Qt.Key_Z, Qt.ShiftModifier)
        self.assertIn('LeftHand', d.layer['keys'])

    def test_second_full_pose_autogenerates_and_remains_one_undo_action(self):
        d = self.editor(fresh=True)
        self.assertTrue(d.auto_transition.isChecked())
        d.key_pose()
        d.seek(30)
        d.set_tool('translate')
        d.select('LeftFoot')
        d.changed(2, 32.)
        self.assertIsNone(d.follow())
        before = deepcopy(d.profile)
        d.key_pose()
        self.assertEqual(d.idx, 0)
        self.assertTrue(d.follow()['dynamics'])
        self.assertTrue(d.follow()['keys']['LeftFootIK'])
        after = deepcopy(d.profile)
        d.undo.click()
        self.assertEqual(d.profile, before)
        d.redo.click()
        self.assertEqual(d.profile, after)
        d.seek(37)
        d.changed(2, 40.)
        d.key_pose()
        self.assertEqual(len(d.profile['layers']), 2)
        self.assertEqual(d.idx, 0)
        self.assertNotEqual(d.profile['layers'][1], after['layers'][1])
        self.information.assert_not_called()
        self.warning.assert_not_called()

    def test_auto_does_not_add_empty_layers_or_change_loaded_animation(self):
        d = self.editor(fresh=True)
        d.key_pose()
        d.seek(12)
        d.key_pose()
        self.assertIsNone(d.follow())
        self.information.assert_not_called()
        d.auto_transition.click()
        d.changed(0, 25.)
        d.key_pose()
        self.assertIsNone(d.follow())
        loaded = self.editor(d.profile, fresh=True)
        self.assertFalse(loaded.auto_transition.isChecked())
        self.assertFalse(self.editor(standalone=False).auto_transition.isChecked())
        d.neural.click()
        self.assertTrue(d.layer['follows_previous'])
        self.warning.assert_not_called()

    def walking_editor(self):
        # A standing, symmetric rig in metres, with an untouched rest take.
        bind, roles = self.anchors['bind'], self.anchors['roles']
        for role, y in zip(('Hips','Spine','Spine1','Spine2','Neck','Head'), (1.,1.1,1.25,1.4,1.58,1.72)):
            bind[roles[role],1,3] = y
        for side, sign in [('Left',1.),('Right',-1.)]:
            for name,x,y,z in [('UpLeg',.11,1.,0.),('Leg',.11,.55,.02),('Foot',.11,.08,0.),
                               ('ToeBase',.11,.03,.15),('Shoulder',.04,1.5,0.),('Arm',.19,1.5,0.),
                               ('ForeArm',.48,1.5,0.),('Hand',.73,1.5,0.)]:
                bind[roles[side+name],:3,3] = [sign*x,y,z]
        d = self.editor(fresh=True)
        d.show()
        d.activateWindow()
        d.view.setFocus()
        APP.processEvents()
        self.addCleanup(d.hide)
        QTest.keyClick(d.view, Qt.Key_S)
        d.seek(36)
        QTest.keyClick(d.view, Qt.Key_W)
        d.axes[2].setValue(120.)
        self.assertIsNone(d.follow())
        QTest.keyClick(d.view, Qt.Key_S)
        self.warning.assert_not_called()
        return d

    def test_auto_steps_follow_view_preserves_pan_and_can_be_disabled(self):
        d = self.walking_editor()
        self.assertTrue(d.track_steps.isVisible())
        end = d.view.center.copy()
        d.seek(0)
        self.assertAlmostEqual(end[2]-d.view.center[2], 1.2, places=5)
        d.view.center[0] += .35
        d.seek(36)
        np.testing.assert_allclose(d.view.center, end+[.35,0,0], atol=1.e-6)
        d.track_steps.click()
        d.seek(0)
        np.testing.assert_allclose(d.view.center, end+[.35,0,0], atol=1.e-6)

    def test_auto_steps_between_two_poses_change_speed_and_refresh_contacts(self):
        d = self.walking_editor()
        self.assertEqual(d.idx, 0)
        self.assertEqual(d.locomotion.currentData(), 'auto')
        self.assertEqual(d.follow()['gaits'], ['walk'])
        self.assertEqual(d.gait_status.text(), d.locomotion.itemText(d.locomotion.findData('walk')))
        walking = d.checked()
        for role in ('LeftFoot', 'RightFoot'):
            peak = max(d.follow()['keys'][role+'IK'], key=lambda row: row[2])
            self.assertGreater(peak[2], 1.)
            self.assertEqual(d.timeline.contact_plan[role][2][peak[0]], 0.)
            d.seek(peak[0])
            i = self.anchors['roles'][role]
            actual = d.view.pose[i] @ self.anchors['bind'][i]
            self.assertGreater(actual[1,3], self.anchors['bind'][i,1,3]+.005)
        d.seek(36)
        d.undo.click()
        self.assertIsNone(d.follow())
        self.assertFalse(d.gait_status.text())
        d.redo.click()
        self.assertEqual(d.profile, walking)
        d.axes[2].setValue(360.)
        self.assertEqual(d.follow()['gaits'], ['run'])
        self.assertEqual(d.gait_status.text(), d.locomotion.itemText(d.locomotion.findData('run')))
        d.undo.click()
        self.assertEqual(d.profile, walking)
        authored = deepcopy(d.layer)
        d.locomotion.setCurrentIndex(d.locomotion.findData('run'))
        running = d.checked()
        self.assertEqual(d.follow()['locomotion'], 'run')
        self.assertEqual(d.follow()['gaits'], ['run'])
        self.assertNotEqual(d.follow()['keys'], walking['layers'][1]['keys'])
        self.assertEqual(d.layer, authored)
        d.undo.click()
        self.assertEqual(d.profile, walking)
        self.assertEqual(d.locomotion.currentData(), 'auto')
        d.redo.click()
        self.assertEqual(d.profile, running)
        d.physics.click()
        self.assertFalse(d.locomotion.isEnabled())
        self.assertEqual(d.follow()['gaits'], [])
        d.physics.click()
        self.assertEqual(d.profile, running)
        d.neural.click()
        self.assertEqual(d.idx, 1)
        self.assertEqual(d.profile, running)
        self.assertEqual(self.editor(d.profile).locomotion.currentData(), 'run')
        np.testing.assert_array_equal(np.load(self.folder/'preview-frames.npy'), self.base)

    def test_legacy_transition_keeps_steps_off_until_selected_and_manual_tracks_survive(self):
        d = self.walking_editor()
        d.locomotion.setCurrentIndex(d.locomotion.findData('off'))
        self.assertFalse(d.follow()['gaits'])
        legacy = d.checked()
        for field in ('locomotion', 'gaits'):
            del legacy['layers'][1][field]
        reopened = self.editor(legacy)
        self.assertEqual(reopened.locomotion.currentData(), 'off')
        self.assertEqual(reopened.profile, legacy)
        with patch('mocap.keyframe_locomotion.apply') as apply:
            reopened.contacts_changed()
            self.assertEqual(reopened.follow()['keys'], legacy['layers'][1]['keys'])
            capture = self.editor(standalone=False)
            capture.key_pose()
            capture.seek(30)
            capture.select('Root')
            capture.changed(2, 100.)
            capture.generate()
            self.assertNotIn('locomotion', capture.layer)
            apply.assert_not_called()
        reopened.locomotion.setCurrentIndex(reopened.locomotion.findData('walk'))
        self.assertEqual(reopened.follow()['gaits'], ['walk'])
        reopened.choose(1)
        reopened.select('Root')
        reopened.changed(1, 5.)
        manual = deepcopy(reopened.layer)
        self.assertNotIn('follows_previous', manual)
        reopened.choose(0)
        reopened.contacts_changed()
        self.assertEqual(reopened.profile['layers'][1], manual)
        self.warning.assert_not_called()

    def test_steps_respect_pins_and_stop_swinging_the_hand_with_a_prop(self):
        from mocap import prop_ui
        d = self.walking_editor()
        walking = d.checked()
        d.set_contact('LeftFoot', 8, 20, 'pin')
        self.assertEqual(d.follow()['gaits'], [])
        self.assertFalse(d.gait_status.text())
        d.undo.click()
        self.assertEqual(d.profile, walking)
        self.assertIn('RightArm', d.follow()['keys'])
        prop_ui.apply(d, dict(kind='torch', diameter_mm=32., length_cm=65., spacing_cm=16.,
                              motion='follow', keys=[[0, 'right']], offset_cm=[0.]*3, angles=[0.]*3))
        self.assertEqual(d.follow()['gaits'], ['walk'])
        self.assertNotIn('RightArm', d.follow()['keys'])
        self.assertEqual(d.follow()['keys']['LeftArm'], walking['layers'][1]['keys']['LeftArm'])
        self.assertEqual(d.layer, walking['layers'][0])
        d.undo.click()
        self.assertEqual(d.profile, walking)
        d.redo.click()
        prop_ui.apply(d, None)
        self.assertEqual(d.profile, walking)
        self.warning.assert_not_called()

    def test_portable_save_load_and_reopen_use_detached_snapshots(self):
        d = self.editor()
        d.select('LeftArm')
        d.axes[2].setValue(30.)
        d.add()
        d.select('Root')
        d.axes[0].setValue(4.)
        path = self.folder/'Шаг.fusionkeys'
        with patch.object(QFileDialog, 'getSaveFileName', return_value=(str(path.with_suffix('')), '')):
            d.portable()
        self.warning.assert_not_called()
        self.assertFalse(d.dirty)
        frames, rate, profile = keyframe_ui.portable(path)
        self.assertEqual((frames, rate, profile), (40, 30., d.profile))
        d.axes[0].setValue(-10.)
        self.assertEqual(self.saved.call_args.args[0], profile)
        with patch.object(QFileDialog, 'getOpenFileName', return_value=(str(path), '')):
            keyframe_ui._new(self.owner, self.character, existing=True)
        job = self.owner.start_character_job.call_args.args[0]
        self.assertEqual((job['mode'], job['frames'], job['fps'], job['title']), ('keyframe_base', 40, 30., 'Шаг'))
        self.assertEqual(job['profile'], profile)
        reopened = self.editor(job['profile'])
        reopened.axes[2].setValue(25.)
        self.assertNotEqual(reopened.profile, profile)
        self.assertEqual(job['profile'], profile)

    def test_capture_save_replaces_loaded_profile_and_invalidates_render_cache(self):
        w = self.owner
        w.character_assets = {str(self.folder): {'asset': {}}}
        w.motion_view = Mock()
        renderer = Mock(frame_key='previous')
        w.motion_view.character_renderers = {'rig': renderer}
        def edit(dialog):
            dialog.select('RightArm')
            dialog.axes[0].setValue(-20.)
            self.assertTrue(dialog.save())
            dialog.axes[0].setValue(-45.)
        with patch.object(KeyframeEditor, 'exec', edit):
            keyframe_ui._edit(w, self.character, self.folder, 30.)
        self.warning.assert_not_called()
        anchors, profile = w.character_assets[str(self.folder)]['asset']['layers']
        self.assertEqual(profile, keyframe_ui.read_profile(self.folder, anchors))
        self.assertEqual(layers.value(profile['layers'][0], 'RightArm', 0), [-20., 0., 0.])
        self.assertIsNone(renderer.frame_key)
        w.motion_view.update.assert_called()

    def test_legacy_take_requests_anchors_and_unmapped_portable_joint_is_rejected(self):
        w = self.owner
        c = dict(self.character, animation='rig/motion')
        take = dict(folder='take-0', fps=25.)
        with patch.object(KeyframeEditor, 'exec') as show:
            incompatible = dict(name='Finger', mute=False, weight=1.,
                                keys={'LeftHandThumb1': [[0, 30, 0, 0]]})
            keyframe_ui._edit(w, c, self.folder, 25., initial=dict(version=1, layers=[incompatible]))
            self.warning.assert_called_once()
            show.assert_not_called()
            self.assertFalse((self.folder/'animation-layers.json').exists())
            (self.folder/'animation-anchors.json').unlink()
            keyframe_ui._capture(w, c, take)
            show.assert_not_called()
        job = w.start_character_job.call_args.args[0]
        self.assertEqual((job['mode'], job['id'], job['fps']), ('layer_anchors', 'rig', 25.))
        self.assertEqual(Path(job['folder']), self.folder)

    def test_invalid_portable_file_and_failed_save_do_not_start_exports(self):
        d = self.editor()
        d.axes[1].setValue(40.)
        path = self.folder/'invalid.fusionkeys'
        for fields in (dict(frames=1), dict(frames=7201), dict(fps=0), dict(fps=True), dict(version=3),
                       dict(version=True), dict(version=1.),
                       dict(profile={'version':1, 'layers':[d.layer, dict(d.layer, follows_previous=True),
                                                           dict(d.layer, follows_previous=True)]}),
                       dict(profile={'version': 1, 'layers': [dict(d.layer, keys={'Hips': [[40, 1, 2, 3]]})]})):
            data = dict(version=1, frames=40, fps=30., profile=d.profile)
            data.update(fields)
            path.write_text(json.dumps(data), encoding='utf8')
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                keyframe_ui.portable(path)
        self.saved.side_effect = OSError('Simulated write failure')
        with patch.object(QFileDialog, 'getSaveFileName') as prompt:
            d.export()
            prompt.assert_not_called()
        self.warning.assert_called_once()
        self.assertTrue(d.dirty)
        self.assertIsNone(d.export_path)
