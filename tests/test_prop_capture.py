"""A captured prop remains editable without loading the pose editor."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from PySide6.QtCore import QPoint
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QFileDialog, QMenu, QMessageBox, QPushButton, QVBoxLayout, QWidget

from mocap import fusion_ui, prop_capture, prop_ui
from mocap.character_export_dialog import CharacterExportDialog
from mocap.character_ui import CharacterWorkspace
if __package__:
    from .test_full_body_ik import _rig
else:
    from test_full_body_ik import _rig


class PropCaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.folder = root/'clip'/'take-0'
        self.folder.mkdir(parents=True)
        self.source = root/'source'
        self.source.mkdir()
        (self.source/'input.mp4').touch()
        a = _rig()
        anchors = dict(a,version=1,frames=60,bind=a['bind'].tolist())
        (self.folder/'animation-anchors.json').write_text(json.dumps(anchors),'utf8')
        self.layer = dict(name='Original',mute=False,weight=.65,keys={'LeftArm':[[5,12,3,4]]})
        self.path = self.folder/'animation-layers.json'
        self.path.write_text(json.dumps(dict(version=1,layers=[self.layer])),'utf8')
        self.take = dict(folder='take-0',start=2.,frames=60,fps=30.,source=str(self.source))
        self.c = dict(id='1',kind='mixamo',name='Test',asset='asset',animation='clip',takes=[self.take])
        self.prop = dict(kind='sword',diameter_mm=32.,length_cm=120.,spacing_cm=16.,motion='follow',
                         keys=[[0,'right']],offset_cm=[0.]*3,angles=[0.]*3)
        w = self.w = QWidget()
        w.experimental_postprocessing = True
        self.addCleanup(w.deleteLater)
        w.busy = w.contact_saving = False
        w.character_path = lambda path: root/path
        w.motion_view = SimpleNamespace(scene_time=2.5,character_renderers={},update=Mock())
        w.character_assets = {str(self.folder):{'asset':{}}}
        w.people_state = {'people':[{}]}
        w.characters = [self.c]
        w.selected_character = lambda: self.c
        w.character_sources = lambda: [dict(name='Actor',takes=[dict(project=str(self.source))])]
        w.stop_playback = Mock()
        w.start_character_job = Mock()

    def test_d_switch_and_hold_on_either_wrist_preserve_lead_and_pivot(self):
        import numpy as np
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from mocap.prop_position import Position
        from mocap.retarget import prop_motion as motion

        rig = _rig()
        np.save(self.folder/'preview-frames.npy',np.tile(np.eye(4,dtype=np.float32),
                                                       (60,len(rig['names'])+1,1,1)))
        np.savez(self.folder/'preview.npz',vertices=np.empty((0,3)))
        editor = prop_capture.Capture(self.w,self.c,self.take,self.folder)
        prop = dict(self.prop,kind='rifle',length_cm=96.,spacing_cm=26.,motion='guard',
                    keys=[[0,'both_right'],[30,'right']])
        box = Position(editor,editor,prop)
        self.addCleanup(box.release)
        self.addCleanup(box.deleteLater)
        self.assertTrue(box.ok.isEnabled(),box.status.text())
        QTest.keyClick(box,Qt.Key_D)
        self.assertTrue(box.linked.isChecked())
        box.editing.click()
        self.assertEqual(box.which.currentIndex(),2)
        for j in (2,1):
            box.which.setCurrentIndex(j)
            QTest.keyClick(box.which,Qt.Key_D,Qt.ControlModifier)
            self.assertTrue(box.linked.isChecked())
            before = box.scene.placed[1].copy()
            box.drag((False,np.array([1.,0.,0.])))
            after = box.scene.placed[1].copy()
            self.assertAlmostEqual(np.linalg.norm((after-before)[:3,3]),.01,places=4)
            pivot = box.scene.markers[j].copy()
            box.drag((True,np.array([10.,-5.,0.])))
            np.testing.assert_allclose(pivot,box.scene.markers[j],atol=.0002)
            QTest.keyClick(box.fields['angles'][0],Qt.Key_D)
            self.assertFalse(box.linked.isChecked())
            pivot = box.scene.markers[j].copy()
            item = box.scene.placed[1].copy()
            box.drag((False,np.array([0.,-1.,0.])))
            np.testing.assert_allclose(item,box.scene.placed[1],atol=1.e-6)
            self.assertAlmostEqual(np.linalg.norm(box.scene.markers[j]-pivot),.01,places=4)
            QTest.keyPress(box.scene,Qt.Key_D)
            self.assertTrue(box.linked.isChecked())
            box.drag((False,np.array([.5,0.,0.])))
            QTest.keyRelease(box.scene,Qt.Key_D)
            self.assertFalse(box.linked.isChecked())
            with patch('mocap.prop_position.time.monotonic',return_value=1.):
                QTest.keyPress(box,Qt.Key_D)
            with patch('mocap.prop_position.time.monotonic',return_value=2.):
                QTest.keyRelease(box,Qt.Key_D)
            self.assertFalse(box.linked.isChecked())
            box.linked.click()
            self.assertEqual(box.prop['keys'],prop['keys'])
        box.slider.setValue(49)
        frozen = box.scene.placed[1].copy()
        box.drag((False,np.array([1.,0.,0.])))
        np.testing.assert_allclose(frozen,box.scene.placed[1])
        self.assertEqual(motion.mode(box.prop,48),'right')
        self.assertNotIn('prop',editor.profile)
        box.commit()
        self.assertIn('carry',json.loads(self.path.read_text('utf8'))['prop'])

    def test_rotation_ring_one_undo_per_gesture_and_cancel(self):
        import numpy as np
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from mocap.prop_position import Position

        np.save(self.folder/'preview-frames.npy',np.tile(np.eye(4,dtype=np.float32),
                                                       (60,len(_rig()['names'])+1,1,1)))
        np.savez(self.folder/'preview.npz',vertices=np.empty((0,3)))
        editor = prop_capture.Capture(self.w,self.c,self.take,self.folder)
        box = Position(editor,editor,self.prop)
        self.addCleanup(box.release)
        self.addCleanup(box.deleteLater)
        scene = box.scene
        scene.resize(720,520)
        QTest.keyClick(scene,Qt.Key_E)
        self.assertEqual(scene.tool,'rotate')
        self.assertEqual(box.which.currentIndex(),2)
        scene.hands()
        pivot = scene.markers[2].copy()
        before = box.prop
        ring = scene.handles().lines[3][0]
        start,mid,end = [QPoint(*np.rint(ring[i]).astype(int).tolist()) for i in (0,5,10)]
        for cancel in (True,False):
            QTest.mousePress(scene,Qt.LeftButton,Qt.NoModifier,start)
            self.assertEqual(scene.gizmo.axis,3)
            QTest.mouseMove(scene,mid)
            QTest.mouseMove(scene,end)
            rotated = box.prop
            self.assertNotEqual(before,rotated)
            np.testing.assert_allclose(scene.markers[2],pivot,atol=.0002)
            if cancel:
                QTest.keyClick(scene,Qt.Key_Escape)
            QTest.mouseRelease(scene,Qt.LeftButton,Qt.NoModifier,end)
            if cancel:
                self.assertEqual(box.prop,before)
                self.assertFalse(box.undo.isEnabled())
        QTest.keyClick(scene,Qt.Key_Z,Qt.ControlModifier)
        self.assertEqual(box.prop,before)
        self.assertFalse(box.undo.isEnabled())
        QTest.keyClick(scene,Qt.Key_Y,Qt.ControlModifier)
        self.assertEqual(box.prop,rotated)
        self.assertNotIn('prop',editor.profile)

    def test_new_and_legacy_grip_profiles_are_distinct(self):
        from mocap.retarget import prop_motion

        old = dict(self.prop,grip_solver=2)
        for saved in (self.prop,old):
            original = saved.copy()
            self.assertEqual(prop_motion.validate(saved,60),original)
            self.assertEqual(prop_ui.upgrade(saved),original)
        current = dict(self.prop,grip_solver=3)
        self.assertIs(prop_motion.validate(current,60),current)
        for invalid in [True,3.,0,4,'3']:
            with self.subTest(value=invalid),self.assertRaises(ValueError):
                prop_motion.validate(dict(self.prop,grip_solver=invalid),60)

    def test_props_do_not_open_the_separate_animation_editor(self):
        w = self.w
        menu = QMenu(w)
        w.open_actions = [menu.addAction('New'),menu.addAction('Open')]
        w.find_people = w.choose_video = lambda: None
        w.run_button = QPushButton()
        w.mannequin_menu = QMenu(w)
        w.export_group_action = QAction('Export',w)
        class CaptureMenu(QMenu):
            def exec(self, position):
                next(a for a in self.actions() if a.text()==w.fusion_props.text()).trigger()
        with patch.dict(sys.modules,{'mocap.keyframe_editor':None}), \
                patch('mocap.keyframe_ui.open_capture') as keyframes, \
                patch.object(QMessageBox,'warning') as warn, patch.object(prop_ui,'edit') as edit:
            fusion_ui.build_sidebar(w,QVBoxLayout(w),menu)
            w.fusion_props.click()
            with patch('mocap.character_ui.QMenu',CaptureMenu):
                CharacterWorkspace.character_menu(w,'character:1',QPoint())
            warn.assert_not_called()
            keyframes.assert_not_called()
            w.fusion_keyframes.click()
            keyframes.assert_called_once_with(w)
            self.assertEqual(edit.call_count,2)
            editor = edit.call_args.args[0]
            self.assertEqual(editor.frame,15)
            self.assertEqual(editor.asset,w.character_path('asset'))
            self.assertEqual(editor.folder,self.folder)
            self.assertEqual(editor.prop_source,self.source.resolve())
            self.assertTrue(editor.prop_multi)
            self.assertFalse(editor.isVisible())

    def test_empty_take_only_changes_on_explicit_import(self):
        capture = prop_capture.Capture(self.w,self.c,self.take,self.folder)
        with patch('mocap.prop_position.Position') as position, patch('mocap.prop_auto.analyse') as detect:
            prop_ui.edit(capture)
            position.assert_called_once_with(capture,capture,None)
            detect.assert_not_called()
        prop_ui.apply(capture,self.prop)
        prop_ui.apply(capture,None)
        reopened = prop_capture.Capture(self.w,self.c,self.take,self.folder)
        self.assertNotIn('prop',reopened.profile)
        prop_ui.apply(reopened,self.prop)
        self.assertNotIn('prop_removed',reopened.profile)

    def test_foreign_source_and_atomic_update(self):
        w = self.w
        w.character_sources = lambda: []
        capture = prop_capture.Capture(w,self.c,self.take,self.folder)
        self.assertIsNone(capture.prop_source)
        prop_ui.apply(capture,self.prop)
        saved = json.loads(self.path.read_text('utf8'))
        self.assertEqual(saved['layers'],[self.layer])
        self.assertEqual(saved['prop'],self.prop)
        self.assertEqual(w.character_assets[str(self.folder)]['asset']['layers'][1],saved)
        w.motion_view.update.assert_called_once()
        with patch.object(prop_capture,'atomic_json',side_effect=OSError),self.assertRaises(OSError):
            prop_ui.apply(capture,None)
        self.assertEqual(capture.profile,saved)
        self.assertEqual(json.loads(self.path.read_text('utf8')),saved)

    def test_legacy_take_requests_anchors_then_reopens_on_same_take(self):
        with patch.object(Path,'is_file',return_value=False):
            prop_capture.open_props(self.w)
        job = self.w.start_character_job.call_args.args[0]
        self.assertEqual(job['mode'],'layer_anchors')
        with patch.object(prop_ui,'edit') as edit, patch.object(QMessageBox,'warning') as warn:
            prop_capture.ready(self.w,job)
            self.app.processEvents()
            warn.assert_not_called()
            self.assertEqual(edit.call_args.args[0].folder,self.folder)

    def test_quick_export_prompts_for_joint_even_without_mesh(self):
        def accept(dialog):
            self.assertFalse(dialog.prop_joint.isHidden())
            self.assertNotIn('prop_joint',dialog.options())
            dialog.mesh.setChecked(False)
            dialog.prop_joint.setChecked(True)
            return 1
        with patch('mocap.character_export_dialog.saved',return_value={}), \
                patch.object(QFileDialog,'getSaveFileName',return_value=('test.fbx','')):
            with patch.object(CharacterExportDialog,'exec') as show:
                CharacterWorkspace.export_character(self.w,self.c,quick=True)
                show.assert_not_called()
            self.assertNotIn('prop_joint',self.w.start_character_job.call_args.args[0])
            self.path.write_text(json.dumps(dict(version=1,layers=[],prop=self.prop)),'utf8')
            with patch.object(CharacterExportDialog,'exec',accept):
                CharacterWorkspace.export_character(self.w,self.c,quick=True)
        job = self.w.start_character_job.call_args.args[0]
        self.assertTrue(job['prop_joint'])
        self.assertFalse(job['include_mesh'])
