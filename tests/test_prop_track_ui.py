"""Offscreen interaction with the actual prepared-video prop dialogs and worker."""

from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox, QWidget

from mocap import keyframe_ui
from mocap.keyframe_editor import KeyframeEditor
from mocap.prop_track_ui import TrackDialog
from mocap.retarget import animation_layers as layers
from mocap.retarget.layer_profile import read_profile

if __package__:
    from .test_full_body_ik import _rig
else:
    from test_full_body_ik import _rig

APP = QApplication.instance() or QApplication([])


def _click(dialog, x, y, button=Qt.LeftButton):
    rect = dialog.canvas.image_rect()
    pos = QPoint(round(rect.x()+x*rect.width()), round(rect.y()+y*rect.height()))
    QTest.mouseClick(dialog.canvas, button, Qt.NoModifier, pos)


class PropTrackUiTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name)
        self.n = 12
        writer = cv2.VideoWriter(str(self.source/'input.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 30, (240, 128))
        self.assertTrue(writer.isOpened())
        try:
            for f in range(self.n):
                image = np.full((128, 240, 3), 34, np.uint8)
                cv2.line(image, (48+f, 64), (168+f, 64), (230, 230, 230), 6)
                for x in (53, 65, 110, 150):
                    cv2.circle(image, (x+f, 64), 3, (20, 20, 20), -1)
                writer.write(image)
        finally:
            writer.release()
        self.owner = QWidget()
        self.addCleanup(self.owner.deleteLater)

    def _dialog(self, prop=None):
        d = TrackDialog(self.owner, self.source, self.n, 4, prop or dict(kind='rifle'))
        self.addCleanup(d.deleteLater)
        self.addCleanup(d.release)
        self.addCleanup(d.hide)
        d.show()
        APP.processEvents()
        return d

    def _pair(self, d):
        _click(d, (48+d.frame)/240, .5)
        _click(d, (168+d.frame)/240, .5)

    def _finish_worker(self, d):
        self.assertIsNotNone(d.worker)
        self.assertTrue(d.worker.wait(8000))
        APP.processEvents()
        self.assertIsNone(d.worker)

    def test_select_correct_erase_and_recalculate_on_another_frame(self):
        d = self._dialog()
        self.assertEqual((d.slider.value(), d.counter.value()), (5, 5))
        self.assertFalse(d.apply.isEnabled() or d.recalc.isEnabled())
        _click(d, .2, .5)
        _click(d, .205, .5)
        self.assertFalse(d.marks)
        self.assertEqual(len(d.canvas.line), 1)
        _click(d, .2, .5, Qt.RightButton)
        self.assertIsNone(d.pending)
        self._pair(d)
        np.testing.assert_allclose(d.marks[4], [52/240, .5, 172/240, .5], atol=.002)
        self.assertTrue(d.recalc.isEnabled())
        d.recalc.click()
        self.assertFalse(d.erase.isEnabled() or d.apply.isEnabled() or d.canvas.isEnabled())
        self._finish_worker(d)
        self.assertTrue(d.apply.isEnabled(), d.status.text())
        self.assertEqual(d.coverage(), self.n)
        d.counter.setValue(9)
        self.assertEqual(d.frame, 8)
        self.assertEqual(len(d.canvas.line), 2)
        _click(d, .27, .47)
        d.slider.setValue(10)
        self.assertIsNone(d.pending)
        self.assertTrue(d.apply.isEnabled())
        self._pair(d)
        self.assertFalse(d.apply.isEnabled())
        self.assertEqual(sorted(d.marks), [4, 9])
        _click(d, .25, .48)
        _click(d, .72, .48)
        np.testing.assert_allclose(d.marks[9], [.25, .48, .72, .48], atol=.002)
        d.erase.click()
        self.assertEqual(list(d.marks), [4])
        self._pair(d)
        d.recalc.click()
        self._finish_worker(d)
        self.assertEqual([m[0] for m in d.result_track['marks']], [4, 9])
        d.apply.click()
        self.assertEqual(d.result(), QDialog.Accepted)

    def test_cancel_during_tracking_rejects_dialog_without_committing(self):
        d = self._dialog()
        self._pair(d)
        entered, resume = Event(), Event()

        def wait_for_cancel(video, frames, marks, progress):
            entered.set()
            resume.wait(3)
            progress(1, frames)

        with patch('mocap.prop_tracking.track', wait_for_cancel):
            d.recalc.click()
            try:
                self.assertTrue(entered.wait(3))
                d.cancel.click()
            finally:
                resume.set()
            self._finish_worker(d)
        self.assertFalse(d.isVisible())
        self.assertEqual(d.result(), QDialog.Rejected)
        self.assertIsNone(d.result_track)

    def test_cancel_after_final_update_before_queued_result_discards_it(self):
        d = self._dialog()
        self._pair(d)
        d.recalc.click()
        self.assertTrue(d.worker.wait(8000))
        # The calculation finished, but Qt has not delivered finished() yet.
        d.cancel.click()
        APP.processEvents()
        self.assertFalse(d.isVisible())
        self.assertEqual(d.result(), QDialog.Rejected)
        self.assertIsNone(d.result_track)

    def test_failed_track_can_be_retried_with_same_selection(self):
        d = self._dialog()
        self._pair(d)
        selection = deepcopy(d.marks)
        with patch('mocap.prop_tracking.track', side_effect=ValueError('bad video')):
            d.recalc.click()
            self._finish_worker(d)
        self.assertIn('bad video', d.status.text())
        self.assertTrue(d.canvas.isEnabled() and d.recalc.isEnabled())
        self.assertFalse(d.apply.isEnabled())
        self.assertEqual(d.marks, selection)
        d.recalc.click()
        self._finish_worker(d)
        self.assertTrue(d.apply.isEnabled())

    def test_video_review_and_cancel_preserve_original_track(self):
        d = self._dialog()
        self._pair(d)
        d.recalc.click()
        self._finish_worker(d)
        data = dict(kind='rifle', track=d.result_track, motion='video')
        saved = deepcopy(data)
        review = self._dialog(data)
        self.assertTrue(review.apply.isEnabled())
        review.erase.click()
        self.assertFalse(review.apply.isEnabled())
        review.cancel.click()
        self.assertEqual(data, saved)

    def test_without_video_and_standalone(self):
        with self.assertRaises(ValueError):
            TrackDialog(self.owner, self.source, self.n-1, 0, dict(kind='sword'))
        (self.source/'input.mp4').unlink()
        with self.assertRaises(ValueError):
            TrackDialog(self.owner, self.source, self.n, 0, dict(kind='sword'))

    def test_selected_actor_box_and_timing(self):
        np.savez(self.source/'tracking.npz',boxes=np.tile([24.,32.,216.,96.],(self.n,1)))
        self.owner.prop_multi = True
        self.owner.prop_actor = 'Person 2'
        self.owner.fps = 30.
        box = QWidget(self.owner)
        box.editor = self.owner
        d = TrackDialog(box,self.source,self.n,3,dict(kind='rifle'))
        self.addCleanup(d.deleteLater)
        self.addCleanup(d.release)
        np.testing.assert_allclose(d.canvas.actor_box,[.1,.25,.9,.75])
        self.owner.fps = 60.
        with self.assertRaises(ValueError):
            TrackDialog(box,self.source,self.n,3,dict(kind='rifle'))

    def test_apply_to_selected_take_undo_redo_and_reopen_profile(self):
        folder = self.source/'take-1'
        folder.mkdir()
        rig = _rig()
        payload = dict(version=1, names=rig['names'], roles=rig['roles'], parents=rig['parents'],
                       bind=rig['bind'].tolist(), frames=self.n)
        (folder/'animation-anchors.json').write_text(json.dumps(payload), encoding='utf8')
        np.save(folder/'preview-frames.npy', np.tile(np.eye(4, dtype='f'), (self.n, len(rig['names'])+1, 1, 1)))
        np.savez(folder/'preview.npz', vertices=np.array([[0, .5, 0], [.4, .5, 0], [0, 1.4, 0]], 'f'),
                 colors=np.ones((3, 3), 'f'), faces=np.array([[0, 1, 2]], np.uint32),
                 rows=np.array([[0, 1], [1, 1], [2, 1]], np.uint32), weights=np.ones((3, 2), 'f'))
        owner = self.owner
        owner.character_path = Mock(return_value=folder)
        owner.character_assets = {str(folder): {'asset': {}}}
        owner.motion_view = Mock(character_renderers={})
        owner.character_sources = Mock(return_value=[dict(name='Person 2',takes=[dict(project=str(self.source))])])
        character = dict(name='Actor', asset='rig', takes=[
            dict(folder='take-0', source=str(self.source/'other')), dict(folder=folder.name, source=str(self.source))])

        def mark(d):
            d.show()
            APP.processEvents()
            self._pair(d)
            d.recalc.click()
            self._finish_worker(d)
            d.apply.click()
            return d.result()

        def edit(editor):
            from mocap.prop_position import Position
            d = TrackDialog(editor,editor.prop_source,editor.n,0,dict(kind='rifle'))
            try:
                self.assertEqual(d.exec(),QDialog.Accepted)
                prop = dict(kind='rifle',track=d.result_track,motion='video',keys=[[0,'both_right']],
                            stance=False,length_cm=96.,diameter_mm=32.,spacing_cm=26.,
                            angles=[0.]*3,offset_cm=[0.]*3)
            finally:
                d.release()
                d.deleteLater()
            editor.folder = editor.asset = folder
            box = Position(editor,editor,prop)
            try:
                box.show()
                APP.processEvents()
                self.assertFalse(box.panel.isVisible())
                box.editing.click()
                self.assertTrue(box.panel.isVisible())
                box.change_grip(box.hands.findData('both_left'))
                self.assertNotIn('prop', editor.profile)
                box.ok.click()
                self.assertEqual(box.result(), QDialog.Accepted, box.status.text())
            finally:
                box.release()
                box.deleteLater()
            editor.undo.click()
            self.assertNotIn('prop', editor.profile)
            editor.redo.click()
            self.assertTrue(editor.save())
            return QDialog.Accepted

        with patch.object(KeyframeEditor, 'exec', edit), patch.object(TrackDialog, 'exec', mark), \
                patch.object(QMessageBox, 'warning') as warning:
            keyframe_ui._edit(owner, character, folder, 30.)
        self.assertFalse(warning.called, warning.call_args)
        data = read_profile(folder, layers.load_anchors(folder))
        self.assertEqual(owner.character_assets[str(folder)]['asset']['layers'][1], data)
        prop = data['prop']
        self.assertEqual(prop['keys'], [[0, 'both_left']])
        self.assertFalse(prop['stance'])
        self.assertNotIn('shoulder',prop)
        self.assertEqual(prop['motion'], 'video')
        self.assertEqual(prop['track']['marks'][0][0], 0)
        self.assertEqual(len(prop['track']['samples']), self.n)
        self.assertNotIn(str(self.source), str(prop))
