"""Headless tests for Fusion 5 settings, including the native frame decoder."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QPushButton,
    QWidget,
)

from mocap import fusion_ui, language
from mocap.fusion_calibration_dialog import _CalibrationDialog, _FloorImage
from mocap.video import executable


def measurements():
    return {
        "height_m": 1.8,
        "distance_m": 3.5,
        "points": [[0.25, 0.75], [0.75, 0.85]],
        "time": 1.0,
        "width": 320,
        "height": 180,
    }


class FusionDialogTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.video = self.root / "Видео [тест].mp4"

    def test_letterbox_click_drag_reset(self):
        canvas = _FloorImage()
        canvas.frame = QImage(320, 180, QImage.Format_RGB32)
        canvas.resize(640, 480)
        QTest.mouseClick(canvas, Qt.LeftButton, pos=QPoint(160, 10))
        self.assertEqual(canvas.points, [])
        QTest.mouseClick(canvas, Qt.LeftButton, pos=QPoint(160, 330))
        QTest.mouseClick(canvas, Qt.LeftButton, pos=QPoint(480, 330))
        self.assertEqual(canvas.points, [[0.25, 0.75], [0.75, 0.75]])
        QTest.mousePress(canvas, Qt.LeftButton, pos=QPoint(480, 330))
        QTest.mouseMove(canvas, QPoint(448, 348))
        QTest.mouseRelease(canvas, Qt.LeftButton, pos=QPoint(448, 348))
        self.assertEqual(canvas.points[1], [0.7, 0.8])
        QTest.mouseClick(canvas, Qt.LeftButton, pos=QPoint(320, 240))
        self.assertEqual(canvas.points, [[0.5, 0.5]])
        canvas.clear()
        self.assertEqual(canvas.points, [])

    def test_video_frame_and_measurements(self):
        try:
            ffmpeg = executable("ffmpeg")
        except RuntimeError as error:
            self.skipTest(str(error))
        subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=red:s=320x180:r=5:d=2",
                "-vf",
                "drawbox=x=0:y=0:w=320:h=180:color=blue:t=fill:enable='gte(t,1)'",
                "-c:v",
                "libx264",
                str(self.video),
            ],
            check=True,
        )
        with patch.object(language, "_active_language", "ru"):
            dialog = _CalibrationDialog(None, self.video, 1.0, measurements())
            self.addCleanup(dialog.deleteLater)
            self.assertTrue(dialog.decoder.waitForFinished(7000))
            self.assertIn("Калибровка", dialog.windowTitle())
            self.assertGreater(dialog.image.frame.pixelColor(20, 20).blue(), 220)
            self.assertTrue(dialog.apply.isEnabled())
            self.assertEqual(dialog.calibration(), measurements())
            dialog.distance.setValue(0)
            self.assertFalse(dialog.apply.isEnabled())
            dialog.distance.setValue(3.5)
            dialog.stature.setValue(49)
            self.assertFalse(dialog.apply.isEnabled())
            dialog.stature.setValue(180)
            self.assertTrue(dialog.apply.isEnabled())
            dialog.reset.click()
            self.assertFalse(dialog.apply.isEnabled())
            dialog.image.points = [[0.2, 0.8], [0.201, 0.8]]
            dialog.image.changed.emit()
            self.assertFalse(dialog.apply.isEnabled())

    def test_saved_settings_belong_to_this_source_and_trim(self):
        self.video.touch()
        timing = {
            "source_sha256": "a" * 64,
            "width": 320,
            "height": 180,
            "start": 1.0,
            "end": 3.0,
            "fps": 30,
            "frames": 60,
        }
        source = {"path": str(self.video), "bytes": 0}
        (self.root / "project.json").write_text(
            json.dumps({**timing, "source": source}), encoding="utf-8"
        )
        depth = {**measurements(), "mode": "precision"}
        saved = {"fixed": True, "timing": timing, "depth": depth}
        path = self.root / "rgb_fusion.json"
        path.write_text(json.dumps(saved), encoding="utf-8")
        restore = fusion_ui._saved_precision
        self.assertEqual(restore(self.root, self.video, 1.0, 3.0), depth)
        self.assertIsNone(restore(self.root, self.video, 1.0, 2.0))
        self.assertIsNone(restore(self.root, self.video, 1.1, 3.0))
        other = self.root / "other.mp4"
        other.touch()
        self.assertIsNone(restore(self.root, other, 1.0, 3.0))
        saved["timing"]["source_sha256"] = "b" * 64
        path.write_text(json.dumps(saved), encoding="utf-8")
        self.assertIsNone(restore(self.root, self.video, 1.0, 3.0))

    def _launch(self, camera, interact, quick=False):
        self.video.touch()
        w = QWidget()
        self.addCleanup(w.deleteLater)
        w.busy = w.contact_saving = False
        w.video_path = self.video
        w.video_readable = True
        w.info = {"fps": 25}
        w.workspace_root = w.project = None
        w.processing_range = Mock(return_value=(1.0, 3.0))
        w._rife_source_fps = 25
        w.motion_fps = Mock()
        w.motion_fps.currentData.return_value = "original"
        w.model_choice = Mock()
        w.model_choice.currentData.return_value = "flowhmr"
        w.flow_sampling = Mock()
        w.flow_sampling.currentData.return_value = camera
        w.rife_interpolation = Mock()
        w.rife_interpolation.isChecked.return_value = False
        w.track_face = fusion_ui.QCheckBox(w)
        w.selected_face_options = Mock(return_value={'sensitive_detection': True})
        w.start_jobs = Mock()
        w.stop_playback = Mock()
        with patch.object(QDialog, "exec", interact):
            fusion_ui.launch(w, quick=quick)
        return w

    def test_default_run_queues_both_passes_without_a_dialog(self):
        w = self._launch(-1, lambda *_: self.fail("Unexpected settings"), quick=True)
        job, args = w.start_jobs.call_args.args[0][0]
        self.assertEqual(job, "rgb_fusion")
        self.assertEqual(args[4:11], ["default", "static", "0", "100", "100", "100", "100"])
        self.assertEqual(json.loads(args[11]), {"mode": "auto"})

    def test_camera_switch_and_auto_payload(self):
        def interact(dialog):
            self.assertIn("RGB Fusion", dialog.windowTitle())
            _, camera, mode = dialog.findChildren(QComboBox)
            self.assertEqual(mode.currentData(), "auto")
            self.assertFalse(mode.model().item(1).isEnabled())
            camera.setCurrentIndex(0)
            self.assertTrue(mode.model().item(1).isEnabled())
            mode.setCurrentIndex(1)
            camera.setCurrentIndex(1)
            self.assertEqual(mode.currentData(), "auto")
            return QDialog.Accepted

        w = self._launch(0, interact)
        job, args = w.start_jobs.call_args.args[0][0]
        self.assertEqual(job, "rgb_fusion")
        self.assertEqual(
            args[4:11], ["original", "moving", "0", "100", "100", "100", "100"]
        )
        self.assertEqual(json.loads(args[11]), {"mode": "auto"})

    def test_advanced_face_options_belong_to_new_take(self):
        def interact(dialog):
            capture = dialog.findChild(fusion_ui.QCheckBox, 'fusionCaptureFace')
            self.assertFalse(capture.isChecked())
            capture.setChecked(True)
            return QDialog.Accepted

        w = self._launch(-1, interact)
        self.assertTrue(w._fusion_capture_face)
        self.assertEqual(w._fusion_face_options, {'sensitive_detection': True})
        self.assertFalse(w.track_face.isChecked())

    def test_precision_must_be_calibrated(self):
        def interact(dialog):
            _, _, mode = dialog.findChildren(QComboBox)
            mode.setCurrentIndex(1)
            run = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok)
            self.assertFalse(run.isEnabled())
            edit = next(
                b for b in dialog.findChildren(QPushButton) if b.text().endswith("…")
            )
            edit.click()
            self.assertFalse(run.isEnabled())
            edit.click()
            self.assertTrue(run.isEnabled())
            return QDialog.Accepted

        with patch.object(fusion_ui, "calibrate", side_effect=[None, measurements()]):
            w = self._launch(-1, interact)
        args = w.start_jobs.call_args.args[0][0][1]
        self.assertEqual(args[5], "static")
        self.assertEqual(json.loads(args[11]), {**measurements(), "mode": "precision"})

    def test_cancel_does_not_queue_or_stop_playback(self):
        w = self._launch(-1, lambda dialog: QDialog.Rejected)
        w.start_jobs.assert_not_called()
        w.stop_playback.assert_not_called()
