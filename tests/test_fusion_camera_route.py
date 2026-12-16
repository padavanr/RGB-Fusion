"""Quick camera selection never overrides an explicit capture setting."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QDialog, QWidget

from mocap import fusion_camera, fusion_ui, fusion_worker


class CameraRoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.video = self.root / 'Проверка камеры.mp4'
        self.video.touch()

    def window(self, interval, project=None):
        w = QWidget()
        self.addCleanup(w.deleteLater)
        w.busy = w.contact_saving = False
        w.video_path, w.video_readable = self.video, True
        w.info = {'fps': 30}
        w.workspace_root, w.project = None, project
        w.processing_range = Mock(return_value=(0.5, 3.0))
        w._rife_source_fps = 30
        for key, value in (('model_choice', 'flowhmr'), ('motion_fps', 'default'), ('flow_sampling', interval)):
            combo = QComboBox(w)
            combo.addItem(str(value), value)
            setattr(w, key, combo)
        w.rife_interpolation = QCheckBox(w)
        w.track_face = QCheckBox(w)
        w.start_jobs, w.stop_playback = Mock(), Mock()
        return w

    def request(self, w, choice=None):
        def interact(dialog):
            _, camera, _ = dialog.findChildren(QComboBox)
            self.assertEqual([camera.itemData(i) for i in range(camera.count())], ['static', 'moving'])
            camera.setCurrentIndex(camera.findData(choice))
            return QDialog.Accepted
        with patch.object(fusion_camera, 'is_static_camera') as probe, patch.object(QDialog, 'exec', interact):
            fusion_ui.launch(w, quick=choice is None)
            probe.assert_not_called()
        args = w.start_jobs.call_args.args[0][0][1]
        self.assertEqual(args[2:5], ['0.5', '3.0', 'default'])
        self.assertEqual(json.loads(args[11]), {'mode':'auto'})
        return args[5]

    def test_quick_on_a_fresh_clip(self):
        self.assertEqual(self.request(self.window(0)), 'auto')
        self.assertEqual(self.request(self.window(-1)), 'static')
        self.assertEqual(self.request(self.window(5)), 'moving')

    def test_explicit_choice_after_quick_and_reopen(self):
        w = self.window(0)
        self.assertEqual(self.request(w), 'auto')
        self.assertEqual(self.request(w, 'moving'), 'moving')
        for interval, restored, wanted in ((0, 'moving', 'static'), (-1, 'static', 'moving')):
            reopened = self.window(interval, self.root)
            self.assertEqual(self.request(reopened), restored)
            self.assertEqual(self.request(reopened, wanted), wanted)
            self.assertEqual(reopened.flow_sampling.currentData(), interval)

    def test_worker_resolves_both_models_and_records_only_concrete_camera(self):
        for requested, detected, expected in (('static',False,'static'), ('moving',True,'moving'),
                                               ('auto',True,'static'), ('auto',False,'moving')):
            with self.subTest(camera=requested, static=detected):
                dest = self.root / (requested + '-' + expected)
                ex, flow = dest / 'ExMR', dest / 'RGB Fusion'
                with patch.object(fusion_camera,'is_static_camera',return_value=detected) as probe, \
                     patch('mocap.cli_workflows.missing_models',return_value=[]) as missing, \
                     patch('mocap.cli_workflows.run_jobs',side_effect=[ex,flow,flow]) as run, \
                     patch('mocap.rgb_fusion.stage_source'), patch.object(fusion_worker,'event'), \
                     patch.dict(os.environ, {'RGB_MOCAP_FLOW_INTERVAL':'5', 'RGB_MOCAP_EXMR_OPTIONS':'{}'}):
                    fusion_worker.run(self.video,dest,.5,3.,'default',requested,False)
                if requested == 'auto':
                    probe.assert_called_once_with(self.video,.5,3.)
                else:
                    probe.assert_not_called()
                self.assertEqual(run.call_count,3)
                for call in run.call_args_list:
                    env = call.args[2]
                    self.assertEqual(env['RGB_MOCAP_FLOW_INTERVAL'], '-1' if expected=='static' else '0')
                    self.assertIs(json.loads(env['RGB_MOCAP_EXMR_OPTIONS'])['static_camera'], expected=='static')
                self.assertEqual('flow_camera' in missing.call_args.args[0], expected=='moving')
                result = json.loads((dest/'fusion.json').read_text(encoding='utf-8'))
                self.assertEqual(result['camera'],expected)

    def test_invalid_args_and_precision_still_require_explicit_static(self):
        with patch.object(fusion_camera, 'is_static_camera') as probe:
            for camera in ('auto', 'moving', 'invalid'):
                with self.assertRaises(ValueError):
                    fusion_worker.run(self.video,self.root/'unused',0.,3.,'original',camera,False,
                                      depth={'mode':'precision'})
            probe.assert_not_called()
            self.assertFalse((self.root / 'unused').exists())
