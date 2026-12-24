"""RGB Fusion capture controls: lens parameters are opt-in, per-source, in oriented pixels."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from PySide6.QtWidgets import QApplication, QCheckBox, QDialog, QDoubleSpinBox, QPushButton
from mocap import fusion_lens_ui, fusion_ui, fusion_worker, language, manual_lens
from mocap.project_storage import manifest
import test_fusion_calibration_dialog as dialog_fixture

LENS = dict(width=320,height=180,f=217.5,cx=149.25,cy=93.5)


class LensRoute(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.video = self.root/'lens source.mp4'
        self.video.touch()

    def test_primary_dialog_roundtrip_both_languages(self):
        for lang in ('en','ru'):
            def interact(d):
                lensbutton = d.findChild(QPushButton, 'fusionLensButton')
                if lensbutton:
                    self.assertIn(lensbutton.text(), ('Auto','Авто'))
                    lensbutton.click()
                    self.assertIn('217.5',lensbutton.text())
                else:
                    self.assertEqual(d.windowTitle(), 'Lens calibration' if lang=='en' else 'Калибровка объектива')
                    d.findChild(QCheckBox,'lensManual').setChecked(True)
                    for key in ('f','cx','cy'):
                        d.findChild(QDoubleSpinBox,'lens_'+key).setValue(LENS[key])
                return QDialog.Accepted
            with patch.object(language, '_active_language', lang), patch.object(fusion_lens_ui,'displayed_size',return_value=(320,180)):
                w=dialog_fixture.FusionDialogTest._launch(self,-1,interact)
                args=w.start_jobs.call_args.args[0][0][1]
            self.assertEqual(args[-2], '--lens-json')
            self.assertEqual(json.loads(args[-1]),LENS)

    def test_saved_quick_run_and_cancel_reset(self):
        self.video.touch()
        state=dict(source=dict(path=str(self.video),bytes=0), manual_lens=LENS, width=320,height=180)
        (self.root/'project.json').write_text(json.dumps(state),encoding='utf8')
        self.assertEqual(fusion_lens_ui.saved_lens(self.root,self.video),LENS)
        other=self.root/'different.mp4';other.touch()
        self.assertIsNone(fusion_lens_ui.saved_lens(self.root,other))
        for cancel,want in ((True,LENS),(False,None)):
            def interact(d):
                b=d.findChild(QPushButton,'fusionLensButton')
                if b:
                    b.click()
                    return QDialog.Accepted
                d.findChild(QCheckBox,'lensManual').setChecked(False)
                return QDialog.Rejected if cancel else QDialog.Accepted
            with patch.object(fusion_lens_ui,'saved_lens',return_value=LENS), patch.object(fusion_lens_ui,'displayed_size',return_value=(320,180)):
                w=dialog_fixture.FusionDialogTest._launch(self,-1,interact)
                args=w.start_jobs.call_args.args[0][0][1]
                self.assertEqual(json.loads(args[-1]) if '--lens-json' in args else None,want)
                fresh=dialog_fixture.FusionDialogTest._launch(self,-1,lambda d: self.fail('unexpected dialog'),quick=True)
                self.assertEqual(json.loads(fresh.start_jobs.call_args.args[0][0][1][-1]), LENS)
        self.assertEqual(manifest(self.root)['manual_lens'],LENS)

    def test_rotation_and_anamorphic_footage(self):
        for stream,want in ((dict(width=320,height=180,side_data_list=[dict(rotation=-90)]),(180,320)),
                             (dict(width=320,height=180,tags={'rotate':'180'}),(320,180)),
                             (dict(width=320,height=180,sample_aspect_ratio='3:2'),None)):
            with patch('mocap.video._probe_header',return_value=(stream,{})):
                if want: self.assertEqual(fusion_lens_ui.displayed_size(self.video),want)
                else:
                    with self.assertRaises(ValueError):fusion_lens_ui.displayed_size(self.video)

    def test_worker_message_and_session_environment(self):
        for i,lens in enumerate((LENS,None,dict(LENS,cx=150))):
            dest=self.root/f'dest{i}'
            ex,flow=dest/'ExMR',dest/'RGB Fusion'
            with patch('mocap.cli_workflows.missing_models',return_value=[]), patch('mocap.cli_workflows.run_jobs',side_effect=[ex,flow,flow]) as run, patch('mocap.rgb_fusion.stage_source'),patch.object(fusion_worker,'event'),patch.dict(os.environ,{manual_lens.ENV:'"parent-value"'}):
                fusion_worker.run(self.video,dest,.1,3,'default','static',False,lens=lens)
            self.assertEqual(json.loads((dest/'fusion.json').read_text('utf8')).get(manual_lens.KEY),lens)
            for call in run.call_args_list:
                self.assertEqual(json.loads(call.args[2][manual_lens.ENV]),lens)
        with self.assertRaises(ValueError):
            fusion_worker.run(self.video,self.root/'bad',.1,3,'default','static',False,lens=dict(LENS,f=True))
        self.assertFalse((self.root/'bad').exists())

    def test_calibration_scaling_and_validation(self):
        import numpy as np
        M=manual_lens.matrix(LENS,160,90)
        np.testing.assert_array_equal(M,np.array([[108.75,0,74.625],[0,108.75,46.75],[0,0,1.]],np.float32))
        for key,bad in (('width',False),('height',12.1),('f',float('nan')),('f',-1),('cx','13'),('cy',700)):
            with self.assertRaises(ValueError):manual_lens.matrix(dict(LENS,**{key:bad}),320,180)
        with self.assertRaises(ValueError):manual_lens.matrix(LENS,180,320)
