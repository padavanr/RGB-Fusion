"""Offscreen UX and real worker request for the saved GEM-X actor chooser."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, Mock

import numpy as np
from PySide6.QtWidgets import QApplication, QComboBox, QStackedWidget, QWidget, QLabel, QCheckBox

from mocap.gemx_options import options
from mocap.gemx_ui import GemXWorkspace
from mocap.gemx_selection_ui import saved_choices
from mocap.gemx_tracking import compatible_clip
from mocap.people_store import media_receipt
from mocap.storage import sha256

APP=QApplication.instance() or QApplication([])


class Harness(QWidget,GemXWorkspace):
    def __init__(self,root,video):
        super().__init__()
        self.busy=False
        self.contact_saving=False
        self.info={'fps':30.,'duration':1.}
        self.video_path=video
        self.workspace_root=root
        self.model_pages=QStackedWidget()
        self.status=QLabel()
        self.motion_correction=QCheckBox()
        self.start_jobs=Mock()
        self.show_gemx_start_error=Mock()
        self.open_model_manager=Mock()
        self.range=(0.,1.)
        self.build_gemx_settings()

    def selected_interpolation(self):return ''
    def ready_for_interpolation(self, _):return True
    def processing_range(self):return self.range
    def selected_correction_options(self):return {}


class GemXActorUI(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.video=self.root/'source.mp4'
        self.video.write_bytes(b'original')
        self.folder=self.root/'flowhmr/clips/scene'
        self.folder.mkdir(parents=True)
        (self.folder/'input.mp4').write_bytes(b'working clip')
        self.state=dict(pipeline={'model':'flowhmr'},fps=30,frames=30,start=0,end=1,
                        width=100,height=100,source_sha256=sha256(self.video))
        self.save_state()
        self.people=dict(version=1,method='SAM 3.1',fingerprint='a'*64,input=media_receipt(self.folder),
                         people=[dict(id=i,name=f'Actor {i}',color='#808080',preview=f'a{i}') for i in (1,2)])
        self.save_people()
        for i in (1,2):
            destination=self.folder/f'a{i}'
            destination.mkdir()
            np.savez_compressed(destination/'tracking.npz',
                boxes=np.tile([10.+30*i,10.,35.+30*i,80.],(30,1)).astype(np.float32),
                observed=np.ones(30,dtype=bool))
        self.ui=self.window()
        self.ref=dict(project='flowhmr/clips/scene',person=2,fingerprint='a'*64)

    def save_state(self):
        (self.folder/'project.json').write_text(json.dumps(self.state),encoding='utf-8')

    def save_people(self):
        (self.folder/'people.json').write_text(json.dumps(self.people),encoding='utf-8')

    def window(self):
        ui=Harness(self.root,self.video)
        self.addCleanup(ui.close)
        return ui

    def choose(self):
        choices=saved_choices(self.root,self.video,0.,1.,'')
        selected=next(label for label,ref in choices if ref['person']==2)
        with patch('mocap.gemx_ui.QInputDialog.getItem',return_value=(selected,True)):
            self.ui.choose_gemx_actor()
        self.assertEqual(self.ui.gemx_actor_mode.currentData(),'sam31')
        self.assertEqual(self.ui.gemx_options()['sam31'],self.ref)
        self.ui.show_gemx_start_error.assert_not_called()

    def run_ui(self, ui=None):
        ui=ui or self.ui
        with patch('mocap.gemx_ui.configuration'),patch('mocap.models.missing',return_value=[]), \
             patch('mocap.models.ready',return_value=True) as ready, \
             patch('mocap.offline_jobs.write_jobs',return_value=(None,['worker'])) as write:
            ui.run_gemx()
        return write, ready

    def test_select_and_send_exact_reference_then_restore(self):
        self.choose()
        write,ready=self.run_ui()
        request=write.call_args.args[1]
        self.assertEqual(request['sam31'],self.ref)
        self.assertEqual(request['gemx_options']['sam31'], self.ref)
        self.assertEqual(len(ready.call_args_list),8)
        self.assertNotIn('gemx_detector',[call.args[0].key for call in ready.call_args_list])
        self.ui.start_jobs.assert_called_once_with(['worker'])
        second=self.window()
        second.restore_gemx_options(request['gemx_options'])
        self.assertEqual(second.gemx_options(),request['gemx_options'])
        second_job,_=self.run_ui(second)
        self.assertEqual(second_job.call_args.args[1]['sam31'],self.ref)

    def test_default_auto_route_unmodified(self):
        write,_=self.run_ui()
        self.assertEqual(write.call_args.args[1]['gemx_options'],{'smoothing':'off'})
        self.assertNotIn('sam31',write.call_args.args[1])
        self.ui.start_jobs.assert_called_once_with(['worker'])
        self.choose()
        self.ui.gemx_actor_mode.setCurrentIndex(self.ui.gemx_actor_mode.findData('auto'))
        write,_=self.run_ui()
        self.assertNotIn('sam31',write.call_args.args[1])

    def test_stale_fingerprint_or_trim_never_dispatches(self):
        self.choose()
        self.people['fingerprint']='b'*64
        self.save_people()
        write,_=self.run_ui()
        write.assert_not_called()
        self.ui.start_jobs.assert_not_called()
        self.ui.show_gemx_start_error.assert_called_once()
        self.people['fingerprint']='a'*64
        self.save_people()
        self.ui.range=(0.,.9)
        write,_=self.run_ui()
        write.assert_not_called()

    def test_no_actor_and_bad_saved_value_do_not_dispatch(self):
        self.ui.gemx_actor_mode.setCurrentIndex(self.ui.gemx_actor_mode.findData('sam31'))
        write,_=self.run_ui()
        write.assert_not_called()
        self.ui.show_gemx_start_error.assert_called_once()
        bad=dict(self.ref,project='../outside')
        with self.assertRaises(ValueError):options({'sam31':bad})
        self.ui.restore_gemx_options({'sam31':bad})
        self.assertEqual(self.ui.gemx_actor_mode.currentData(),'sam31')
        write,_=self.run_ui()
        write.assert_not_called()
        self.ui.start_jobs.assert_not_called()

    def test_choices_are_restricted_to_valid_saved_clip(self):
        for start,end,interpolation in ((.1,1.,''),(0.,.9,''),(0.,1.,'rife')):
            self.assertEqual(saved_choices(self.root,self.video,start,end,interpolation),[])
        self.state['fps']=60; self.save_state()
        self.assertEqual(saved_choices(self.root,self.video,0.,1.,''),[])
        self.state['fps']=30; self.state['frames']=29; self.save_state()
        self.assertEqual(compatible_clip(self.state,0.,29/30,''),(29,100,100))
        self.state['frames']=30; self.save_state()
        self.people['method']='BoT-SORT'; self.save_people()
        self.assertEqual(saved_choices(self.root,self.video,0.,1.,''),[])
        self.people['method']='SAM 3.1'; self.save_people()
        self.video.write_bytes(b'other video')
        with patch('mocap.gemx_ui.QMessageBox.information') as dialog, \
             patch('mocap.gemx_ui.QInputDialog.getItem') as picker:
            self.ui.choose_gemx_actor()
        dialog.assert_called_once()
        picker.assert_not_called()
        self.assertEqual(self.ui.gemx_actor_mode.currentData(),'sam31')
        write,_=self.run_ui()
        write.assert_not_called()
        self.ui.start_jobs.assert_not_called()


if __name__=='__main__':unittest.main()
