"""Main-window entry points for the non-destructive animation editor."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PySide6.QtWidgets import QApplication,QPushButton,QWidget
from mocap import keyframe_ui as ui

app=QApplication.instance() or QApplication([])

class CaptureEntry(unittest.TestCase):
    def setUp(self):
        root=tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root=Path(root.name)
        self.owner=QWidget()
        self.addCleanup(self.owner.deleteLater)
        self.button=QPushButton(self.owner)
        self.character=dict(id='main',name='Manny',kind='mixamo',animation='main/motion',
                       takes=[dict(folder='take-0',start=0.,frames=30,fps=30.)])
        self.window=SimpleNamespace(busy=False,contact_saving=False,mamma_pending=False,experimental_postprocessing=True,
                    selected_character=lambda:self.character,characters=[self.character],
                    character_root=self.root,character_path=lambda r:(self.root/r).resolve(),
                    fusion_keyframes=self.button,motion_view=SimpleNamespace(scene_time=0.),
                    stop_playback=Mock(),start_character_job=Mock())
    def make_take(self,i):
        p=self.window.character_path(f'main/motion/take-{i}')
        p.mkdir(parents=True,exist_ok=True)
        (p/'animation-anchors.json').touch()
        return p

    def test_selected_transfer_opens_its_take_not_first_actor(self):
        self.window.characters.insert(0,dict(self.character,id='other',animation='other/motion'))
        dest=self.make_take(0)
        with patch.object(ui,'_edit') as edit:
            ui.open_capture(self.window)
        edit.assert_called_once_with(self.window,self.character,dest,30.)
        self.window.stop_playback.assert_called_once()
        self.window.start_character_job.assert_not_called()

    def test_multiple_takes_require_a_selection(self):
        extra=dict(folder='take-1',start=1.,frames=60,fps=30.)
        self.character['takes'].append(extra)
        self.window.motion_view.scene_time=1.5
        dest=self.make_take(1)
        class Action:
            checked=False
            def setCheckable(self,checkable):
                self.checkable=checkable
            def setChecked(self,checked):
                self.checked=checked
        test=self
        class Menu:
            def __init__(self,parent):
                self.actions=[]
            def addAction(self,label):
                action=Action()
                self.actions.append(action)
                return action
            def exec(self,*_):
                test.assertEqual(len(self.actions),2)
                test.assertTrue(self.actions[1].checked)
                return self.actions[1]
            def deleteLater(self):
                pass
        w=self.window
        with patch.object(ui,'QMenu',Menu),patch.object(ui,'_edit') as edit:
            ui.open_capture(w)
        edit.assert_called_once_with(w,self.character,dest,30.)

    def test_unavailable_stale_or_busy_takes_do_not_open(self):
        self.character['needs_retarget']=True
        self.assertEqual(ui.capture_options(self.window),[])
        with patch.object(ui,'_edit') as edit:
            ui.open_capture(self.window)
            self.character['needs_retarget']=False
            self.window.busy=True
            ui.open_capture(self.window)
        edit.assert_not_called()
        self.window.start_character_job.assert_not_called()

    def test_legacy_rebuild_returns_to_keyframe_editor_only_for_same_take(self):
        w=self.window
        ui.open_capture(w)
        job=w.start_character_job.call_args.args[0]
        self.assertEqual((job['mode'],job['editor']),('layer_anchors','keyframes'))
        with patch.object(ui.QTimer,'singleShot',side_effect=lambda _,run:run()),patch.object(ui,'_edit') as edit:
            ui.ready(w,job)
            edit.assert_called_once_with(w,self.character,Path(job['folder']),30.)
            self.character['animation']='main/fresh-transfer'
            edit.reset_mock()
            ui.ready(w,job)
            edit.assert_not_called()
