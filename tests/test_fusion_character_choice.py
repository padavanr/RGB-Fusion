"""Fusion selection order and queue hand-off without inference or Blender."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from mocap import character_ui, mannequins, paths
from mocap.gui import MainWindow
from mocap.retarget import worker
from mocap.storage import atomic_json

APP = QApplication.instance() or QApplication([])


class CharacterChoiceTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        for module in (paths, character_ui):
            setting = patch.object(module, 'HOME', self.home)
            setting.start()
            self.addCleanup(setting.stop)
        self.root = self.home/'capture'/'RGB Fusion'
        self.video = self.home/'clip.mp4'
        self.w = w = MainWindow()
        self.addCleanup(self.close)
        w.video_view.open = Mock()
        w.request_character = Mock()
        w.character_output = Mock()
        w.start_character_job = Mock()
        w.character_sources = Mock(return_value=[])
        w.remember_workspace_model = Mock()

    def close(self):
        self.w.busy = False
        self.w.close()
        self.w.deleteLater()
        APP.processEvents()

    def finish_character(self, job, **result):
        if result:
            atomic_json(Path(job['output'])/'complete.json', dict(seconds=0, **result))
        w = self.w
        w.character_job = job
        w.character_cancelled = False
        w.character_process = Mock()
        w.start_character_job.reset_mock()
        w.character_finished(0)

    def finish_retarget(self, job):
        # The request carries source projects, whereas the real worker's
        # successful result carries completed take locations and timing.
        # Keep this synthetic completion consistent with worker.main.
        completed = [dict(folder=f'take-{i}', start=float(take.get('start', 0.)),
                          frames=2, fps=25., transform=take.get('transform'),
                          source=take['project'])
                     for i, take in enumerate(job['takes'])]
        self.finish_character(job, takes=completed, source_name='Boxer', result=job['result'])

    def import_character(self, preset=None):
        w = self.w
        if preset:
            with patch.object(mannequins, 'LIBRARY', self.home):
                (self.home/(preset+'.fbx')).touch()
                mannequins.apply(w, preset)
            job = w.start_character_job.call_args.args[0]
        else:
            job = dict(mode='import', file='Actor.fbx', id='custom', mapping={'Hips': 'hip'},
                       output=str(w.character_path('custom/asset')))
        self.finish_character(job, kind='mixamo')
        self.assertEqual(w.selected_character()['id'], job['id'])
        return job['id']

    def open_result(self, root):
        self.w.workspace_root = root
        self.w.sync_characters()
        self.w.active_result = 'initial'
        self.w.character_sources.return_value = [dict(name='Boxer', takes=[dict(project=str(root/'take'))])]
        return True

    def finish_capture(self, *, face=False, failed=False, cancelled=False):
        w = self.w
        w._fusion_capture_face = face
        w.track_face_toggled = self.start_face
        w.load_project = Mock(side_effect=self.open_result)
        with patch.object(w, 'next_job'):
            w.start_jobs([('rgb_fusion', [str(self.video), str(self.root.parent)])])
        w.current_stage = 'rgb_fusion'
        w.jobs = []
        w._fusion_ready = self.root
        w.failed, w.cancelled = failed, cancelled
        w.next_job()

    def start_face(self, enabled):
        with patch.object(self.w, 'next_job'):
            self.w.start_jobs([('face_track', [])])
        self.w.current_stage = 'face_track'
        self.w.jobs = []

    def finish_adoption(self):
        job = self.w.start_character_job.call_args.args[0]
        self.assertEqual(job['mode'], 'adopt')
        request = self.home/'adopt.json'
        atomic_json(request, job)
        worker.main(['--request', str(request)])
        self.finish_character(job)

    def test_preset_first_retarget_and_reuse_without_old_binding(self):
        w = self.w
        self.assertFalse(w.fusion_character.isHidden())
        self.assertTrue(w.fusion_character.isEnabled())
        ident = self.import_character('manny')
        w.load_video(self.video)
        self.assertEqual(w.selected_character()['id'], ident)
        self.assertIn('Manny', w.fusion_character.text())
        self.finish_capture()
        self.finish_adoption()
        job = w.start_character_job.call_args.args[0]
        self.assertEqual((job['mode'], job['id'], job['source_name']), ('retarget', ident, 'Boxer'))
        self.finish_retarget(job)
        self.assertTrue(w.selected_character()['takes'])
        index = self.root/'characters/index.json'
        before = index.read_bytes()
        w.load_video(self.home/'other.mp4')
        self.finish_adoption()
        copy = w.selected_character()
        self.assertEqual(copy['preset'], 'manny')
        self.assertNotEqual(copy['id'], ident)
        self.assertNotIn('takes', copy)
        self.assertNotIn('animation', copy)
        self.assertEqual(index.read_bytes(), before)
        w.start_character_job.assert_not_called()

    def test_custom_character_after_video_waits_for_face_and_wins_over_first_row(self):
        w = self.w
        w.load_video(self.video)
        self.assertIn(w.easy_action, w.fusion_character.menu().actions())
        self.assertTrue(w.easy_action.isEnabled())
        self.assertTrue(w.fusion_character.isEnabled())
        self.import_character('quinn')
        ident = self.import_character()
        self.finish_capture(face=True)
        self.finish_adoption()
        w.start_character_job.assert_not_called()
        self.assertEqual(w.current_stage, 'face_track')
        w.next_job()
        job = w.start_character_job.call_args.args[0]
        self.assertEqual((job['mode'], job['id']), ('retarget', ident))
        self.finish_retarget(job)
        self.assertEqual(w.selected_character()['id'], ident)
        self.assertNotIn('takes', w.characters[0])
        self.assertTrue(w.export_action.isEnabled())

    def test_incomplete_retarget_completion_does_not_replace_saved_index(self):
        w = self.w
        ident = self.import_character()
        self.finish_capture()
        self.finish_adoption()
        job = w.start_character_job.call_args.args[0]
        self.assertEqual(job['mode'], 'retarget')
        index = self.root/'characters/index.json'
        before = index.read_bytes()
        # A worker that sends its input request back instead of the completed
        # take receipt must not store unusable animation records.
        self.finish_character(job, takes=job['takes'], source_name='Boxer', result=job['result'])
        self.assertEqual(index.read_bytes(), before)
        self.assertNotIn('takes', next(c for c in w.characters if c['id']==ident))
        self.assertFalse(w.busy)
        self.assertIsNone(w.character_process)
        self.assertTrue(w.fusion_character.isEnabled())

    def test_face_failure_preserves_rig_for_manual_retarget(self):
        ident = self.import_character()
        self.finish_capture(face=True)
        self.finish_adoption()
        self.w.failed = True
        self.w.next_job()
        self.w.start_character_job.assert_not_called()
        self.assertIsNone(self.w._retarget_after_face)
        self.assertEqual(self.w.selected_character()['id'], ident)
        self.assertNotIn('takes', self.w.selected_character())
        self.assertTrue((self.root/'characters/index.json').is_file())

    def test_recalculate_current_video_reuses_only_selected_asset(self):
        w = self.w
        ident = self.import_character()
        self.finish_capture()
        self.finish_adoption()
        job = w.start_character_job.call_args.args[0]
        self.finish_retarget(job)
        previous = self.root/'characters/index.json'
        original = previous.read_bytes()
        self.root = self.home/'again'/'RGB Fusion'
        self.finish_capture()
        self.finish_adoption()
        next_job = w.start_character_job.call_args.args[0]
        self.assertNotEqual(next_job['id'], ident)
        self.assertEqual(next_job['mode'], 'retarget')
        self.assertEqual(next_job['takes'][0]['project'], str(self.root/'take'))
        self.assertEqual(previous.read_bytes(), original)

    def test_discovery_carries_the_character_but_does_not_animate_it(self):
        ident = self.import_character()
        w = self.w
        with patch.object(w, 'next_job'):
            w.start_jobs([('prepare', []), ('people', [])])
        self.open_result(self.home/'discovery')
        w.current_stage = 'people'
        w.jobs = []
        w.next_job()
        self.finish_adoption()
        self.assertEqual(w.selected_character()['id'], ident)
        w.start_character_job.assert_not_called()
        self.finish_capture()
        self.finish_adoption()
        self.assertEqual(w.start_character_job.call_args.args[0]['mode'], 'retarget')

    def test_cancel_or_failure_never_chains_another_stage(self):
        self.import_character()
        for flags in ({'cancelled': True}, {'failed': True}):
            self.finish_capture(**flags)
            self.w.load_project.assert_not_called()
            self.w.start_character_job.assert_not_called()
            self.assertIsNone(self.w._capture_characters)

    def test_original_mesh_cancels_the_choice(self):
        self.import_character()
        mannequins.focus_original(self.w)
        self.w.load_video(self.video)
        self.assertIsNone(self.w.selected_character())
        self.finish_capture()
        self.finish_adoption()
        self.w.start_character_job.assert_not_called()

    def test_late_tracking_event_preserves_selection_and_hidden_character_is_skipped(self):
        w = self.w
        ident = self.import_character()
        w._single_actor = dict(id=1, name='Person 1', checked=True, color='#ffffff')
        w.update_single_actor_row()
        self.assertEqual(w.selected_character()['id'], ident)
        w.people_list.currentItem().setCheckState(Qt.Unchecked)
        self.assertIsNone(w.capture_characters()['selected'])
        self.assertNotIn('Actor', w.fusion_character.text())

    def test_open_saved_project_does_not_import_or_replace_its_characters(self):
        self.import_character()
        selection = self.w.capture_characters()
        for data in ([], [dict(id='saved', name='Saved', kind='mixamo', asset='saved/asset')]):
            root = self.home/str(len(data))
            index = root/'characters/index.json'
            atomic_json(index, data)
            self.open_result(root)
            APP.processEvents()
            self.w.adopt_characters(selection, retarget=True)
            self.w.start_character_job.assert_not_called()
            self.assertEqual(json.loads(index.read_text(encoding='utf-8')), data)

    def test_ambiguous_or_missing_motion_does_not_choose_an_actor(self):
        ident = self.import_character()
        w = self.w
        w.active_result = 'initial'
        for count in (0, 2):
            w.character_sources.return_value = [dict(name='Actor', takes=[])]*count
            w.retarget_capture(ident)
        w.people_state = dict(people=[dict(checked=True), dict(checked=True)])
        try:
            w.character_sources.return_value = [dict(name='Actor', takes=[])]
            w.retarget_capture(ident)
        finally:
            w.people_state = None
        w.start_character_job.assert_not_called()

    def test_pending_shared_scene_must_match_the_active_load(self):
        w = self.w
        ident = self.import_character()
        w.active_result = 'initial'
        w._scene_key = ('group', 'initial')
        w.people_state = dict(people=[dict(checked=True), dict(checked=False)])
        w.character_sources.return_value = [dict(name='Checked', takes=[])]
        try:
            w.retarget_capture(ident)
            generation = w.scene_loader.generation
            self.assertEqual(w._character_for_scene, (generation, ident))
            w.people_scene_ready(generation-1, Mock())
            w.start_character_job.assert_not_called()
            with patch.object(w.motion_view, 'set_people_scene'), patch.object(w, 'sync_scene_visibility'), \
                    patch.object(w, 'restore_workspace_camera'), patch.object(w.camera_tools, 'sync'), \
                    patch.object(w, 'sync_object_readiness'):
                w.people_scene_ready(generation, Mock())
            self.assertIsNone(w._character_for_scene)
            self.assertEqual(w.start_character_job.call_args.args[0]['id'], ident)
        finally:
            w.people_state = None
            w.clear_people_scene()
