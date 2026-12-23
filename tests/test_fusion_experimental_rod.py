"""The original Rod tracker stays available without character grip processing."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np
from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QApplication, QMainWindow, QMenu

from mocap import rod_contact
from mocap.easy_dialog import EasyDialog
from mocap.object_tracking_ui import ObjectWorkspace
from mocap.object_tracking_worker import rod_pose
from mocap.object_tracks import identity_offset, track_folder
from mocap.retarget.easy import PROP_ROLES, ROLES

APP = QApplication.instance() or QApplication([])


class Window(ObjectWorkspace, QMainWindow):
    pass


class ExperimentalRodTest(unittest.TestCase):
    def setUp(self):
        self.w = w = Window()
        self.addCleanup(w.deleteLater)
        w.init_objects()
        w.experimental_postprocessing = w.busy = w.contact_saving = False
        self.row = dict(id=uuid4().hex, kind='Rod', start=0., fps=30., _stale=False,
                        offset=identity_offset(), camera_to_world=np.eye(4).tolist(), diameter_mm=32.)
        w._object_rows = [self.row]
        w.object_people = Mock(return_value=[(1, 'Actor')])
        self.n = 12
        self.track = dict(position=np.tile([0., 0., 2.], (self.n, 1)), size=np.array([.04, 1.12, .04]),
                          rotation=np.tile([0., 0., 0., 1.], (self.n, 1)), valid=np.ones(self.n, bool))
        w._object_tracks = w._object_display_tracks = {self.row['id']: self.track}

    def test_optional_mapping_rows_only_when_enabled(self):
        for active in (False, True):
            self.w.experimental_postprocessing = active
            dialog = EasyDialog({'Root': None}, [], self.w)
            self.addCleanup(dialog.deleteLater)
            expected = (*ROLES, *PROP_ROLES) if active else tuple(ROLES)
            self.assertEqual(dialog.table.rowCount(), len(expected))
            dialog.table.selectRow(len(ROLES)-1)
            dialog.assign('Root')
            self.assertEqual(dialog.table.currentRow(), len(ROLES) if active else len(ROLES)-1)
            self.assertEqual(dialog.chosen[ROLES[-1]], 'Root')

    def test_original_rod_menu_remains_and_no_grip_rebake_is_queued(self):
        menus = []

        class CaptureMenu(QMenu):
            def exec(self, position):
                menus.append([a.text() for a in self.actions() if not a.isSeparator()])

        with patch('mocap.object_tracking_ui.QMenu', CaptureMenu):
            for active in (False, True, False):
                self.w.experimental_postprocessing = active
                self.w.object_menu('object:'+self.row['id'], QPoint())
        self.assertIn('Fit Rod to Hand', menus[0])
        self.assertIn('Export Object FBX…', menus[0])
        self.assertEqual(menus[0], menus[2])
        self.assertEqual(len(menus[1]), len(menus[0])+3)
        with patch('mocap.handle_grip.assign') as assign:
            self.w.refresh_grips()
            assign.assert_not_called()

    def test_toggle_invalidates_auto_contacts_and_preserves_saved_overrides(self):
        w, row = self.w, self.row
        home = TemporaryDirectory()
        self.addCleanup(home.cleanup)
        w.project, w.active_result, w.source_offset = Path(home.name), 'initial', 0.
        w.scene_data = w.people_root = None
        w.object_root = Mock(return_value=w.project)
        w.object_alignment = Mock(return_value=None)
        w.object_camera = Mock(return_value={'cameras': [{'K': [[100.,0.,50.],[0.,100.,50.],[0.,0.,1.]]}]})
        w.motion_view = Mock()
        w.object_hands = Mock(return_value=np.tile([[0.,-.25,2.],[0.,.25,2.]], (self.n, 1, 1)))
        (w.project/'project.json').write_text('{"width": 100, "height": 100}', encoding='utf8')
        folder = track_folder(w.project, row['id'])
        folder.mkdir(parents=True)
        mask = np.zeros((100, 100), bool)
        mask[20:80, 48:52] = True
        np.savez(folder/'masks.npz', packed=np.tile(np.packbits(mask), (self.n, 1)), shape=mask.shape)
        row['contacts'] = {'1': [[(0, self.n)], [(0, self.n)]]}
        before = deepcopy(row)
        with patch('mocap.handle_grip.keypoints', return_value=None) as points, \
                patch('mocap.handle_grip.on_character', side_effect=lambda w,r,t,*a:t) as bind, \
                patch.object(rod_contact, '_fit_pair', wraps=rod_contact._fit_pair) as pair:
            for active in (False, True, False):
                w.experimental_postprocessing = active
                expected = row['contacts']['1'] if active else [[(0,self.n)], []]
                self.assertEqual(w.rod_contact(row, self.track, 1)['auto'], expected)
                display = w.object_render_track(row, w.object_people())
                np.testing.assert_allclose(display['size'], [.032, 1.12, .032])
                for hook in (points, bind, pair):
                    self.assertEqual(hook.called, active)
                    hook.reset_mock()
                self.assertEqual(row, before)
        np.testing.assert_array_equal(self.track['size'], [.04, 1.12, .04])

    def test_narrow_handle_refinement_is_opt_in(self):
        mask = np.zeros((100,100), bool)
        mask[47:53, 8:92] = True
        mask[38:62, 78:92] = True
        args = (mask, np.array([[12.,50.],[88.,50.]]), np.array([[0.,0.,2.],[0.,0.,2.]]),
                np.ones(2,bool), 1., np.diag([100.,100.,1.]), np.array([100,100]), True)
        self.assertGreater(rod_pose(*args)[2], rod_pose(*args, refine_handle=True)[2])
