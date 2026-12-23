"""Selecting an object must not silently swap its bound performer or wrist edits."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QListWidget, QListWidgetItem, QMainWindow

from mocap import mannequins
from mocap.character_ui import CharacterWorkspace
from mocap.handle_grip import control, target_character
from mocap.object_tracking_ui import ObjectWorkspace
from mocap.retarget.animation_layers import load_anchors
from mocap.retarget.mapping import NAMES
from mocap.retarget.rod_bake import FILE

APP = QApplication.instance() or QApplication([])


class Window(ObjectWorkspace, QMainWindow):
    selected_character = CharacterWorkspace.selected_character


class HandleSelectionTest(unittest.TestCase):
    def setUp(self):
        self.w = w = Window()
        w.experimental_postprocessing = True
        self.addCleanup(w.deleteLater)
        w.people_list = QListWidget(w)
        w.easy_action, w.export_action = QAction(w), QAction(w)
        w.motion_view = Mock()
        mannequins.menu(w)
        w.solo_mannequin.setChecked(True)
        w.active_result = 'initial'
        self.row = row = dict(id='shaft', kind='Rod', start=0., fps=25., diameter_mm=32.,
                              offset=dict(scale=[1., 1., 1.]), visible=True, _stale=False)
        self.track = track = dict(valid=np.ones(5, bool), position=np.zeros((5, 3)),
                                  rotation=np.tile([0., 0., 0., 1.], (5, 1)), size=np.array([.032, 1., .032]))
        self.cached = dict(observations=None, auto=[[(0, 5)], []])
        self.descriptor = control(row, track, 1, self.cached['auto'])
        w._object_rows = [row]
        w._object_tracks = w._object_display_tracks = {row['id']: track}
        w.object_people = Mock(return_value=[(1, 'Actor')])
        w.rod_contact = Mock(return_value=self.cached)
        w.characters = [dict(id=name, animation=name, visible=True, result='initial',
                             takes=[dict(folder='take', frames=5, fps=25., start=0., rod=self.descriptor)])
                        for name in ('A', 'B')]
        for key in (1, 'character:A', 'character:B', 'object:shaft'):
            item = QListWidgetItem(str(key))
            item.setData(Qt.UserRole, key)
            w.people_list.addItem(item)

    def test_unequal_scale_uses_the_same_circle_as_the_finger_fit(self):
        self.row.pop('diameter_mm')
        self.row['offset']['scale'] = [2., .75, .5]
        self.w.fitted_rod_track = Mock(return_value=self.track)
        fitted = self.w.object_render_track(self.row, self.w.object_people())
        np.testing.assert_allclose(fitted['size']*self.row['offset']['scale'], [.032,.75,.032])
        self.assertNotIn('diameter_mm', self.row)
        self.row['fit_rod_to_hand'] = False
        display = self.w.object_render_track(self.row, self.w.object_people())
        np.testing.assert_allclose(display['size'], self.track['size'])

    def test_solo_tracks_explicit_choice_without_guessing_between_two_candidates(self):
        w = self.w
        w.people_list.setCurrentRow(3)
        self.assertIsNone(mannequins.solo_id(w))
        self.assertIsNone(target_character(w, self.descriptor))
        for row, name in [(1, 'A'), (2, 'B')]:
            w.people_list.setCurrentRow(row)
            self.assertEqual(mannequins.solo_id(w), name)
            w.people_list.setCurrentRow(3)
            self.assertEqual(mannequins.solo_id(w), name)
            self.assertEqual(target_character(w, self.descriptor)[0]['id'], name)
        w.people_list.setCurrentRow(0)
        self.assertIsNone(mannequins.solo_id(w))
        self.assertIsNone(target_character(w, self.descriptor))
        w.people_list.setCurrentRow(3)
        self.assertIsNone(mannequins.solo_id(w))
        w.characters[1]['visible'] = False
        self.assertEqual(mannequins.solo_id(w), 'A')
        w.characters[0]['visible'] = False
        self.assertIsNone(mannequins.solo_id(w))
        self.assertIsNone(target_character(w, self.descriptor))

    def test_unique_visible_binding_requires_current_person_result_and_signature(self):
        w = self.w
        w.characters.pop()
        w.people_list.setCurrentRow(3)
        self.assertEqual(mannequins.solo_id(w), 'A')
        w.solo_mannequin.setChecked(False)
        self.assertIsNone(mannequins.solo_id(w))
        self.assertEqual(target_character(w, self.descriptor)[0]['id'], 'A')
        w.solo_mannequin.setChecked(True)
        for key, value in [('_stale', True), ('diameter_mm', 36.), ('rod_contact_person', 2),
                           ('kind', 'Box'), ('fit_rod_to_hand', False)]:
            original = self.row.copy()
            self.row[key] = value
            self.assertIsNone(mannequins.solo_id(w))
            self.row.clear()
            self.row.update(original)
        w.active_result = 'corrected'
        self.assertIsNone(mannequins.solo_id(w))
        w.active_result = 'initial'
        w.characters[0]['needs_retarget'] = True
        self.assertIsNone(mannequins.solo_id(w))

    def test_saved_layer_rebinds_cached_rod_and_preserves_base(self):
        w = self.w
        w.characters.pop()
        w.people_list.setCurrentRow(3)
        w.object_alignment = Mock(return_value=None)
        w.object_hands = Mock(return_value=np.zeros((5, 2, 3)))
        with TemporaryDirectory() as home:
            folder = Path(home)
            w.character_path = Mock(return_value=folder)
            centers = np.zeros((5, 2, 7), np.float32)
            centers[:, 0] = [.1, 0., 0., 0., 1., 0., 1.]
            np.save(folder/FILE, centers)
            render = lambda: w.object_render_track(self.row, w.object_people())
            base = render()
            np.testing.assert_allclose(base['position'][:, 0], .1)
            names = sorted(NAMES)
            roles = {r: names.index(r) for r in NAMES}
            roles['Root'] = roles['Hips']
            parents = [roles['Hips']]*len(names)
            parents[roles['Hips']] = -1
            anchors = dict(names=names, roles=roles, parents=parents, frames=5, version=1,
                           bind=np.tile(np.eye(4), (len(names), 1, 1)).tolist())
            (folder/'animation-anchors.json').write_text(json.dumps(anchors), encoding='utf8')
            np.save(folder/'preview-frames.npy', np.tile(np.eye(4), (5, len(names)+1, 1, 1)))
            layer = dict(name='Move', weight=1., mute=False, keys=dict(Root=[[0, 40, 0, 0]]))
            edits = folder/'animation-layers.json'
            edits.write_text(json.dumps(dict(version=1, layers=[layer])), encoding='utf8')
            changed = render()
            np.testing.assert_allclose(changed['position'][:, 0], .5)
            self.assertIs(render()['position'], changed['position'])
            layer['keys'] = dict(Root=[[0, -20, 0, 0]])
            loaded = load_anchors(folder), dict(version=1, layers=[layer])
            w.character_assets = {str(folder): dict(asset=dict(layers=loaded))}
            np.testing.assert_allclose(render()['position'][:, 0], -.1)
            w.character_assets.clear()
            edits.unlink()
            np.testing.assert_allclose(render()['position'], base['position'])
            np.testing.assert_array_equal(self.track['position'], 0.)
            np.testing.assert_array_equal(np.load(folder/FILE), centers)
