"""The shortcut is for a single body take. Keep detailed choices available."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from mocap.fusion_ui import plain_fbx


class QuickFBXTest(unittest.TestCase):
    def setUp(self):
        self.window=SimpleNamespace(
            fusion_tools=Mock(), model_choice=Mock(), track_face=Mock(),
            people_state=None, checked_people=Mock(return_value=[]),
            selected_character=Mock(return_value=None),
        )
        self.window.model_choice.currentData.return_value='flowhmr'
        self.window.fusion_tools.isChecked.return_value=False
        self.window.track_face.isChecked.return_value=False

    def test_single_take(self):
        self.assertTrue(plain_fbx(self.window))
        actor={'takes':[{}]}
        self.window.people_state={'people':[actor]}
        self.window.checked_people.return_value=[actor]
        self.assertTrue(plain_fbx(self.window))
        self.window.checked_people.return_value=[]
        self.assertFalse(plain_fbx(self.window))

    def test_multiple_actors_and_takes(self):
        actor={'takes':[{}]}
        self.window.checked_people.return_value=[actor]
        self.window.people_state={'people':[actor,{'takes':[{}]}]}
        self.assertFalse(plain_fbx(self.window))
        self.window.people_state={'people':[actor]}
        actor['takes'].append({})
        self.assertFalse(plain_fbx(self.window))

    def test_special_workflows(self):
        w=self.window
        w.fusion_tools.isChecked.return_value=True
        self.assertFalse(plain_fbx(w))
        w.fusion_tools.isChecked.return_value=False
        w.track_face.isChecked.return_value=True
        self.assertFalse(plain_fbx(w))
        w.track_face.isChecked.return_value=False
        w.model_choice.currentData.return_value='mamma'
        self.assertFalse(plain_fbx(w))

    def test_selected_character(self):
        w=self.window
        w.selected_character.return_value={'kind':'fbx','takes':[{}]}
        self.assertTrue(plain_fbx(w))
        w.selected_character.return_value={'kind':'pmx','takes':[{}]}
        self.assertFalse(plain_fbx(w))
        w.selected_character.return_value={'kind':'fbx','takes':[{},{}]}
        self.assertFalse(plain_fbx(w))
