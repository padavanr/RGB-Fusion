"""Exercise the actual Help menu and capture controls without inference or a live update."""
from contextlib import contextmanager
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import QPoint
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox

from mocap import character_ui, fusion_experimental, keyframe_ui, language, paths, prop_capture, resource_safety
from mocap.gui import MainWindow

APP = QApplication.instance() or QApplication([])


class ExperimentalMenuTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        for module in (paths, character_ui, language):
            home = patch.object(module, 'HOME', self.home)
            home.start()
            self.addCleanup(home.stop)
        self.settings = self.home/'config/local.json'

    @contextmanager
    def window(self):
        with patch('mocap.fusion_updates.attach'):
            w = MainWindow()
        try:
            yield w
        finally:
            w.close()
            w.deleteLater()
            APP.processEvents()

    def menu(self, w):
        help_menu, = (m for m in w.menuBar().findChildren(QMenu) if w.check_system_action in m.actions())
        menu, = (m for m in help_menu.findChildren(QMenu) if m.title() == 'Experimental')
        self.assertIn(menu.menuAction(), help_menu.actions())
        self.assertIn(w.experimental_action, menu.actions())
        self.assertTrue(w.experimental_action.isCheckable())
        return menu

    def assert_mode(self, w, active):
        self.assertEqual(w.experimental_action.isChecked(), active)
        self.assertEqual(fusion_experimental.enabled(w), active)
        self.assertEqual(w.character_loader.postprocessing, active)
        self.assertEqual(w.fusion_props.isHidden(), not active)
        self.assertEqual(w.fusion_props.isEnabled(), active)

    def test_default_and_reopen_preserve_unrelated_local_preferences(self):
        resource_safety.update({'fusion_auto_check': False, 'ui_scale': 125})
        with self.window() as w:
            self.menu(w)
            self.assert_mode(w, False)
            w.experimental_action.trigger()
            self.assert_mode(w, True)
            self.assertTrue(w.fusion_keyframes.isHidden())  # No character take yet.
        with self.window() as w:
            self.assert_mode(w, True)
            w.experimental_action.trigger()
            self.assert_mode(w, False)
        self.assertEqual(resource_safety.read_settings(self.settings),
                         {'fusion_auto_check': False, 'ui_scale': 125, fusion_experimental.KEY: False})

    def test_busy_or_failed_change_keeps_state_cache_and_settings(self):
        resource_safety.update({fusion_experimental.KEY: True})
        original = self.settings.read_bytes()
        with self.window() as w:
            menu = self.menu(w)
            epoch = w.character_loader.epoch
            for name, value in [('busy', True), ('contact_saving', True), ('mamma_pending', True),
                                ('_preview_export', object()), ('character_refresh_queue', [{}])]:
                with self.subTest(guard=name), patch.object(w, name, value, create=True):
                    w.experimental_action.trigger()  # A job can start while the menu is open.
                    self.assert_mode(w, True)
                    menu.aboutToShow.emit()
                    self.assertFalse(w.experimental_action.isEnabled())
                menu.aboutToShow.emit()
                self.assertTrue(w.experimental_action.isEnabled())
            with patch.object(resource_safety, 'update', side_effect=PermissionError) as save:
                w.experimental_action.trigger()
                save.assert_called_once()
            self.assert_mode(w, True)
            self.assertEqual(w.character_loader.epoch, epoch)
            self.assertEqual(self.settings.read_bytes(), original)

    def test_character_tools_recheck_mode_on_refresh_and_deferred_open(self):
        menus = []

        class CaptureMenu(QMenu):
            def exec(self, position):
                menus.append([a.text() for a in self.actions()])

        with self.window() as w, patch.object(w, 'start_character_job') as launch, \
                patch.object(keyframe_ui, '_edit') as keys, patch.object(prop_capture, '_edit') as props, \
                patch.object(character_ui, 'QMenu', CaptureMenu):
            take = dict(folder='take-0', fps=30., frames=20, start=0.)
            actor = dict(id='rig', name='Actor', kind='mixamo', animation='rig/motion',
                         asset='rig/asset', takes=[take])
            w.characters = [actor]
            folder = w.character_path('rig/motion/take-0')
            folder.mkdir(parents=True)
            (folder/'animation-anchors.json').touch()
            saved = folder/'animation-layers.json'
            saved.write_bytes(b'{"version":1,"layers":[]}')
            w.character_assets[str(folder)] = dict(asset=dict(layers_paused=True))

            def check_tools(active):
                w.update_readiness()
                self.assert_mode(w, active)
                self.assertEqual(w.fusion_keyframes.isEnabled(), active)
                self.assertEqual(w.fusion_keyframes.isHidden(), not active)
                w.character_menu('character:rig', QPoint())
                self.assertEqual(w.fusion_props.text() in menus[-1], active)

            check_tools(False)
            self.assertFalse(w.fusion_layers_notice.isHidden())
            keyframe_ui.open_capture(w)
            prop_capture.open_props(w, actor)
            keys.assert_not_called()
            props.assert_not_called()
            w.experimental_action.trigger()
            check_tools(True)
            self.assertFalse(w.character_assets)
            self.assertTrue(w.fusion_layers_notice.isHidden())
            w.fusion_keyframes.click()
            w.fusion_props.click()
            keys.assert_called_once_with(w, actor, folder, 30.)
            props.assert_called_once_with(w, actor, take, folder)
            keys.reset_mock()
            props.reset_mock()
            # The worker may finish just before the user switches back to stable.
            job = dict(mode='layer_anchors', id='rig', folder=str(folder))
            keyframe_ui.ready(w, job)
            prop_capture.ready(w, job)
            w.experimental_action.trigger()
            APP.processEvents()
            check_tools(False)
            keys.assert_not_called()
            props.assert_not_called()
            launch.assert_not_called()
            self.assertEqual(saved.read_bytes(), b'{"version":1,"layers":[]}')

    def test_new_project_and_multi_level_height_work_in_both_modes(self):
        with self.window() as w, patch('mocap.support_height_ui.dialog') as dialog, \
                patch.object(QMessageBox, 'question', return_value=QMessageBox.Yes):
            for active in (False, True):
                if active:
                    w.experimental_action.trigger()
                w.motion_correction.setChecked(True)
                w.foot_lock.setChecked(True)
                w.correction_mode.setCurrentIndex(w.correction_mode.findData('multi_level'))
                w.project = self.home/'take'
                w.project.mkdir(exist_ok=True)
                w.info = dict(frames=20, fps=30., duration=20/30)
                ranges = [[(0, 20)], [], [], []]
                w.contact_tracks['initial'] = dict(context=w.info, ranges=ranges, automatic=ranges,
                                                   overrides=[None]*4)
                w.update_readiness()
                self.assertFalse(w.support_height_button.isHidden())
                self.assertTrue(w.support_height_button.isEnabled())
                w.support_height_button.click()
                dialog.assert_called_once_with(w)
                dialog.reset_mock()
                with patch.object(w, 'save_foot_contacts') as save:
                    self.assertTrue(w.set_support_height((0,), 0, 20, .25))
                    self.assertEqual(save.call_args.kwargs['heights'], [[(0, 20, .25)], []])
                self.assertTrue(w.new_project_action.isEnabled())
                self.assertEqual(w.new_project_action.shortcut(), QKeySequence(QKeySequence.New))
                w.new_project_action.trigger()
                self.assertIsNone(w.project)
                self.assert_mode(w, active)
