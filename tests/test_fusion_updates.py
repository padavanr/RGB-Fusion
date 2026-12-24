"""Use test-only keys, temporary installations and synthetic HTTP replies. No internet."""
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import QEventLoop, QTimer, QUrl
from PySide6.QtNetwork import QNetworkReply, QNetworkRequest
from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox

from mocap import fusion_updates as channel
from tools import package_fusion_update as package


APP = QApplication.instance() or QApplication([])


def signed(key, data, **changes):
    fields = dict(product=channel.PRODUCT, schema=1, version='5.0.2',
                  size=len(data), sha256=sha256(data).hexdigest())
    fields.update(changes)
    signature = package._signer(key, channel.encode(fields))
    return channel.encode(dict(fields, signature=signature))


@unittest.skipUnless(os.name == 'nt', 'Tests the Windows signing and installation channel')
class ChannelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.base = Path(temp.name)
        cls.key = cls.base/'test.dpapi'
        cls.public = package._signer(cls.key)
        cls.package = b'Verified binary'
        cls.manifest = signed(cls.key, cls.package)

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.app = self.root/'App'
        (self.app/'.setup').mkdir(parents=True)
        for key, value in (('PUBLIC_KEY', self.public), ('VERSION', '5.0.1')):
            setting = patch.object(channel, key, value)
            setting.start()
            self.addCleanup(setting.stop)

    def test_non_ascii_path_locks_exact_verified_executable(self):
        folder = self.app / '.setup' / 'Обновление — 測試'
        folder.mkdir()
        target = folder / channel.EXECUTABLE
        target.write_bytes(self.package)
        fields = channel.verify_manifest(self.manifest)
        with channel.locked_executable(target, fields):
            with self.assertRaises(PermissionError):
                target.write_bytes(b'changed')
        self.assertEqual(target.read_bytes(), self.package)
        target.write_bytes(b'changed')
        with self.assertRaises(ValueError), channel.locked_executable(target, fields):
            self.fail('Changed binary accepted')

    def test_signed_metadata_rejects_rewrites_untrusted_keys_and_downgrades(self):
        fields = channel.verify_manifest(self.manifest)
        channel.verify_package(self.package, fields)
        self.assertEqual(channel.asset_url(fields), channel.RELEASES+'download/v5.0.2/RGB.Fusion.Update.exe')
        for malformed in (b'', b'['*200, self.manifest.replace(b'5.0.2', b'5.0.3'),
                          self.manifest.replace(b'"schema":1', b'"schema":1,"schema":1'),
                          self.manifest+b' ', b'x'*(channel.MANIFEST_LIMIT+1)):
            with self.assertRaises(ValueError):
                channel.verify_manifest(malformed)
        with patch.object(channel, 'PUBLIC_KEY', package._signer(self.root/'foreign.dpapi')):
            with self.assertRaises(ValueError):
                channel.verify_manifest(self.manifest)
        with self.assertRaises(FileExistsError):
            package._signer(self.key)
        for old in ['5.0.1', '5.0.0', '6.0.0', '5.0.7/attack', '5.0.03']:
            with self.assertRaises(ValueError):
                channel.asset_url(dict(fields, version=old))
        with patch.object(subprocess, 'Popen') as launch:
            for damaged in (self.package[:-1], self.package+b'!', self.package.upper()):
                with self.assertRaises(ValueError):
                    channel.launch(self.app, self.manifest, damaged)
            (self.app/'.setup/git-sync.pending').touch()
            with self.assertRaises(ValueError):
                channel.launch(self.app, self.manifest, self.package)
            launch.assert_not_called()

    def test_download_interruption_server_and_digest_fail_closed(self):
        owner = QMainWindow()
        self.addCleanup(owner.deleteLater)
        callback = Mock()
        request = channel.Download(owner, callback)
        request.manager = Mock()

        def finish(data, code=200, target=None):
            reply = request.reply
            reply.readAll.return_value = data
            reply.error.return_value = QNetworkReply.NoError
            reply.attribute.side_effect = lambda field: code if field == QNetworkRequest.HttpStatusCodeAttribute else QUrl(target)
            reply.url.return_value = QUrl(channel.RELEASES+'latest/download/'+channel.MANIFEST)
            request.finished(reply)

        for url in ('http://github.com/x', 'https://github.com.example/x', 'https://127.0.0.1/x',
                    'https://a@github.com/x', 'file:///C:/test'):
            request.start()
            finish(b'', 302, url)
            callback.assert_called_once_with(False, None)
            callback.reset_mock()
        request.start()
        finish(b'x'*(channel.MANIFEST_LIMIT+1))
        callback.assert_called_once_with(False, None)
        callback.reset_mock()
        request.start()
        finish(self.manifest)
        stale = request.reply
        request.cancel()
        request.finished(stale)
        callback.assert_not_called()
        self.assertIsNone(request.data)
        request.start()
        finish(self.manifest)
        finish(self.package[:-1])
        callback.assert_called_once_with(False, None)
        callback.reset_mock()
        request.start()
        finish(b'', 302, 'https://release-assets.githubusercontent.com/file?abc=1')
        finish(self.manifest)
        finish(self.package)
        callback.assert_called_once_with(True, ('5.0.2', self.manifest, self.package))

    def test_async_qt_transport_redirect_then_incomplete_transfer(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from threading import Thread

        pending = [self.package, self.package[:-1]]
        manifest, size = self.manifest, len(self.package)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == '/latest/download/' + channel.MANIFEST:
                    self.send_response(302)
                    self.send_header('Location', '/manifest')
                    self.end_headers()
                    return
                if self.path == '/manifest':
                    body, length = manifest, len(manifest)
                elif self.path == '/download/v5.0.2/' + channel.EXECUTABLE:
                    body, length = pending.pop(0), size
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header('Content-Length', str(length))
                self.end_headers()
                self.wfile.write(body)

        with HTTPServer(('127.0.0.1', 0), Handler) as server:
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            local = 'http://127.0.0.1:' + str(server.server_port) + '/'
            owner = QMainWindow()
            self.addCleanup(owner.deleteLater)
            loop = QEventLoop()
            results = []

            def done(ok, data):
                results.append((ok, data))
                loop.quit()

            request = channel.Download(owner, done)
            timer = QTimer(owner)
            timer.timeout.connect(loop.quit)
            try:
                # The actual client prohibits HTTP. Only allow the test loopback here.
                with patch.object(channel, 'RELEASES', local), patch.object(channel, 'check_url',
                        side_effect=lambda url: self.assertTrue(url.startswith(local))):
                    for _ in range(2):
                        timer.start(5000)
                        request.start()
                        loop.exec()
                        timer.stop()
                self.assertEqual(results, [(True, ('5.0.2', manifest, self.package)), (False, None)])
            finally:
                request.cancel()
                server.shutdown()
                worker.join(timeout=3)

    def test_checkout_manual_check_only_validates_manifest(self):
        from mocap import paths
        w = QMainWindow()
        self.addCleanup(w.deleteLater)
        w.log, w.status = Mock(), Mock()
        menu = w.menuBar().addMenu('Help')
        w.check_system_action = menu.addAction('Check System')
        with patch.object(paths, 'ROOT', self.root), patch.object(channel, 'launch') as launch, \
                patch('PySide6.QtNetwork.QNetworkAccessManager') as manager:
            channel.attach(w)
            ui = w.fusion_updates
            self.addCleanup(APP.aboutToQuit.disconnect, ui.cancel)
            self.assertIn(ui.action, menu.actions())
            self.assertIsNone(ui.download)
            self.assertFalse(hasattr(ui, 'startup'))
            ui.action.trigger()
            get = manager.return_value.get
            reply = get.return_value
            reply.readAll.return_value = self.manifest
            reply.error.return_value = QNetworkReply.NoError
            reply.attribute.return_value = 200
            ui.download.finished(reply)
            self.assertEqual(get.call_count, 1)
            self.assertIn('5.0.2', w.status.setText.call_args.args[0])
            self.assertIn('Git', w.status.setText.call_args.args[0])
            self.assertIsNone(ui.ready)
            launch.assert_not_called()

    def _installed(self):
        """Real Qt menu/window and controller; only external HTTP + process launch fake."""
        from mocap import paths, resource_safety

        def patched(obj, name, value):
            context = patch.object(obj, name, value)
            context.start()
            self.addCleanup(context.stop)

        patched(paths, 'ROOT', self.app)
        patched(paths, 'HOME', self.app)
        (self.app / '.setup/offline-weights.json').touch()
        (self.root / 'RGB Fusion.exe').touch()
        resource_safety.update({'fusion_auto_check': True, 'fusion_auto_install': True,
                                'operator_preference': 'preserve'})
        previous = APP.quitOnLastWindowClosed()
        APP.setQuitOnLastWindowClosed(False)
        self.addCleanup(APP.setQuitOnLastWindowClosed, previous)

        class Window(QMainWindow):
            veto = False
            closed = 0

            def closeEvent(self, event):
                self.closed += 1
                event.ignore() if self.veto else event.accept()

        w = Window()
        w.log, w.status = Mock(), Mock()
        w.busy = w.contact_saving = w.mamma_pending = False
        w.character_process = None
        w._preview_export = None
        menu = w.menuBar().addMenu('Help')
        w.check_system_action = menu.addAction('Check System')
        w.show()
        APP.processEvents()
        launch = Mock()
        patched(channel, 'launch', launch)
        net = patch('PySide6.QtNetwork.QNetworkAccessManager')
        get = net.start().return_value.get
        self.addCleanup(net.stop)
        self.requests = []
        def new_reply(request):
            reply = Mock()
            reply.url.return_value = request.url()
            reply.readAll.return_value = b''
            self.requests.append((request.url().toString(), reply))
            return reply
        get.side_effect = new_reply
        channel.attach(w)
        ui = w.fusion_updates
        self.assertIn(ui.action, menu.actions())
        self.assertIn(ui.action, ui.menu.actions())

        def cleanup():
            ui.quit()
            APP.aboutToQuit.disconnect(ui.quit)
            w.hide()
            w.deleteLater()
            APP.processEvents()
        self.addCleanup(cleanup)
        return w, ui, launch

    def _finish(self, ui, body, error=QNetworkReply.NoError):
        url, reply = self.requests[-1]
        reply.readAll.return_value = body
        reply.error.return_value = error
        reply.attribute.return_value = 200
        ui.download.finished(reply)
        APP.processEvents()

    def _start(self, ui):
        ui.startup.stop()  # fire deterministically, no sleeps
        ui.startup.timeout.emit()
        self.assertTrue(self.requests[-1][0].endswith('/' + channel.MANIFEST))

    def _offered(self, ui, raw=None):
        self._start(ui)
        self._finish(ui, self.manifest if raw is None else raw)
        self.assertIsNotNone(ui.dialog)
        return ui.dialog

    def _update_button(self, ui):
        from PySide6.QtWidgets import QPushButton
        button = ui.dialog.findChild(QPushButton, 'updateNow')
        self.assertIsNotNone(button)
        return button

    def test_auto_check_only_schedules_metadata_and_optout_is_persisted(self):
        from mocap import resource_safety
        w, ui, launch = self._installed()
        self.assertTrue(ui.check.isChecked())
        self.assertTrue(ui.startup.isActive() and ui.startup.isSingleShot())
        self.assertEqual(ui.startup.interval(), 2500)
        self.assertEqual(self.requests, [])
        self._start(ui)
        self.assertEqual(len(self.requests), 1)
        old_download, old_reply = ui.download, self.requests[-1][1]
        ui.check.trigger()  # opt-out even during an automatic request
        self.assertFalse(resource_safety.read_settings(resource_safety.path())['fusion_auto_check'])
        old_reply.abort.assert_called_once()
        old_download.finished(old_reply)
        APP.processEvents()
        self.assertIsNone(ui.dialog)
        ui.quit()
        launch.assert_not_called()

    def test_automatic_no_newer_release_is_silent(self):
        w, ui, launch = self._installed()
        for version in ('5.0.1', '5.0.0'):
            with self.subTest(version=version):
                before = len(self.requests)
                self._start(ui)
                self._finish(ui, signed(self.key, self.package, version=version))
                self.assertEqual(len(self.requests), before + 1)
                self.assertIsNone(ui.dialog)
        w.status.setText.assert_not_called()
        ui.quit()
        launch.assert_not_called()

    def test_auto_offline_timeout_and_invalid_metadata_leave_editor_open(self):
        w, ui, launch = self._installed()
        for kind in ('offline', 'timeout', 'invalid'):
            with self.subTest(kind=kind):
                before = len(self.requests)
                self._start(ui)
                if kind == 'timeout':
                    ui.download.timeout.timeout.emit()
                elif kind == 'offline':
                    self._finish(ui, b'', QNetworkReply.HostNotFoundError)
                else:
                    self._finish(ui, b'not a manifest')
                APP.processEvents()
                self.assertIsNone(ui.dialog)
                self.assertTrue(w.isVisible())
                self.assertEqual(len(self.requests), before + 1)
        w.status.setText.assert_not_called()
        ui.quit()
        launch.assert_not_called()

    def test_confirmed_prompt_has_both_locales_true_versions_and_cancel_controls(self):
        from mocap import language, resource_safety
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QLabel, QPushButton
        w, ui, launch = self._installed()
        for action, lang, labels in (('button', 'ru', ('Обновить сейчас', 'Отложить')),
                                     ('escape', 'en', ('Update now', 'Remind me later')),
                                     ('close', 'ru', ('Обновить сейчас', 'Отложить'))):
            with self.subTest(action=action), patch.object(language, '_active_language', lang):
                ui.action.trigger()  # manual bypasses any persisted deferral
                self._finish(ui, self.manifest)
                dialog = ui.dialog
                self.assertIsNotNone(dialog)
                later = dialog.findChild(QPushButton, 'updateLater')
                self.assertIsNotNone(later)
                self.assertEqual(self._update_button(ui).text().lower(), labels[0].lower())
                self.assertTrue(later.text().strip())
                if lang == 'ru':
                    self.assertEqual(later.text(), labels[1])
                else:
                    self.assertIn('later', later.text().lower())
                copy = ' '.join(x.text() for x in dialog.findChildren(QLabel))
                self.assertIn('5.0.2', copy)
                self.assertNotIn('(пример)', copy)
                if action == 'button':
                    later.click()
                elif action == 'escape':
                    QTest.keyClick(dialog, Qt.Key_Escape)
                else:
                    dialog.close()
                APP.processEvents()
                prefs = resource_safety.read_settings(resource_safety.path())
                self.assertEqual(prefs['fusion_update_deferred']['version'], '5.0.2')
                self.assertEqual(prefs['operator_preference'], 'preserve')
        self.assertTrue(all(url.endswith('/' + channel.MANIFEST) for url, reply in self.requests))
        self.assertEqual(w.closed, 0)
        ui.quit()
        launch.assert_not_called()

    def test_defer_is_per_release_expires_after_24_hours_and_manual_bypasses(self):
        from mocap import resource_safety
        with patch('time.time', return_value=2000000000) as now:
            w, ui, launch = self._installed()
            self._offered(ui).reject()
            prefs = resource_safety.read_settings(resource_safety.path())
            self.assertEqual(prefs['fusion_update_deferred'],
                             {'version':'5.0.2', 'until':2000000000 + 86400})
            now.return_value += 86399
            self._start(ui)
            self._finish(ui, self.manifest)
            self.assertIsNone(ui.dialog)
            now.return_value += 1
            self.assertIsNotNone(self._offered(ui))
            ui.dialog.reject()
            ui.action.trigger()
            self._finish(ui, self.manifest)
            self.assertIsNotNone(ui.dialog)
            ui.dialog.reject()
            newer = signed(self.key, self.package, version='5.0.3')
            self.assertIsNotNone(self._offered(ui, newer))
            ui.dialog.reject()
            self.assertTrue(all(x[0].endswith('/'+channel.MANIFEST) for x in self.requests))
            ui.quit()
            launch.assert_not_called()

    def test_repeated_offer_accept_and_quit_only_launch_once(self):
        w, ui, launch = self._installed()
        dialog = self._offered(ui)
        self.assertEqual(len(self.requests), 1)
        ui.automatic()
        self.assertIs(ui.dialog, dialog)
        self.assertEqual(len(self.requests), 1)
        yes = self._update_button(ui)
        yes.click()
        yes.click()
        APP.processEvents()
        self.assertEqual([x[0] for x in self.requests],
                         [channel.RELEASES+'latest/download/'+channel.MANIFEST,
                          channel.RELEASES+'download/v5.0.2/'+channel.EXECUTABLE])
        launch.assert_not_called()
        self.assertEqual(w.closed, 0)
        self._finish(ui, self.package)
        self.assertEqual(w.closed, 1)
        launch.assert_not_called()
        ui.quit()
        launch.assert_called_once_with(self.app, self.manifest, self.package)
        ui.quit()
        self.assertEqual(launch.call_count, 1)

    def test_package_failure_keeps_window_open_and_never_arms_exit_install(self):
        w, ui, launch = self._installed()
        self._offered(ui)
        self._update_button(ui).click()
        self._finish(ui, self.package[:-1])
        self.assertEqual(w.closed, 0)
        self.assertTrue(w.isVisible())
        ui.quit()
        launch.assert_not_called()

    def test_close_veto_must_not_authorize_later_normal_exit(self):
        w, ui, launch = self._installed()
        w.veto = True
        self._offered(ui)
        self._update_button(ui).click()
        self._finish(ui, self.package)
        self.assertEqual(w.closed, 1)
        self.assertTrue(w.isVisible())
        w.veto = False
        w.close()
        ui.quit()
        launch.assert_not_called()

    def test_busy_before_package_completion_does_not_close_or_install(self):
        w, ui, launch = self._installed()
        self._offered(ui)
        self._update_button(ui).click()
        w.busy = True
        self._finish(ui, self.package)
        self.assertEqual(w.closed, 0)
        ui.quit()
        launch.assert_not_called()

    def test_quit_while_network_pending_ignores_late_completion(self):
        w, ui, launch = self._installed()
        self._start(ui)
        download, reply = ui.download, self.requests[-1][1]
        ui.quit()
        reply.abort.assert_called_once()
        download.finished(reply)
        APP.processEvents()
        self.assertEqual(len(self.requests), 1)
        self.assertIsNone(ui.dialog)
        launch.assert_not_called()

    def test_normal_window_close_cancels_pending_metadata_or_package_before_app_quit(self):
        for stage in ('metadata', 'approved_package'):
            with self.subTest(stage=stage):
                w, ui, launch = self._installed()
                try:
                    if stage == 'metadata':
                        self._start(ui)
                        payload = self.manifest
                    else:
                        self._offered(ui)
                        self._update_button(ui).click()
                        payload = ('5.0.2', self.manifest, self.package)
                    download, reply = ui.download, self.requests[-1][1]
                    self.assertIsNotNone(download)
                    self.assertTrue(w.close())  # quitOnLastWindowClosed=False
                    self.assertFalse(ui.closed, 'Window close, not QApplication quit, is under test')
                    reply.abort.assert_called_once()
                    download.finished(reply)
                    download.done(True, payload)  # independently queued late callback
                    APP.processEvents()
                    self.assertIsNone(ui.dialog)
                    self.assertIsNone(ui.download)
                    self.assertIsNone(ui.approved)
                    self.assertFalse(ui.explicit_exit)
                    ui.quit()
                    launch.assert_not_called()
                finally:
                    ui.quit()
                    w.hide()

    def test_reopening_window_after_approved_close_revokes_pending_exit_install(self):
        w, ui, launch = self._installed()
        self._offered(ui)
        self._update_button(ui).click()
        self._finish(ui, self.package)
        self.assertTrue(ui.explicit_exit)
        self.assertFalse(ui.closed)
        self.assertFalse(w.isVisible())
        w.show()
        APP.processEvents()
        self.assertFalse(ui.explicit_exit, 'A resumed session cannot silently install')
        self.assertIsNone(ui.approved)
        w.close()
        ui.quit()
        launch.assert_not_called()

    def test_deferral_survives_next_window_with_legacy_auto_install_enabled(self):
        w1, ui1, launch1 = self._installed()
        self._offered(ui1).reject()
        ui1.quit()
        w1.close()
        launch1.assert_not_called()
        w2, ui2, launch2 = self._installed()
        self._start(ui2)
        self._finish(ui2, self.manifest)
        self.assertIsNone(ui2.dialog)
        self.assertEqual(len([r for r in self.requests if r[0].endswith(channel.EXECUTABLE)]), 0)
        ui2.quit()
        launch2.assert_not_called()

    def test_explicit_click_cannot_start_download_after_opening_project(self):
        w, ui, launch = self._installed()
        self._offered(ui)
        w.project = self.root / 'user-project'
        w.contact_tracks = {'initial': {'unsaved': True}}
        with patch.object(QMessageBox, 'warning'), patch.object(QMessageBox, 'information'):
            self._update_button(ui).click()
            APP.processEvents()
        self.assertEqual(len(self.requests), 1)
        self.assertTrue(w.isVisible())
        self.assertEqual(w.closed, 0)
        ui.quit()
        launch.assert_not_called()

    def test_two_controllers_cannot_download_the_same_install_concurrently(self):
        w1, ui1, launch1 = self._installed()
        self._offered(ui1)
        self._update_button(ui1).click()
        self.assertEqual(sum(r[0].endswith(channel.EXECUTABLE) for r in self.requests), 1)
        w2, ui2, launch2 = self._installed()
        self._start(ui2)
        self._finish(ui2, self.manifest)
        if ui2.dialog is not None:
            with patch.object(QMessageBox, 'warning'), patch.object(QMessageBox, 'information'):
                self._update_button(ui2).click()
                APP.processEvents()
        self.assertFalse(any(url.endswith(channel.EXECUTABLE) for url, reply in self.requests),
                         'Second controller began a second package download')
        ui2.quit()
        ui1.quit()
        launch1.assert_not_called()
        launch2.assert_not_called()

    def test_verified_exe_waits_for_exit_and_cumulative_transition_rejects_old_exe(self):
        self.root = self.root / 'Папка пользователя — Fusion'
        self.app = self.root / 'App'
        (self.app / '.setup').mkdir(parents=True)
        # A tiny synthetic copy emulates an already patched version. The real
        # process must wait for the test parent before acquiring the app lock.
        original, old, updated = b'value=1\n', b'value=2\n', b'value=3\n'
        digest = sha256(original).hexdigest()
        pins = dict.fromkeys(package.PINS, digest)
        inventory = ''.join(f'{digest}  {n}\n' for n in ('mocap/a.py', 'mocap/runtime_registry.py'))
        archive = self.root/'base.zip'
        source = self.root/'source'
        module = 'mocap/a.py'
        with ZipFile(archive, 'w') as z:
            for name in [*pins, 'App/' + module]:
                z.writestr(package.PREFIX + name, original)
                path = self.root/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(original)
        (source/'mocap').mkdir(parents=True)
        target = self.app/module
        first = self.root/'first.exe'
        newest = self.root/'new.exe'
        with patch.object(package, 'PINS', pins), patch.object(package, 'CODE_PIN', sha256(inventory.encode()).hexdigest()):
            (source/module).write_bytes(old)
            package.build(archive, [module], first, source)
            (source/module).write_bytes(updated)
            first.with_name(channel.MANIFEST).write_bytes(signed(self.key, first.read_bytes(), version='5.0.0'))
            prior = package.history(first)
            package.build(archive, [], newest, source, prior)
        subprocess.run([first, '--apply', self.root], check=True, timeout=15, capture_output=True)
        self.assertEqual(target.read_bytes(), old)
        data = newest.read_bytes()
        manifest = signed(self.key, data)
        with subprocess.Popen([sys.executable, '-I', '-B', '-c', 'import time;time.sleep(1)']) as parent:
            process = subprocess.Popen
            launched = []
            def start(*args, **kwargs):
                launched.append(process(*args, **kwargs))
                return launched[-1]
            with patch.object(os, 'getpid', return_value=parent.pid), patch.object(subprocess, 'Popen', side_effect=start):
                channel.launch(self.app, manifest, data)
            self.assertEqual(target.read_bytes(), old)
            self.assertEqual(launched[0].wait(timeout=15), 0)
        self.assertEqual(target.read_bytes(), updated)
        self.assertEqual(subprocess.run([first, '--apply', self.root], capture_output=True, timeout=15).returncode, 1)
        self.assertEqual(target.read_bytes(), updated)
