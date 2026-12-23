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

    def test_auto_install_preferences_manual_confirmation_and_cancellation(self):
        from mocap import paths, resource_safety
        w = QMainWindow()
        self.addCleanup(w.deleteLater)
        w.log, w.status = Mock(), Mock()
        w.busy = w.contact_saving = w.mamma_pending = False
        menu = w.menuBar().addMenu('Help')
        w.check_system_action = menu.addAction('Check System')
        with patch.object(paths, 'ROOT', self.app), patch.object(paths, 'HOME', self.app), \
                patch.object(channel, 'Download') as downloader, patch.object(channel, 'launch') as launch:
            (self.app/'.setup/offline-weights.json').touch()
            (self.root/'RGB Fusion.exe').touch()
            channel.attach(w)
            ui = w.fusion_updates
            self.assertIn(ui.action, menu.actions())
            self.assertIn(ui.action, ui.menu.actions())
            self.addCleanup(APP.aboutToQuit.disconnect, ui.quit)
            self.assertTrue(ui.check.isChecked() and ui.install.isChecked())
            ui.startup.timeout.emit()
            downloader.return_value.start.assert_called_once()
            ui.check.trigger()
            downloader.return_value.cancel.assert_called_once()
            ui.install.trigger()
            settings = resource_safety.read_settings(resource_safety.path())
            self.assertFalse(settings['fusion_auto_check'] or settings['fusion_auto_install'])
            ui.completed(False, None)
            w.status.setText.assert_not_called()
            ui.completed(True, ('5.0.2', self.manifest, self.package))
            w.busy = True
            with patch.object(QMessageBox, 'question') as ask:
                ui.clicked()
                ask.assert_not_called()
                w.busy = False
                ask.return_value = QMessageBox.No
                ui.clicked()
                ui.quit()
                launch.assert_not_called()
                ask.return_value = QMessageBox.Yes
                ui.clicked()
                ui.quit()
                launch.assert_called_once_with(self.app, self.manifest, self.package)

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
