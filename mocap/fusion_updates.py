"""Signed, cumulative updates for the Windows offline archive only."""
from contextlib import contextmanager
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import subprocess
from urllib.parse import urlsplit


from . import __version__ as DISPLAY_VERSION

# Installed 5.1.x clients compare three integers and resolve the same numeric tag.
VERSION = '5.1.4'
PUBLIC_KEY = ('4543533120000000c89655d234b1835fa727e654d72da8dc28b735b20507607adeeb601f69250734'
              'a3a080e2aebd93410331645748b6e1a18686a1734b28805612ae656745e842e4')
RELEASES = 'https://github.com/padavanr/RGB-Fusion/releases/'
MANIFEST = 'RGB.Fusion.Update.json'
EXECUTABLE = 'RGB.Fusion.Update.exe'
PRODUCT = 'RGB Fusion 5.0.0 offline Windows x64'
LIMIT = 16 * 1024 * 1024
MANIFEST_LIMIT = 4096


def version(value):
    if not isinstance(value, str) or not re.fullmatch(r'5\.(?:0|[1-9][0-9]{0,3})\.(?:0|[1-9][0-9]{0,3})', value):
        raise ValueError('Invalid update version')
    return tuple(map(int, value.split('.')))


def encode(fields):
    return (json.dumps(fields, sort_keys=True, separators=(',', ':')) + '\n').encode('ascii')


def _verify_signature(data, signature):
    """ECDSA P-256 through Windows CNG. The key is pinned in the installed code."""
    if os.name != 'nt' or not re.fullmatch('[a-f0-9]{128}', signature):
        raise ValueError('Invalid update signature')
    public = bytes.fromhex(PUBLIC_KEY)
    if len(public) != 72 or public[:8] != b'ECS1\x20\x00\x00\x00':
        raise ValueError('No trusted signing key')
    cng = ctypes.WinDLL('bcrypt.dll')
    algorithm = ctypes.c_void_p()
    key = ctypes.c_void_p()
    signature = bytes.fromhex(signature)
    try:
        if (cng.BCryptOpenAlgorithmProvider(ctypes.byref(algorithm), 'ECDSA_P256', None, 0)
                or cng.BCryptImportKeyPair(algorithm, None, 'ECCPUBLICBLOB', ctypes.byref(key),
                                           public, len(public), 0)
                or cng.BCryptVerifySignature(key, None, sha256(data).digest(), 32, signature, len(signature), 0)):
            raise ValueError('Untrusted update signature')
    finally:
        if key.value:
            cng.BCryptDestroyKey(key)
        if algorithm.value:
            cng.BCryptCloseAlgorithmProvider(algorithm, 0)


def verify_manifest(data):
    if not 0 < len(data) <= MANIFEST_LIMIT:
        raise ValueError('Invalid manifest length')
    fields = json.loads(data.decode('ascii'))
    if (not isinstance(fields, dict) or set(fields) != {'product', 'schema', 'version', 'size', 'sha256', 'signature'}
            or encode(fields) != data or fields['product'] != PRODUCT
            or type(fields['schema']) is not int or fields['schema'] != 1
            or type(fields['size']) is not int or not 0 < fields['size'] <= LIMIT
            or not isinstance(fields['sha256'], str) or not re.fullmatch('[a-f0-9]{64}', fields['sha256'])
            or not isinstance(fields['signature'], str)):
        raise ValueError('Invalid update manifest')
    version(fields['version'])
    signature = fields.pop('signature')
    _verify_signature(encode(fields), signature)
    return fields


def verify_package(data, fields):
    if len(data) != fields['size'] or sha256(data).hexdigest() != fields['sha256']:
        raise ValueError('Update checksum mismatch')


def asset_url(fields):
    if version(fields['version']) <= version(VERSION):
        raise ValueError('This release is not newer')
    return RELEASES + 'download/v' + fields['version'] + '/' + EXECUTABLE


def check_url(url):
    parts = urlsplit(url)
    if parts.scheme != 'https' or parts.netloc.lower() not in {
        'github.com', 'release-assets.githubusercontent.com', 'objects.githubusercontent.com',
        'github-releases.githubusercontent.com',
    }:
        raise ValueError('Unexpected update server')


@contextmanager
def locked_executable(path, fields):
    """Deny replacement and writes from the final disk check through CreateProcess."""
    import msvcrt
    from ctypes import wintypes

    # Python 3.10's private _winapi.CreateFile can lose non-ASCII path
    # characters. Keep the read lock on the exact file until CreateProcess.
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                       wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    create.restype = wintypes.HANDLE
    handle = create(str(path), 0x80000000, 1, None, 3, 0x00200000, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except Exception:
        kernel.CloseHandle(wintypes.HANDLE(handle))
        raise
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(fd)
        if info.st_nlink != 1 or info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError('Linked update file')
        verify_package(stream.read(LIMIT + 1), fields)
        yield


def launch(app, manifest, data):
    """Hold verified bytes in memory until a normal exit. Never execute a stale cached file."""
    from tempfile import mkdtemp

    fields = verify_manifest(manifest)
    asset_url(fields)
    verify_package(data, fields)
    setup = app / '.setup'
    if setup.resolve(strict=True) != setup or (setup / 'git-sync.pending').exists():
        raise ValueError('Unexpected setup directory or another installation pending')
    directory = Path(mkdtemp(prefix='fusion-update-' + fields['version'] + '-', dir=setup))
    path = directory / EXECUTABLE
    with path.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    with locked_executable(path, fields):
        subprocess.Popen([str(path), '--after-exit', str(app.parent), str(os.getpid())],
                         cwd=directory, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)


class Download:
    """One bounded, cancellable Qt HTTP request chain. No partial data on disk."""
    def __init__(self, owner, done, *, check_only=False):
        from PySide6.QtCore import QTimer
        from PySide6.QtNetwork import QNetworkAccessManager

        self.manager = QNetworkAccessManager(owner)
        self.timeout = QTimer(owner)
        self.timeout.setSingleShot(True)
        self.timeout.timeout.connect(self.failed)
        self.done = done
        self.check_only = check_only
        self.reply = None

    def start(self):
        self.manifest = None
        self.timeout.start(45000)
        self.get(RELEASES + 'latest/download/' + MANIFEST, MANIFEST_LIMIT)

    def get(self, url, limit, redirects=0):
        from PySide6.QtCore import QUrl
        from PySide6.QtNetwork import QNetworkRequest

        check_url(url)
        if redirects > 5:
            raise ValueError('Too many redirects')
        request = QNetworkRequest(QUrl(url))
        request.setAttribute(QNetworkRequest.RedirectPolicyAttribute, QNetworkRequest.ManualRedirectPolicy)
        request.setTransferTimeout(10000)
        request.setRawHeader(b'Accept-Encoding', b'identity')
        request.setRawHeader(b'User-Agent', b'RGB-Fusion-Updater')
        self.data = bytearray()
        self.limit, self.redirects = limit, redirects
        self.reply = reply = self.manager.get(request)
        reply.setReadBufferSize(65536)
        reply.readyRead.connect(lambda: self.read(reply))
        reply.finished.connect(lambda: self.finished(reply))

    def read(self, reply):
        if reply is self.reply:
            self.data.extend(bytes(reply.readAll()))
            if len(self.data) > self.limit:
                self.failed()

    def cancel(self):
        self.timeout.stop()
        reply, self.reply = self.reply, None
        self.data, self.manifest = None, None
        if reply is not None:
            reply.abort()
            reply.deleteLater()

    def failed(self):
        self.cancel()
        self.done(False, None)

    def finished(self, reply):
        from PySide6.QtNetwork import QNetworkRequest, QNetworkReply

        self.read(reply)
        if reply is not self.reply:
            return
        self.reply = None
        reply.deleteLater()
        try:
            if reply.error() != QNetworkReply.NoError:
                raise OSError('Network unavailable')
            code = reply.attribute(QNetworkRequest.HttpStatusCodeAttribute)
            if code in (301, 302, 303, 307, 308):
                target = reply.attribute(QNetworkRequest.RedirectionTargetAttribute)
                if target is None or not target.isValid():
                    raise ValueError('Missing redirect')
                self.get(bytes(reply.url().resolved(target).toEncoded()).decode('ascii'), self.limit, self.redirects + 1)
                return
            if code != 200:
                raise ValueError('Unexpected update response')
            data = bytes(self.data)
            if self.manifest is None:
                fields = verify_manifest(data)
                if self.check_only:
                    result = fields['version']
                elif version(fields['version']) > version(VERSION):
                    self.manifest = data
                    self.get(asset_url(fields), fields['size'])
                    return
                else:
                    result = None
            else:
                fields = verify_manifest(self.manifest)
                verify_package(data, fields)
                result = (fields['version'], self.manifest, data)
        except (OSError, ValueError, RuntimeError, RecursionError, TypeError):
            self.failed()
            return
        self.cancel()
        self.done(True, result)


class Updates:
    def __init__(self, window, menu, app):
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QApplication
        from .language import localized as L
        from .resource_safety import path, read_settings

        self.window, self.app = window, app
        self.ready = self.download = None
        self.explicit_exit = self.manual = False
        self.title = L('RGB Fusion updates', 'Обновления RGB Fusion')
        self.check_text = L('Check for updates…', 'Проверить обновления…')
        self.action = menu.addAction(self.check_text, self.clicked)
        if app is None:
            # A checkout may inspect signed release metadata only, on request.
            QApplication.instance().aboutToQuit.connect(self.cancel)
            return
        self.menu = submenu = menu.addMenu(self.title + ' · ' + DISPLAY_VERSION)
        submenu.addAction(self.action)
        submenu.addSeparator()
        try:
            settings = read_settings(path())
        except (OSError, ValueError):
            settings = {'fusion_auto_check': False, 'fusion_auto_install': False}
        self.check = self.choice(submenu, settings, 'fusion_auto_check',
                                L('Check and download at startup', 'Проверять и скачивать при запуске'))
        self.install = self.choice(submenu, settings, 'fusion_auto_install',
                                  L('Install on exit', 'Устанавливать при выходе'))
        self.startup = QTimer(window)
        self.startup.setSingleShot(True)
        self.startup.timeout.connect(self.automatic)
        if self.check.isChecked():
            self.startup.start(2500)
        QApplication.instance().aboutToQuit.connect(self.quit)

    def choice(self, menu, settings, key, label):
        from .resource_safety import update
        from .language import localized as L

        action = menu.addAction(label)
        action.setCheckable(True)
        action.setChecked(settings.get(key, True) is True)

        def changed(checked):
            try:
                update({key: checked})
            except (OSError, ValueError):
                action.setChecked(not checked)
                self.window.status.setText(L('Cannot save update preferences.', 'Не удалось сохранить параметры обновлений.'))
                return
            if action is self.check:
                self.startup.stop()
                if not checked and self.download and self.download.reply is not None and not self.manual:
                    self.cancel()
            if self.ready:
                self.notice()

        action.triggered.connect(changed)
        return action

    def automatic(self):
        if self.check.isChecked() and not self.ready:
            self.begin(False)

    def begin(self, manual):
        from .language import localized as L

        self.manual = manual
        self.action.setText(L('Cancel update check', 'Отменить проверку обновлений'))
        try:
            if self.download is None:
                self.download = Download(self.window, self.completed, check_only=self.app is None)
            self.download.start()
        except (ImportError, OSError, RuntimeError, ValueError):
            self.completed(False, None)

    def cancel(self):
        if self.download:
            self.download.cancel()
        self.action.setText(self.check_text)

    def clicked(self):
        if self.app is not None:
            self.startup.stop()
        if self.ready:
            self.offer()
        elif self.download and self.download.reply is not None:
            self.cancel()
        else:
            self.begin(True)

    def completed(self, success, result):
        from .language import localized as L

        self.action.setText(self.check_text)
        if self.app is None and success:
            if version(result) > version(VERSION):
                message = L('RGB Fusion {0} is available. Update this source checkout with Git.',
                            'Доступен RGB Fusion {0}. Обновите эту рабочую копию через Git.').format(result)
            else:
                message = L('RGB Fusion {0} · No newer update available.',
                            'RGB Fusion {0} · Новых обновлений нет.').format(DISPLAY_VERSION)
            self.window.status.setText(message)
            self.window.log.append(message)
            return
        self.ready = result
        if result:
            self.action.setText(L('Install {0} and exit…', 'Установить {0} и выйти…').format(result[0]))
            self.notice()
            if self.manual:
                self.offer()
        elif self.manual:
            self.window.status.setText(L('No newer update available.', 'Новых обновлений нет.') if success else
                L('Could not download or verify the update. No changes were made.',
                  'Не удалось скачать или проверить обновление. Приложение не изменено.'))

    def notice(self):
        from .language import localized as L

        text = (L('RGB Fusion {0} will install on exit. Manage updates in Help.',
                  'RGB Fusion {0} установится при выходе. Настройки обновлений в меню «Справка».')
                if self.install.isChecked() else
                L('RGB Fusion {0} is ready. Open Help to install.', 'RGB Fusion {0} загружено. Установка в меню «Справка».'))
        self.window.log.append(text.format(self.ready[0]))
        if not self.window.busy:
            self.window.status.setText(text.format(self.ready[0]))

    def offer(self):
        from PySide6.QtWidgets import QMessageBox
        from .language import localized as L

        w = self.window
        def busy():
            return w.busy or w.contact_saving or w.mamma_pending or getattr(w, '_preview_export', None) is not None
        if busy():
            w.log.append(L('Finish processing before installing.', 'Дождитесь окончания обработки перед установкой.'))
            return
        question = L('Close RGB Fusion and install {0} now? Save your project before closing.',
                     'Закрыть RGB Fusion и установить {0} сейчас? Перед выходом сохраните проект.')
        if (QMessageBox.question(w, self.title, question.format(self.ready[0]),
                                 QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes and not busy()):
            self.explicit_exit = True
            if not w.close():
                self.explicit_exit = False

    def quit(self):
        self.startup.stop()
        self.cancel()
        if self.ready and (self.explicit_exit or self.install.isChecked()):
            try:
                launch(self.app, *self.ready[1:])
            except (OSError, ValueError, RuntimeError):
                self.window.log.append('Could not start the verified update.')
            self.ready = None


def attach(window):
    """Reserve automatic downloads and patch installation for offline builds."""
    import sys
    from .paths import ROOT
    from PySide6.QtWidgets import QMenu

    if os.name != 'nt' or any(arg.startswith('--smoke-') for arg in sys.argv):
        return
    installed = (ROOT.name.lower() == 'app' and (ROOT/'.setup/offline-weights.json').is_file()
                 and (ROOT.parent/'RGB Fusion.exe').is_file())
    for menu in window.menuBar().findChildren(QMenu):
        if window.check_system_action in menu.actions():
            menu.addSeparator()
            window.fusion_updates = Updates(window, menu, ROOT if installed else None)
            return
