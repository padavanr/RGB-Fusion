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
import time
from urllib.parse import urlsplit


from . import __version__ as DISPLAY_VERSION

# Installed 5.1.x clients compare three integers and resolve the same numeric tag.
VERSION = '5.1.6'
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

    def start_package(self, manifest):
        """Fetch only the exact signed release accepted by the user."""
        fields = verify_manifest(manifest)
        url = asset_url(fields)
        self.manifest = manifest
        self.timeout.start(45000)
        self.get(url, fields['size'])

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
                    result = data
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


def make_update_dialog(window, available_version):
    """Render the approved native Qt prompt; it never downloads or installs anything."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget
    from .language import localized as L
    from .paths import ROOT
    from .theme import set_appearance_style, ui_px as px

    version(available_version)
    dialog = QDialog(window)
    dialog.setObjectName('fusionUpdateOffer')
    dialog.setWindowTitle(L('RGB Fusion update', 'Обновление RGB Fusion'))
    box = QVBoxLayout(dialog)
    box.setContentsMargins(0, 0, 0, 0)
    box.setSpacing(0)
    # Pixel dimensions here are logical Qt pixels; app UI scale is independent of device DPI.
    width = px(510)
    if dialog.screen() is not None:
        width = min(width, max(280, dialog.screen().availableGeometry().width() - 40))
    dialog.setFixedWidth(width)

    def label(text, style='', *, wrap=False):
        result = QLabel(text)
        result.setWordWrap(wrap)
        if style:
            set_appearance_style(result, style)
        return result

    header = QFrame()
    header.setObjectName('updateHeader')
    header.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    set_appearance_style(header, 'QFrame#updateHeader {background:#292929; border-bottom:1px solid #191919;}')
    top = QHBoxLayout(header)
    top.setContentsMargins(px(20), px(12), px(20), px(12))
    top.setSpacing(px(10))
    icon = label('')
    pixmap = QPixmap(str(ROOT / 'assets' / 'fusion.svg'))
    if not pixmap.isNull():
        icon.setPixmap(pixmap.scaled(px(25), px(25), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        top.addWidget(icon)
    top.addWidget(label('RGB Fusion', 'font-size:14px;font-weight:600;color:#ededed;'))
    top.addStretch()
    box.addWidget(header)
    content = QWidget()
    body = QVBoxLayout(content)
    body.setContentsMargins(px(22), px(17), px(22), 0)
    body.setSpacing(0)
    box.addWidget(content)
    body.addWidget(label(L('Update available', 'Доступно обновление'),
                         'font-size:23px;font-weight:600;color:#ededed;', wrap=True))
    body.addSpacing(px(4))
    body.addWidget(label(L('Installed package: {0}    →    Available: {1}',
                           'Установлен пакет {0}    →    Доступен {1}').format(VERSION, available_version),
                         'color:#a0a0a0;font-size:13px;', wrap=True))
    body.addSpacing(px(16))
    card = QFrame()
    card.setObjectName('editor')
    notes = QVBoxLayout(card)
    notes.setContentsMargins(px(14), px(11), px(14), px(13))
    notes.setSpacing(px(6))
    notes.addWidget(label(L('What’s new', 'Что нового'), 'font-size:14px;font-weight:600;color:#ededed;'))
    # Schema 1 has no notes. The numeric signed tag alone determines this URL.
    link = label('<a href="' + RELEASES + 'tag/v' + available_version + '">' +
                 L('View release notes on GitHub', 'Посмотреть изменения на GitHub') + '</a>', wrap=True)
    link.setObjectName('updateNotes')
    link.setTextInteractionFlags(Qt.TextBrowserInteraction)
    link.setOpenExternalLinks(True)
    notes.addWidget(link)
    body.addWidget(card)
    body.addSpacing(px(13))
    body.addWidget(label(L('Save your project. Fusion will close to install the update.',
                           'Сохраните проект: для установки Fusion закроется.'),
                         'color:#b8b8b8;font-size:12px;', wrap=True))
    buttons = QHBoxLayout()
    buttons.setContentsMargins(px(22), px(16), px(22), px(18))
    buttons.setSpacing(px(8))
    buttons.addStretch()
    later = QPushButton(L('Later', 'Отложить'))
    later.setObjectName('updateLater')
    later.setMinimumSize(px(100), px(33))
    later.setToolTip(L('Remind me at startup after 24 hours.', 'Напомнить при запуске не раньше чем через сутки.'))
    later.setAutoDefault(False)
    later.setDefault(True)
    later.clicked.connect(dialog.reject)
    now = QPushButton(L('Update now', 'Обновить сейчас'))
    now.setObjectName('updateNow')
    now.setMinimumSize(px(148), px(33))
    now.setAutoDefault(True)
    set_appearance_style(now, 'QPushButton {background:#33ebe0;border-color:#33ebe0;color:#080c20;font-weight:600;}'
                              'QPushButton:hover {background:#6af4ec;} QPushButton:pressed {background:#1ec7bd;}'
                              'QPushButton:focus {border-color:#8184ff;}')
    now.clicked.connect(dialog.accept)
    buttons.addWidget(later)
    buttons.addWidget(now)
    box.addLayout(buttons)
    # Large system DPI plus a large app scale can exceed the available desktop.
    # Scroll only the text; keep the two choices visible at the bottom.
    if dialog.screen() is not None:
        max_height = max(200, dialog.screen().availableGeometry().height() - 48)
        needed = max(box.sizeHint().height(), box.heightForWidth(width))
        if needed > max_height:
            box.removeWidget(content)
            scroll = QScrollArea()
            scroll.setObjectName('updateContentScroll')
            scroll.setFrameShape(QFrame.NoFrame)
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            scroll.setWidget(content)
            box.insertWidget(1, scroll, 1)
            dialog.setFixedHeight(max_height)

    dialog.setTabOrder(later, now)
    later.setFocus(Qt.OtherFocusReason)
    return dialog

class Updates:
    def __init__(self, window, menu, app):
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QApplication
        from .language import localized as L
        from .resource_safety import path, read_settings

        self.window, self.app = window, app
        self.download = self.ready = self.candidate = self.approved = self.dialog = self.lease = None
        self.manual = self.explicit_exit = self.closed = False
        self.generation = 0
        self.deferred = {}
        self.title = L('RGB Fusion updates', 'Обновления RGB Fusion')
        self.check_text = L('Check for updates…', 'Проверить обновления…')
        self.action = menu.addAction(self.check_text, self.clicked)
        if app is None:
            # A checkout can only inspect signed metadata, explicitly from Help.
            QApplication.instance().aboutToQuit.connect(self.cancel)
            return
        self.menu = submenu = menu.addMenu(self.title + ' · ' + DISPLAY_VERSION)
        submenu.addAction(self.action)
        submenu.addSeparator()
        try:
            settings = read_settings(path())
        except (OSError, ValueError):
            settings = {'fusion_auto_check': False}
        self.deferred = settings.get('fusion_update_deferred', {})
        # Intentionally ignore the legacy fusion_auto_install setting, including True.
        self.check = submenu.addAction(L('Check for updates at startup', 'Проверять обновления при запуске'))
        self.check.setCheckable(True)
        self.check.setChecked(settings.get('fusion_auto_check', True) is True)
        self.check.triggered.connect(self.toggle)
        # Closing a window may not immediately quit the application (child tools,
        # tests, rejected close events). Never leave a request alive on such a close.
        from PySide6.QtCore import QEvent, QObject
        owner = self
        class Lifetime(QObject):
            def eventFilter(self, obj, event):
                if not owner.closed:
                    closing = event.type() == QEvent.Close and not owner.explicit_exit
                    reopened = event.type() == QEvent.Show and owner.explicit_exit
                    if closing or reopened:
                        owner.startup.stop()
                        owner.idle.stop()
                        owner.candidate = None
                        owner.cancel()
                        owner.dismiss()
                return False
        self.lifetime = Lifetime(window)
        self.startup = QTimer(window)
        self.startup.setSingleShot(True)
        self.startup.timeout.connect(self.automatic)
        self.idle = QTimer(window)
        self.idle.setSingleShot(True)
        self.idle.timeout.connect(self.offer)
        window.installEventFilter(self.lifetime)
        if self.check.isChecked():
            self.startup.start(2500)
        QApplication.instance().aboutToQuit.connect(self.quit)

    def toggle(self, checked):
        from .language import localized as L
        from .resource_safety import update
        try:
            update({'fusion_auto_check': checked})
        except (OSError, ValueError):
            self.check.setChecked(not checked)
            self.status(L('Cannot save update preferences.', 'Не удалось сохранить параметры обновлений.'))
            return
        if not checked and not self.manual and self.approved is None:
            self.startup.stop()
            self.idle.stop()
            self.cancel()
            self.candidate = None
            self.dismiss()

    def status(self, text):
        self.window.status.setText(text)
        self.window.log.append(text)

    def automatic(self):
        if not self.closed and self.check.isChecked() and not (self.download or self.dialog or self.candidate):
            self.begin(False)

    def begin(self, manual):
        from .language import localized as L
        if self.closed or self.download is not None:
            return
        self.manual = manual
        self.action.setText(L('Cancel update check', 'Отменить проверку обновлений'))
        self.request()

    def request(self, manifest=None):
        self.generation += 1
        token = self.generation
        def done(ok, result):
            if token == self.generation and not self.closed:
                self.completed(ok, result)
        try:
            self.download = Download(self.window, done, check_only=True)
            if manifest is None:
                self.download.start()
            else:
                self.download.start_package(manifest)
        except (ImportError, OSError, RuntimeError, ValueError):
            done(False, None)

    def end_request(self):
        self.generation += 1
        request, self.download = self.download, None
        if request is not None:
            request.cancel()
            request.manager.deleteLater()
            request.timeout.deleteLater()
        self.action.setText(self.check_text)

    def cancel(self):
        self.end_request()
        self.approved = self.ready = None
        self.explicit_exit = False
        self.release_lease()

    def release_lease(self):
        if self.lease is not None:
            self.lease.unlock()
            self.lease = None

    def dismiss(self):
        dialog, self.dialog = self.dialog, None
        if dialog is not None:
            dialog.reject()
            dialog.deleteLater()

    def clicked(self):
        if self.closed:
            return
        if self.app is not None:
            self.startup.stop()
            self.idle.stop()
        if self.dialog is not None:
            self.dialog.raise_()
            return
        if self.download is not None:
            if not self.manual and self.approved is None:
                self.manual = True  # Share the already running metadata request.
            else:
                self.cancel()
            return
        self.manual = True
        if self.candidate:
            self.offer()
        else:
            self.begin(True)

    def is_deferred(self, number):
        memo = self.deferred
        return (isinstance(memo, dict) and memo.get('version') == number and
                type(memo.get('until')) is int and time.time() < memo['until'])

    def postpone(self, number):
        from .language import localized as L
        from .resource_safety import update
        self.deferred = {'version': number, 'until': int(time.time()) + 86400}
        try:
            update({'fusion_update_deferred': self.deferred})
        except (OSError, ValueError):
            self.status(L('Postponed for this session. Could not save the reminder.',
                          'Отложено на этот сеанс. Не удалось сохранить срок напоминания.'))

    def busy(self):
        from PySide6.QtWidgets import QApplication
        w = self.window
        return (any(getattr(w, key, False) for key in ('busy', 'mamma_pending', 'contact_saving'))
                or getattr(w, 'character_process', None) is not None
                or getattr(w, '_preview_export', None) is not None
                or any(widget.isVisible() and widget is not w and widget is not self.dialog
                       and (widget.isModal() or widget.parentWidget() is w)
                       for widget in QApplication.topLevelWidgets())
                or QApplication.activeModalWidget() not in (None, self.dialog))

    def unsafe_to_close(self):
        # The main closeEvent may cancel jobs and only saves the view. There is no
        # universal dirty marker: require a blank workspace, not a guessed save.
        w = self.window
        return (self.busy() or w.isWindowModified()
                or any(getattr(w, key, None) is not None for key in ('video_path', 'project', 'workspace_root'))
                or bool(getattr(w, 'characters', None))
                or any(info.get('unsaved') for info in getattr(w, 'contact_tracks', {}).values()))

    def warn_not_idle(self):
        from .language import localized as L
        self.status(L('Update not installed. Finish your tasks, save any open project, choose File → New Project, then check again in Help.',
                      'Обновление не установлено. Завершите задачи, сохраните открытый проект, выберите «Файл → Новый проект» и повторите проверку в «Справке».'))

    def completed(self, success, result):
        from .language import localized as L
        if self.closed:
            return
        accepted = self.approved
        self.end_request()
        if not success:
            self.cancel()
            if self.manual or accepted:
                self.status(L('Could not download or verify the update. No changes were made.',
                              'Не удалось скачать или проверить обновление. Приложение не изменено.'))
            return
        if accepted is not None:
            try:
                number, manifest, data = result
                fields = verify_manifest(accepted)
                if manifest != accepted or number != fields['version']:
                    raise ValueError('Package differs from approved update')
                verify_package(data, fields)
            except (TypeError, KeyError, ValueError, OSError):
                self.completed(False, None)
                return
            if self.unsafe_to_close():
                self.cancel()
                self.warn_not_idle()
                return
            self.ready = result
            self.explicit_exit = True
            if not self.window.close():  # Never arm a later, unrelated quit after a veto.
                self.cancel()
            return
        try:
            fields = verify_manifest(result)
            number = fields['version']
            newer = version(number) > version(VERSION)
        except (ValueError, KeyError, TypeError, OSError):
            self.completed(False, None)
            return
        if not newer:
            if self.manual:
                self.status(L('No newer update available.', 'Новых обновлений нет.'))
        elif self.app is None:
            self.status(L('RGB Fusion {0} is available. Update this source checkout with Git.',
                          'Доступен RGB Fusion {0}. Обновите эту рабочую копию через Git.').format(number))
        elif self.manual or not self.is_deferred(number):
            self.candidate = result
            self.offer()

    def offer(self):
        from .language import localized as L
        if self.closed or self.app is None or self.candidate is None or self.dialog is not None:
            return
        if self.busy():
            if self.manual:
                self.warn_not_idle()
            else:
                self.idle.start(2500)
            return
        manifest = self.candidate
        number = verify_manifest(manifest)['version']
        if not self.manual and (not self.check.isChecked() or self.is_deferred(number)):
            self.candidate = None
            return
        self.dialog = dialog = make_update_dialog(self.window, number)
        def finished(code):
            if self.dialog is not dialog:
                return
            self.dialog = None
            dialog.deleteLater()
            if self.closed:
                return
            if not code:
                self.candidate = None
                self.postpone(number)
            elif self.unsafe_to_close():
                self.warn_not_idle()
            else:
                from PySide6.QtCore import QLockFile
                # Main bootstrap / installer also retain independent OS app locks.
                lease = QLockFile(str(self.app / '.setup' / 'fusion-update-request.lock'))
                lease.setStaleLockTime(0)
                if not lease.tryLock(0):
                    self.status(L('The update is already in progress or the installation folder is not writable.',
                                  'Обновление уже выполняется или папка установки недоступна для записи.'))
                    return
                self.lease, self.approved = lease, manifest
                self.action.setText(L('Cancel update download', 'Отменить загрузку обновления'))
                self.request(manifest)
        dialog.finished.connect(finished)
        dialog.open()

    def quit(self):
        if self.closed:
            return
        self.closed = True
        self.startup.stop()
        self.idle.stop()
        package = self.ready if self.explicit_exit and self.approved is not None else None
        self.dismiss()
        self.end_request()
        self.explicit_exit = False
        self.candidate = self.ready = self.approved = None
        try:
            if package:
                launch(self.app, *package[1:])
        except (OSError, ValueError, RuntimeError):
            self.window.log.append('Could not start the verified update.')
        finally:
            self.release_lease()



def attach(window):
    """Limit startup prompts and explicitly approved installations to offline builds."""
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
