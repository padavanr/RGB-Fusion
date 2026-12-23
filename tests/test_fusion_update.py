"""Use a small synthetic ZIP and the real updater. Do not touch the live installation."""
from hashlib import sha256
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from tools import package_fusion_update as package


class PackageTests(unittest.TestCase):
    def test_update_version_matches_installed_package(self):
        from mocap import __build__, __version__
        channel = package.channel
        self.assertEqual(__version__, channel.DISPLAY_VERSION)
        self.assertEqual(len(channel.version(__version__)), 3)
        if __build__ == '5.1.3a':
            self.assertEqual((__version__, channel.VERSION), ('5.1.3', '5.1.4'))
            self.assertGreater(channel.version(channel.VERSION), channel.version(__version__))
            with self.assertRaises(ValueError):
                channel.asset_url(dict(version=channel.VERSION))
        else:
            self.assertEqual(__build__, __version__)
            self.assertEqual(__version__, channel.VERSION)

    def test_strict_module_list(self):
        for path in ('../mocap/a.py', 'App/mocap/a.py', 'mocap/../config/a.py',
                     'mocap/runtime_registry.py', 'mocap/Retarget/x.py', 'mocap/con.py',
                     'mocap/a.py:ads', 'mocap/evil.py.exe', 'models/a.py', 'mocap/other.py/secret.py'):
            with self.subTest(path=path), self.assertRaises(ValueError):
                list(package.source_paths([path]))
        with self.assertRaises(ValueError):
            list(package.source_paths(['mocap/a.py', r'mocap\A.py']))


@unittest.skipUnless(os.name == 'nt', 'The offline update is a Windows executable')
class UpdateTests(unittest.TestCase):
    FIRST, NEW, LAST = 'mocap/a.py', 'mocap/new.py', 'mocap/retarget/b.py'
    TARGETS = (FIRST, NEW, LAST)
    ORIGINAL, CURRENT = b'value = 1\n', b'value = 2\n'

    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        work = Path(temp.name)
        source = work / 'source'
        cls.exe = work / 'update.exe'
        # Windows can briefly retain an image lock after the last process exits.
        # Let the normal directory cleanup report a persistent lock.
        def release_test_executable():
            for _ in range(20):
                try:
                    cls.exe.unlink(missing_ok=True)
                    return
                except PermissionError:
                    time.sleep(.05)
        cls.addClassCleanup(release_test_executable)
        archive = work / 'test.zip'
        pins = {k: sha256(cls.ORIGINAL).hexdigest() for k in package.PINS}
        cls.base = {k: cls.ORIGINAL for k in pins}
        cls.base.update({'App/' + k: cls.ORIGINAL for k in (cls.FIRST, cls.LAST, 'mocap/same.py')})
        with ZipFile(archive, 'w') as z:
            for name, data in cls.base.items():
                z.writestr(package.PREFIX + name, data)
        inventory = ''.join(f'{sha256(cls.base[name]).hexdigest()}  {name[4:]}\n'
                            for name in sorted(cls.base) if name.startswith('App/mocap/'))
        for path in cls.TARGETS + ('mocap/same.py',):
            (source / path).parent.mkdir(exist_ok=True, parents=True)
            (source / path).write_bytes(cls.CURRENT if path in cls.TARGETS else cls.ORIGINAL)
        with patch.object(package, 'PINS', pins), patch.object(package, 'CODE_PIN', sha256(inventory.encode()).hexdigest()):
            cls.count = package.build(archive, cls.TARGETS + ('mocap/same.py',), cls.exe, source)
            package.payload(archive, cls.TARGETS, work / 'payload.zip', source)
        with ZipFile(work / 'payload.zip') as z:
            cls.identity = sha256(z.read('manifest')).hexdigest()

    def setUp(self):
        temp = TemporaryDirectory(prefix='Fusion ! Тест ')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.app = self.root / 'App'
        self.setup = self.app / '.setup'
        self.pending = self.setup / 'git-sync.pending'
        self.backup = self.setup / ('fusion-backup-' + self.identity[:16])
        for name, data in self.base.items():
            path = self.root / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
        self.user = ['config/local.json', 'models/local.pt', 'projects/take/result', 'cache/test']
        for name in self.user:
            path = self.app / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(b'private')

    def update(self, mode='--apply', success=True):
        result = subprocess.run([self.exe, mode, self.root], capture_output=True, encoding='utf-8', timeout=15)
        self.assertEqual(result.returncode, 0 if success else 1, (result.stdout, result.stderr))
        for name in self.user:
            self.assertEqual((self.app / name).read_bytes(), b'private')

    def test_interactive_plan_matches_the_files_installed(self):
        def counts():
            result = subprocess.run([self.exe, '--check', self.root], capture_output=True,
                                    encoding='utf-8', timeout=15, check=True)
            import re
            return list(map(int,re.findall(r'\d+',result.stdout.splitlines()[0])))
        self.assertEqual(counts(),[3,1,2])
        self.assertFalse(self.backup.exists())
        self.update()
        self.assertEqual(counts(),[3,0,0])

    def test_foreign_pending_stays_intact(self):
        marker = b'RGB Fusion Update unknown\nApp/mocap/a.py\n'
        self.pending.write_bytes(marker)
        self.update('--check',success=False)
        self.update(success=False)
        self.assertEqual(self.pending.read_bytes(),marker)
        self.assertFalse(self.backup.exists())
        self.assertEqual((self.app / self.FIRST).read_bytes(), self.ORIGINAL)

    def test_check_apply_and_repeat(self):
        self.assertEqual(self.count, 3)
        before = set(self.root.rglob('*'))
        self.update('--check')
        self.assertEqual(set(self.root.rglob('*')), before)
        self.update()
        self.update()
        for name in self.TARGETS:
            self.assertEqual((self.app / name).read_bytes(), self.CURRENT)
        self.assertEqual([f.read_bytes() for f in self.backup.iterdir()], [self.ORIGINAL] * 2)
        self.assertFalse(self.pending.exists())

    def test_unknown_install_and_changes_refused_before_any_swap(self):
        for path in (self.root / 'RGB Fusion.exe', self.app / self.LAST, self.app / self.NEW, self.pending):
            with self.subTest(name=path.name):
                path.write_bytes(b'custom')
                self.update(success=False)
                self.assertEqual(path.read_bytes(), b'custom')
                self.assertEqual((self.app / self.FIRST).read_bytes(), self.ORIGINAL)
                if path in (self.pending, self.app / self.NEW):
                    path.unlink()
                else:
                    path.write_bytes(self.ORIGINAL)

    def test_running_app_and_bootstrap(self):
        import msvcrt
        with (self.setup / 'app.lock').open('wb') as lock:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            self.update(success=False)
        with (self.setup / 'offline-launch.log').open('wb'):
            self.update(success=False)
        self.assertFalse(self.pending.exists())
        self.assertEqual((self.app / self.FIRST).read_bytes(), self.ORIGINAL)

    def test_rollback_on_locked_last_module(self):
        # A Windows handle that allows reads but denies replacement fails after the earlier swaps.
        with (self.app / self.LAST).open('rb'):
            self.update(success=False)
        self.assertTrue(self.backup.is_dir())
        self.assertFalse(self.pending.exists())
        self.assertEqual((self.app / self.FIRST).read_bytes(), self.ORIGINAL)
        self.assertFalse((self.app / self.NEW).exists())
        self.update()

    def test_resume_after_interrupted_install(self):
        self.update()
        (self.app / self.LAST).write_bytes(self.ORIGINAL)
        marker = 'RGB Fusion Update ' + self.identity + '\n' + ''.join('App/' + n + '\n' for n in self.TARGETS)
        self.pending.write_bytes(marker.encode())
        self.update('--check')
        self.assertTrue(self.pending.exists())
        self.update()
        self.assertFalse(self.pending.exists())
        self.assertEqual((self.app / self.LAST).read_bytes(), self.CURRENT)

    def test_junction_and_hard_link(self):
        import _winapi
        target = self.app / self.LAST
        os.link(target, self.root / 'extra')
        self.update(success=False)
        (self.root / 'extra').unlink()
        outside = self.root / 'outside'
        target.parent.rename(outside)
        _winapi.CreateJunction(str(outside), str(target.parent))
        self.update(success=False)
        self.assertEqual((outside / target.name).read_bytes(), self.ORIGINAL)
        self.assertEqual((self.app / self.FIRST).read_bytes(), self.ORIGINAL)
