"""Recover derived preview caches and keep the preview thread usable after I/O errors."""
import hashlib
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile
import numpy as np
from PySide6.QtWidgets import QApplication
from mocap import preview_data as mod

class PreviewCacheStability(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.p = Path(self.tmp.name) / 'tracking.npz'
        self.a = np.arange(80, dtype=np.float32).reshape(20, 4)
        np.savez_compressed(self.p, boxes=self.a, observed=np.ones(20, bool))
        self.original = hashlib.sha256(self.p.read_bytes()).hexdigest()

    def read(self):
        value = mod.mapped_array(self.p, 'boxes')
        try:
            np.testing.assert_array_equal(value[:], self.a)
            self.assertEqual(hashlib.sha256(self.p.read_bytes()).hexdigest(), self.original)
            return value.path
        finally:
            value.close()

    def test_truncated_derived_cache_recovers(self):
        target = self.read()
        target.write_bytes(target.read_bytes()[:128])
        self.read(); self.read()
        self.assertEqual(list(target.parent.glob('*.partial')), [])

    def test_invalid_header_recovers(self):
        target = self.read(); target.write_bytes(b'broken'); self.read()

    def test_valid_cache_reused(self):
        target = self.read(); stamp = target.stat().st_mtime_ns
        self.read(); self.assertEqual(target.stat().st_mtime_ns, stamp)

    def test_cancelled_repair_does_not_replace_cache(self):
        target = self.read(); target.write_bytes(b'broken'); n = [0]
        def cancel():
            n[0] += 1
            return n[0] >= 3
        with self.assertRaises(mod.LoadCancelled):
            mod.mapped_array(self.p,'boxes',cancel)
        self.assertEqual(target.read_bytes(),b'broken')
        self.assertEqual(list(target.parent.glob('*.partial')), [])
        self.read()

    def test_truncated_original_never_publishes_invalid_cache(self):
        with zipfile.ZipFile(self.p, 'w') as archive:
            archive.writestr('boxes.npy', b'bad')
        with self.assertRaises(ValueError):
            mod.mapped_array(self.p, 'boxes')
        self.assertEqual(list(self.p.parent.rglob('*.npy')), [])
        self.assertEqual(list(self.p.parent.rglob('*.partial')), [])

    def test_qthread_recovers_after_io_error_and_corrupt_derived_cache(self):
        app = QApplication.instance() or QApplication([])
        target = self.read(); target.write_bytes(target.read_bytes()[:128])
        loader = mod.PreviewDataLoader(); ready = []; failed = []
        loader.ready.connect(lambda g,r:ready.append((g,r)))
        loader.failed.connect(lambda g,e:failed.append((g,e)))
        def wait_until(predicate):
            deadline = time.monotonic() + 10
            while not predicate() and time.monotonic() < deadline:
                app.processEvents();time.sleep(.01)
            app.processEvents();self.assertTrue(predicate())
        loader.start()
        try:
            with patch.object(mod, 'project_signature', side_effect=PermissionError('locked project signature')):
                gen = loader.request(self.p.parent)
                wait_until(lambda: bool(failed) or not loader.isRunning())
                self.assertEqual(len(failed), 1)
                self.assertEqual(failed[0][0], gen)
                self.assertTrue(loader.isRunning())
            gen = loader.request(self.p.parent)
            wait_until(lambda: bool(ready))
            self.assertEqual(ready[0][0], gen)
            np.testing.assert_array_equal(ready[0][1].arrays['boxes'][:], self.a)
            self.assertEqual(len(failed), 1)
        finally:
            loader.stop();self.assertTrue(loader.wait(2000));app.processEvents()
            for _, value in ready:value.close()

if __name__ == '__main__':unittest.main(verbosity=2)
