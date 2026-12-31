"""Offscreen CPU Lite UI orchestration tests using real, model-free subprocesses."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest

try:
    os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
    from PySide6.QtWidgets import QApplication, QMainWindow
    from PySide6.QtCore import QTimer
    from mocap.cpu_capture_ui import CpuCaptureDialog, attach
    from mocap.device_capabilities import MODEL_SIZE
    QT=True
except ImportError:
    QT=False


WORKER="""import argparse,json,sys,time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--video')
p.add_argument('--model')
p.add_argument('--out')
p.add_argument('--export-bvh')
p.add_argument('--start-frame')
p.add_argument('--frames')
p.add_argument('--json-progress',action='store_true')
a=p.parse_args()
f=Path(a.out)
def emit(phase,n,t):
 print(json.dumps({'event':'progress','phase':phase,'current':n,'total':t}),flush=True)
emit('capture' if a.video else 'bvh',1,5)
if a.video:
 if 'slow' in a.video: time.sleep(20)
 time.sleep(.15)
 f.write_text('reject' if 'reject' in a.video else 'pose')
else:
 time.sleep(.15)
 if Path(a.export_bvh).read_text()=='reject':
  print('Missing poses',file=sys.stderr); sys.exit(1)
 f.write_text('BVH fixture')
emit('capture' if a.video else 'bvh',5,5)
print(json.dumps({'event':'result','result':{'frames':5,'decoded':5}}),flush=True)
"""


@unittest.skipUnless(QT,'PySide6 unavailable')
class CpuLiteUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp=TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        pkg=self.root/'mocap'; pkg.mkdir()
        (pkg/'__init__.py').touch(); (pkg/'device_capabilities.py').write_text(WORKER,encoding='utf8')
        self.dialog=CpuCaptureDialog(root=self.root,home=self.root)
        # A controlled fake CLI is tested in a separate real subprocess. This
        # is deliberately NOT testing MediaPipe or pretending these files are BVH.
        self.dialog.python=Path(sys.executable)
        self.addCleanup(self.dialog.close)
        model=self.root/'model.task'
        with model.open('wb') as f: f.truncate(MODEL_SIZE)
        self.dialog.model.setText(str(model))
        self.out=self.root/'test.bvh'
        self.dialog.output_edit.setText(str(self.out))

    def video(self,name='video.mp4'):
        path=self.root/name; path.touch()
        self.dialog.source.setText(str(path))

    def spin_until(self,predicate,timeout=6.):
        limit=time.monotonic()+timeout
        while not predicate() and time.monotonic()<limit:
            self.app.processEvents()
            time.sleep(.01)
        self.app.processEvents()
        self.assertTrue(predicate(),self.dialog.log.toPlainText())

    def test_async_capture_export_success_and_timers(self):
        self.video()
        ticks=[]
        timer=QTimer(self.dialog); timer.setInterval(10)
        timer.timeout.connect(lambda:ticks.append(1)); timer.start()
        self.dialog.begin()
        self.assertIsNotNone(self.dialog.worker)
        self.spin_until(lambda:self.dialog.worker is None)
        self.assertGreater(len(ticks),4)
        timer.stop()
        self.assertTrue(self.out.is_file() and self.out.with_suffix('.npz').is_file())
        self.assertTrue(self.dialog.folder_button.isEnabled())
        self.assertEqual(self.dialog.progress.value(),100)
        self.assertEqual(list(self.root.glob('.cpu-lite-*')),[])

    def test_cancel_only_own_worker_leaves_no_files(self):
        self.video('slow.mp4'); self.dialog.begin()
        self.spin_until(lambda:self.dialog.progress.maximum()==5)
        self.dialog.cancel()
        self.spin_until(lambda:self.dialog.worker is None)
        self.assertFalse(self.out.exists() or self.out.with_suffix('.npz').exists())
        self.assertEqual(list(self.root.glob('.cpu-lite-*')),[])

    def test_failed_bvh_retains_raw_capture(self):
        self.video('reject.mp4'); self.dialog.begin()
        self.spin_until(lambda:self.dialog.worker is None)
        self.assertFalse(self.out.exists())
        self.assertEqual(self.out.with_suffix('.npz').read_text(),'reject')
        self.assertIn('Missing poses',self.dialog.log.toPlainText())

    def test_export_from_existing_npz_without_model(self):
        self.dialog.mode.setCurrentIndex(1)
        source=self.root/'capture.npz'; source.write_text('pose')
        self.dialog.model.clear()
        self.dialog.source.setText(str(source)); self.dialog.output_edit.setText(str(self.out))
        self.dialog.start_frame.setValue(2); self.dialog.frame_count.setValue(5)
        self.dialog.begin()
        self.spin_until(lambda:self.dialog.worker is None)
        self.assertTrue(self.out.is_file())
        self.assertEqual(source.read_text(),'pose')
        self.assertFalse(self.out.with_suffix('.npz').exists())

    def test_existing_file_refused_and_race_never_overwrites(self):
        self.video(); self.out.write_bytes(b'owner')
        self.dialog.begin()
        self.assertIsNone(self.dialog.worker)
        self.assertEqual(self.out.read_bytes(),b'owner')
        self.out.unlink()
        self.dialog.begin()
        self.out.write_bytes(b'late owner')
        self.spin_until(lambda:self.dialog.worker is None)
        self.assertEqual(self.out.read_bytes(),b'late owner')
        self.assertTrue(self.out.with_suffix('.npz').is_file())

    def test_bad_model_size_no_worker(self):
        self.video(); Path(self.dialog.model.text()).write_bytes(b'invalid')
        self.dialog._refresh()
        self.assertFalse(self.dialog.start_button.isEnabled())
        self.dialog.begin()
        self.assertIsNone(self.dialog.worker)
        self.assertFalse(self.out.exists())

    def test_explicit_cpu_menu_not_default_main_pipeline(self):
        window=QMainWindow(); self.addCleanup(window.close)
        window.busy=True; attach(window)
        window.cpu_lite_action.trigger()
        self.assertFalse(hasattr(window,'cpu_lite_dialog'))
        window.busy=False; window.cpu_lite_action.trigger()
        self.assertIsInstance(window.cpu_lite_dialog,CpuCaptureDialog)
        window.cpu_lite_dialog.reject()


if __name__=='__main__': unittest.main()
