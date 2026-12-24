"""Standalone or drop inside Fusion's tests/. Uses Qt offscreen. No network/inference."""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication
from shiboken6 import isValid
from mocap import language
from mocap.gui import MainWindow
from mocap.review_split import SplitReview
from mocap.viewport import MotionView

app=QApplication.instance() or QApplication([])

def flush():
    for _ in range(4): app.processEvents()
    QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)
    app.processEvents()

class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.home=Path(tempfile.mkdtemp(dir=os.environ.get('RGB_MOCAP_DATA') or None))
        self.v=MotionView()
        self.v.resize(450,360)
        self.review=SplitReview(self.v)
        self.review.resize(920,360)
        self.review.show()
        flush()
        self.addCleanup(self.finish)
    def finish(self):
        self.review.set_enabled(False)
        self.v.set_motion(None)
        self.review.close()
        self.review.deleteLater()
        flush()
        for p in self.home.iterdir():
            if p.name in ('a.npy','b.npy'): p.unlink()
        self.home.rmdir()

    def load(self,name='a',length=17):
        xyz=np.zeros((length,22,3),dtype='float32')
        xyz[:,:,1]=np.linspace(.1,1.8,22)
        xyz[:,0,0]=np.arange(length)*.03
        xyz[:,:,2]=np.linspace(0, .45,22)
        path=self.home/(name+'.npy')
        np.save(path,xyz)
        xyz=np.load(path,mmap_mode='r')
        self.v.index=0
        self.v.set_motion(xyz,dict(floor=0.,height=1.7,span=1.8,center=np.array([.1,.8,0.])), path)
        self.v.show_bones=False;self.v.show_faces=False
        return path,xyz
    def test_seek_open_close_reopen_replace_unload(self):
        path,a=self.load()
        checksum=hashlib.sha256(path.read_bytes()).digest()
        self.v.set_view('Front')
        self.review.set_enabled(True)
        s=self.review.companion
        flush()
        self.assertEqual((self.v.view_name,s.view_name),('Front','Right'))
        self.assertNotEqual(self.v.yaw,s.yaw)
        self.assertIsNone(s._owned_array)
        for frame in [0,1,2,7,6,0,16]:
            self.v.index=frame
            self.v.scene_time=2.5+frame/25.
            self.v.update();flush()
            self.assertEqual((s.index,s.scene_time),(frame,self.v.scene_time))
            self.assertIsNone(s.joints) # no stored mmap alias between paints
            with s._borrow(): self.assertIs(s.joints,a)
        yaw=self.v.yaw
        s.set_view('Back',fit=False)
        self.assertEqual(self.v.yaw,yaw)
        self.assertIsNot(self.v.target_renderers,s.target_renderers)
        self.review.set_enabled(False);flush()
        self.assertIsNone(self.v._review_peer)
        self.assertFalse(isValid(s))
        self.assertEqual(hashlib.sha256(path.read_bytes()).digest(),checksum)
        self.assertTrue(np.isfinite(a).all())
        self.v.set_view('Left')
        self.review.set_enabled(True);flush()
        self.assertEqual(self.review.companion.view_name,'Front')
        p,b=self.load('b',3)
        a._mmap.close() # prove no delayed paint dereferences the old handle
        flush()
        s=self.review.companion
        with s._borrow(): self.assertIs(s.joints,b)
        self.v.set_motion(None);b._mmap.close();flush()
        self.assertIsNone(self.v.joints)
        with s._borrow(): self.assertIsNone(s.joints)

    def test_no_second_clock_loader_or_shared_edit_handles(self):
        path,arr=self.load()
        self.review.set_enabled(True);flush()
        side=self.review.companion
        self.assertFalse(side._camera_update_timer.isActive())
        from types import SimpleNamespace
        e=SimpleNamespace(drag=None)
        self.v.object_edit=e
        with side._borrow():
            self.assertIsNot(side.object_edit,e)
            side.object_edit.drag='local'
        self.assertIsNone(side.object_edit)
        self.assertIsNone(e.drag)
        self.v.object_edit=None
        self.v.set_motion(None);arr._mmap.close()

    def test_capture_packet_does_not_repeat_character_loader_or_object_query(self):
        class Owners:
            characters=[]
            _object_key=(None,)
            _object_rows=[]
            def __init__(self):self.char_calls=self.object_calls=0
            def character_draws(self):self.char_calls+=1;return []
            def object_root(self):self.object_calls+=1;return None
            def object_alignment(self):return None
            def object_people(self):return []
        own=Owners()
        self.v.character_workspace=self.v.object_workspace=own
        self.review.set_enabled(True);self.v.update();flush()
        side=self.review.companion
        self.assertTrue(own.char_calls and own.object_calls)
        self.assertIn('characters',side._review_packet)
        self.assertIn('objects',side._review_packet)
        calls=own.char_calls,own.object_calls
        for n in range(3): side.repaint()
        self.assertEqual(calls,(own.char_calls,own.object_calls))
        self.v.character_workspace=self.v.object_workspace=None

    def test_toggle_on_off_on_before_a_deferred_delete(self):
        self.review.set_enabled(True)
        self.review.set_enabled(False)
        self.review.set_enabled(True)
        self.assertEqual(self.review.count(),2)
        flush()
        self.assertTrue(all(width>0 for width in self.review.sizes()))

    def test_lifecycle_repeated_and_no_update_loop(self):
        for i in range(12):
            self.review.set_enabled(True)
            self.review.primary.update();flush()
            self.review.set_enabled(False);flush()
            self.assertEqual(self.review.count(),1)
        self.review.set_enabled(True);flush()
        s=self.review.companion; key=s._received
        for _ in range(8):flush()
        self.assertEqual(s._received,key)

class HeaderTests(unittest.TestCase):
    def test_ru_en_toggle_camera_page_return(self):
        for lang,text in [('ru','Два вида'),('en','Split view')]:
            with self.subTest(lang=lang),patch.object(language,'_active_language',lang),patch('mocap.fusion_updates.attach'):
                w=MainWindow()
                try:
                    toggle=w.split_review_toggle
                    self.assertEqual(toggle.text(),text)
                    self.assertFalse(toggle.isChecked())
                    toggle.click()
                    self.assertIsNotNone(w.camera_tools.review.companion)
                    w.view_choice.setCurrentIndex(w.view_choice.findData('Camera Preview'))
                    self.assertFalse(toggle.isEnabled())
                    w.view_choice.setCurrentIndex(w.view_choice.findData('Front'))
                    self.assertTrue(toggle.isEnabled())
                    self.assertTrue(toggle.isChecked())
                    self.assertIs(w.camera_tools.review.primary,w.motion_view)
                finally:
                    w.close();w.deleteLater();flush()

if __name__=='__main__':unittest.main(verbosity=2)
