"""CPU/offscreen regression contracts for fixed-grid and pose upload caches."""
import os
import unittest
from unittest.mock import patch, Mock
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import numpy as np
from PySide6.QtWidgets import QApplication
from mocap.viewport import MotionView
from mocap.character_gl import CharacterRenderer
from mocap.mesh_gl import MeshRenderer
app=QApplication.instance() or QApplication([])

class CharacterUploadTests(unittest.TestCase):
    def setUp(self):
        self.r=object.__new__(CharacterRenderer)
        self.r.asset_key='asset';self.r.frame_key=None;self.r._uploaded_frame_values=None
        self.r.face_weights=None;self.r.textures={};self.r.buffers=[];self.r.batches=[];self.r.gpu_bytes=0
        self.r.gl=Mock();self.r.face_offsets=Mock();self.r.face_deltas=Mock()
        self.calls=[]
        def upload(r,matrix,key):
            if key==r.frame_key:return
            self.calls.append(matrix.copy());r.frame_key=key
        mock=patch.object(MeshRenderer,'deform',upload);mock.start();self.addCleanup(mock.stop)
        self.pose=np.repeat(np.eye(4,dtype=np.float32)[None],3,axis=0)
    def draw(self,index=0):self.r.deform_frame(self.pose,index)
    def test_same_pose_unchanged_frame_no_extra_dispatch(self):
        self.draw();self.draw();self.draw();self.assertEqual(len(self.calls),1)
    def test_same_frame_new_pose_and_undo_redo(self):
        self.draw();self.pose[:,0,3]=.1;self.draw();self.pose[:,0,3]=.2;self.draw()
        self.pose[:,0,3]=.1;self.draw();self.pose[:,0,3]=.2;self.draw()
        self.pose[:,0,3]=0.;self.draw();self.draw()
        self.assertEqual(len(self.calls),6)
        np.testing.assert_array_equal([x[0,0,3] for x in self.calls],np.array([0,.1,.2,.1,.2,0],np.float32))
    def test_frame_change_and_manual_invalidate(self):
        self.draw(0);self.draw(1);self.draw(1);self.r.frame_key=None;self.draw(1)
        self.assertEqual(len(self.calls),3)
    def test_partial_upload_failure_does_not_reuse_prior_frame(self):
        self.draw(0)
        with patch.object(MeshRenderer,'deform',side_effect=RuntimeError('GPU upload failed')):
            with self.assertRaises(RuntimeError):self.draw(1)
        self.assertIsNone(self.r.frame_key);self.assertIsNone(self.r._uploaded_frame_values)
        self.draw(0);self.assertEqual(len(self.calls),2)
    def test_snapshot_owns_only_one_pose_and_releases(self):
        self.draw();self.assertFalse(np.shares_memory(self.pose,self.r._uploaded_frame_values))
        self.pose[:,1,3]=2;self.assertEqual(float(self.r._uploaded_frame_values[0,1,3]),0.)
        self.draw();self.r.release_buffers();self.assertIsNone(self.r._uploaded_frame_values)
        self.assertIsNone(self.r.frame_key)
    def test_uploaded_float_precision_is_cache_contract(self):
        self.draw();self.pose=self.pose.astype(np.float64);self.pose[0,0,0]+=1e-10;self.draw()
        self.assertEqual(len(self.calls),1)
        self.pose[0,0,0]+=1e-4;self.draw();self.assertEqual(len(self.calls),2)
    def test_facial_coefficients_same_frame(self):
        self.r.face_weights=np.array([[0.,1.]],np.float32)
        self.draw();self.draw();self.r.face_weights[0,0]=.5;self.draw()
        self.assertEqual(len(self.calls),2);self.assertEqual(float(self.calls[-1][-2]),.5)

class GridProjectionTests(unittest.TestCase):
    def setUp(self):
        self.v=MotionView();self.v.resize(700,400);self.v.set_view('Front');self.addCleanup(self.v.close)
    def grid(self):self.v._paint_camera=self.v.camera();return self.v._grid_lines()
    def test_pose_time_does_not_change_fixed_world_grid(self):
        a=self.grid();self.v.index=31;self.v.scene_time=2.
        self.assertIs(self.grid(),a)
    def test_all_camera_inputs_invalidate_without_history(self):
        a=self.grid()
        for change in (lambda:setattr(self.v,'yaw',.6),lambda:setattr(self.v,'pitch',.3),lambda:setattr(self.v,'distance',1.8),lambda:self.v.pan.__setitem__(0,.2),lambda:self.v.resize(900,410),lambda:setattr(self.v,'grid_floor',.3)):
            change();b=self.grid();self.assertIsNot(a,b);self.assertIs(b,self.grid());a=b
    def test_grid_geometry_mutation_invalidates_even_same_camera(self):
        a=self.grid();self.v.grid_minor[0,0,0]+=.125
        b=self.grid();self.assertIsNot(a,b)
        self.v.grid_major=self.v.grid_major.copy();self.v.grid_major[0,0,1]+=.15
        c=self.grid();self.assertIsNot(b,c)
    def test_two_view_ownership(self):
        a=self.grid();child=MotionView();self.addCleanup(child.close);child._paint_camera=child.camera();b=child._grid_lines()
        self.assertIsNot(a,b)
        self.assertIs(self.grid(),a)

if __name__=='__main__':unittest.main(verbosity=2)