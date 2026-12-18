"""Check prop placement on the edited frame, including an additional scene transform."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication

from mocap import prop_view
from mocap.keyframe_view import KeyframeView
from mocap.retarget.prop_motion import transform
from mocap.viewport import MotionView

APP = QApplication.instance() or QApplication([])


class PropViewTests(unittest.TestCase):
    def setUp(self):
        sockets = {hand:(np.eye(4),{}) for hand in ('LeftHand','RightHand')}
        self.anchors = dict(roles=dict(LeftHand=0,RightHand=1), frames=3, _prop_hands=(32,sockets))
        self.prop = dict(kind='sword', diameter_mm=32, spacing_cm=21, length_cm=110,
                         motion='guard', keys=[[0,'right'],[1,'both_right'],[2,'left']])
        self.pose = np.tile(np.eye(4),(3,1,1))
        self.pose[0,:3,3] = [-.21,1.,.04]
        self.pose[1,:3,3] = [.21,1.,.21]

    def test_geometry_cache_is_independent_of_grip_and_pose(self):
        args = (self.anchors,self.prop)
        first = prop_view.place(self.pose,0,args)
        handoff = prop_view.place(self.pose,2,args)
        self.assertIs(first[0],handoff[0])
        self.assertFalse(np.allclose(first[1],handoff[1]))
        for field,value in [('length_cm',130),('kind','staff'),('spacing_cm',19)]:
            asset = prop_view.place(self.pose,0,(self.anchors,dict(self.prop,**{field:value})))[0]
            self.assertIsNot(asset,first[0])
        self.assertGreater(len(np.unique(first[0]['colors'],axis=0)),4)
        scene = np.array([[0,0,1,.1],[0,1,0,.2],[-1,0,0,-.3],[0,0,0,1]])
        placed = prop_view.place(self.pose,2,args,scene)
        expected = scene @ transform(self.pose,2,*args)
        vertices,_,_ = prop_view.mesh(placed)
        np.testing.assert_allclose(vertices,first[0]['vertices'] @ expected[:3,:3].T+expected[:3,3])
        renderer = Mock()
        prop_view.draw(renderer,placed,('eye','basis'),SimpleNamespace(width=lambda:900,height=lambda:600))
        renderer.draw.assert_called_once_with('eye','basis',900,600,transform=placed[1],clear_depth=False)

    def test_editor_updates_the_same_frame_and_hides_rod(self):
        widget = KeyframeView()
        try:
            widget.bind = np.tile(np.eye(4),(2,1,1))
            widget.frames,widget.roles = 3,self.anchors['roles']
            widget.prop = self.anchors,self.prop
            widget.grip = object()
            widget.set_pose(self.pose,0,None)
            self.assertIsNone(widget._rod_mesh())
            before = prop_view.mesh(widget.placed)[0]
            self.pose[1,0,3] += .2
            widget.set_pose(self.pose,0,None)
            np.testing.assert_allclose(prop_view.mesh(widget.placed)[0],before+[.2,0.,0.],atol=1.e-7)
            widget.prop = None
            widget.set_pose(self.pose,0,None)
            self.assertIsNone(widget.placed)
        finally:
            widget.close()

    def test_offscreen_main_window_draws_prop_and_character(self):
        view = MotionView()
        view.resize(660,480)
        view.show_names = False
        view._paint_camera = (np.array([0.,1.,-3.]),np.eye(3))
        profile = dict(prop=self.prop)
        asset = dict(key='actor',layers=(self.anchors,profile),
                     vertices=np.array([[0.,0.,0.],[.03,.01,0.],[.01,.04,0.]],np.float32),
                     faces=np.array([[0,1,2]],np.uint32), colors=np.ones((3,3),np.float32),
                     rows=np.array([[0,1],[1,1],[2,1]],np.uint32),
                     weights=np.tile([0.,1.],(3,1)))
        view.character_workspace = SimpleNamespace(character_draws=lambda:[
            ({},dict(asset=asset,palette=3),self.pose,0,np.eye(4))])
        def draw():
            canvas = QImage(660,480,QImage.Format_RGBA8888)
            canvas.fill(0)
            painter = QPainter(canvas)
            try:
                self.assertTrue(view.draw_characters(painter),view.character_error)
                self.assertIsNone(view.character_error)
            finally:
                painter.end()
            return np.count_nonzero(np.frombuffer(canvas.constBits(),dtype=np.uint8)[3::4])
        try:
            with_prop = draw()
            profile.clear()
            self.assertGreater(with_prop,draw()+100)
        finally:
            view.close()
