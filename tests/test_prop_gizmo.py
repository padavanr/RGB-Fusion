import math
import unittest

import numpy as np

from mocap.prop_gizmo import Gizmo, euler, rotated
from mocap.retarget.prop_motion import _rotation


class View:
    selection = 0
    markers = np.array([[0.,0.,0.]])
    control_axes = np.eye(3)

    def camera(self):
        return np.array([0.,0.,2.]),np.diag([1.,1.,-1.])

    def height(self):
        return 600

    def width(self):
        return 800

    def project(self,points):
        eye,basis = self.camera()
        pts = (points-eye)@basis.T
        focal = 300./math.tan(math.radians(20))
        return pts[...,:2]*[focal,-focal]/pts[...,2:]+[400.,300.],pts[...,2]


class PropGizmoTests(unittest.TestCase):
    def test_absolute_object_rotation_including_euler_singularities(self):
        for a in [[80,90,120],[-45,-90,105],[178,105,-170],[-179,179,-170]]:
            np.testing.assert_allclose(_rotation(euler(_rotation(a),a)),_rotation(a),atol=1.e-9)
            step = _rotation([0.,78.,0.])
            np.testing.assert_allclose(_rotation(rotated(a,step)),_rotation(a)@step,atol=1.e-9)

    def test_prevent_half_turn_through_center_and_snap_in_view(self):
        g = Gizmo(View(),True)
        line = g.lines[3][0]
        self.assertEqual(g.hit(line[10])[0],3)
        g.start(line[0],3,line[1]-line[0])
        np.testing.assert_allclose(g.move(line[48]),np.eye(3))
        np.testing.assert_allclose(g.move(line[57],True),_rotation([0.,0.,-30.]),atol=1.e-8)
        g.move(g.origin)
        np.testing.assert_allclose(g.move(line[9],True),_rotation([0.,0.,-30.]),atol=1.e-8)

    def test_projected_ring_and_edge_on_ring(self):
        for axis in (0,1,2):
            g = Gizmo(View(),True)
            line = g.lines[axis][0]
            i = 24 if axis!=2 else 4
            g.start(line[i],axis,line[i+1]-line[i])
            target = line[i+12] if axis==2 else line[i]+g.tangent*(math.pi/4*g.radius)
            np.testing.assert_allclose(g.move(target),_rotation(np.eye(3)[axis]*45),atol=1.e-8)

    def test_camera_plane_disables_invisible_handles(self):
        view = View()
        view.markers = np.array([[0.,0.,3.]])
        self.assertFalse(Gizmo(view,True).lines)
