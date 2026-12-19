import itertools
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from mocap.retarget import prop_drop,prop_floor,prop_body


def ball(radius=.12):
    a,b=np.meshgrid(np.linspace(0,np.pi,19),np.linspace(0,2*np.pi,36,endpoint=False))
    return np.column_stack([x.ravel() for x in
        (radius*np.cos(b)*np.sin(a),radius*np.cos(a),radius*np.sin(b)*np.sin(a))])


class BallPhysicsTests(unittest.TestCase):
    def test_round_geometry_not_cube_or_roller(self):
        points=ball()
        self.assertAlmostEqual(prop_floor.ball_radius(points),.12)
        self.assertIsNone(prop_floor.ball_radius(np.array(list(itertools.product([-.1,.1],repeat=3)))))
        self.assertIsNone(prop_floor.ball_radius(points*[1,1,1.35]))

    def test_release_keeps_acceleration_without_using_a_bad_final_spike(self):
        samples=np.repeat(np.eye(4)[None],4,axis=0)
        samples[:,1,3]=[0.,.015,.043,.094]
        last,_=prop_floor.ball_release_velocity(samples,np.zeros(3),24.)
        old,_=prop_floor.release_velocity(samples,np.zeros(3),24.)
        self.assertGreater(last[1],1.7*old[1])
        samples[-1,1,3]=.99
        robust,_=prop_floor.ball_release_velocity(samples,np.zeros(3),24.)
        self.assertLess(robust[1],2.)

    def test_sphere_bounces_higher_and_preserves_floor_clearance_under_spin(self):
        points=ball()
        start=np.eye(4);start[1,3]=.9
        args=(start,points,.0,[0.,-1.,0.],[8.,2.,-3.],30.,90)
        real=np.array(prop_floor.simulate(*args,sphere=.12))
        old=np.array(prop_floor.simulate(*args))
        step=np.flatnonzero(real[:,1,3]<.15)[0]
        self.assertGreater(np.max(real[step:step+20,1,3]),np.max(old[step:step+20,1,3])+.07)
        self.assertGreaterEqual(real[:,1,3].min(),.12-1e-8)
        np.testing.assert_array_equal(real,np.array(prop_floor.simulate(*args,sphere=.12)))

    def test_capsule_uses_exact_sphere_boundary(self):
        body=np.array([[[0.,0.,0.],[0.,1.,0.]],[[1.,0.,0.],[1.,1.,0.]]])
        centre=np.array([.15,.5,0.])
        depth,normal,point,j,at=prop_body.sphere_contact(centre,.12,body,np.array([.08,.08]),[False,False])
        self.assertAlmostEqual(depth,.05)
        np.testing.assert_allclose(normal,[1.,0.,0.])
        np.testing.assert_allclose(point,[.03,.5,0.])
        self.assertEqual(j,0);self.assertAlmostEqual(at,.5)
        self.assertIsNone(prop_body.sphere_contact(centre,.12,body,np.array([.08,.08]),[True,False]))

    def test_floor_comes_from_earlier_support_not_airborne_release(self):
        points=np.array([[0., .015, 0.]]*9+[[0., .27, 0.]]*9)
        with patch('mocap.retarget.foot_lock._soles',return_value={0:[points,points]}):
            self.assertEqual(prop_drop._ball_floor({'folder':'unused'},np.zeros((20,1)),19,24.,.25),0.)
