"""Rod corrections between original FBX keys, independent of a Blender install."""
import unittest
from unittest.mock import patch

import numpy as np

from mocap.retarget import grip_subframes as sub
from mocap.retarget import grip_subsurface as pads


class RodSubframes(unittest.TestCase):
    def test_line_and_palm_keep_radius_when_axis_sign_changes(self):
        turn = np.radians(54.)
        c,s = np.cos(turn),np.sin(turn)
        x = np.array([[0.,0.,0., 0.,1.,0., 1.]])
        y = np.array([[.02,.04,.06, s,-c,0., 1.2]])
        a = np.eye(4)[None]
        b = a.copy()
        a[0,:3,3] = [.1,.2,0.]
        b[0,:3,:3] = [[c,-s,0.],[s,c,0.],[0.,0.,1.]]
        b[0,:3,3] = b[0,:3,:3] @ [.1,.4,0.] + y[0,:3]
        t = np.array([.25])
        line = sub._line(x,y,t)
        np.testing.assert_allclose(line[0,:3],[.005,.01,.015])
        self.assertAlmostEqual(line[0,6],1.05)
        np.testing.assert_allclose(line[0,3:6],[-np.sin(.25*turn),np.cos(.25*turn),0.])
        y[:,3:6] *= -1.
        p,q = sub._palm(a,b,x,y,line,t)
        np.testing.assert_allclose(q[0,:,1],line[0,3:6])
        np.testing.assert_allclose(q[0].T @ (p[0]-line[0,:3]),[.1,.25,0.],atol=1.e-10)

    def test_missing_rod_and_manual_ranges_do_not_generate_keys(self):
        self.assertIsNone(sub.prepare(None,{},{}))
        w = np.array([0.,0.,.2,1.,1.,1.,.1,0.,0.])
        valid = np.ones(len(w),bool)
        valid[2] = False
        for override in (None,[0.]*12):
            np.testing.assert_array_equal(sub._intervals(w,valid,[[4,5,override]]),[5,6])
        np.testing.assert_array_equal(valid,[True,True,False]+[True]*6)
        np.testing.assert_array_equal(sub._steps(np.array([0.,.0004,.0015,.0015,0.]),
            np.array([False]*4+[True]),np.array([False,False,False,True,False])),[1,2,4,16,8])

    def test_true_triangle_contact_and_finite_caps(self):
        points = np.array([[-.06,-.06,0.],[.06,-.06,0.],[0.,.06,0.]])
        faces = np.array([[0,1,2]])
        rod = np.array([0.,0.,0.,0.,0.,1.,1.])
        self.assertGreater(pads._gap(points,None,rod,.01),0.)
        self.assertAlmostEqual(pads._gap(points,faces,rod,.01),-.01)
        self.assertGreater(pads._gap(points+[0.,0.,.6],faces,rod,.01),0.)

    def test_padding_advances_opening_without_crossing_or_reversing_finger(self):
        # A fingertip traces a quarter circle. The rod passes its midpoint
        # just before the uncorrected pose would have cleared that point.
        joint = np.array([[0.,0.,0., 0.,0.,0., 1.,1.,1.],
                          [0.,0.,0., 0.,0.,90., 1.,1.,1.]])
        pose = sub._kinematics({0:joint},[np.eye(4)],[0],[-1])
        skin = np.array([[.1,0.,0.,1.]])
        hand = (np.array([0]),skin)
        t = np.array([.25,.5,.75])
        lines = np.tile([0.,0.,0., 0.,0.,1., 1.],(len(t),1))
        lines[1,:2] = .1/np.sqrt(2.)
        anchors = dict(bind=np.eye(4)[None],_contacts=dict(surface=(None,None,{'LeftHand':hand})))
        output = pads.fit(anchors,'LeftHand',pose,[0],{},np.zeros(3,int),t,lines,np.full(3,.009))
        mask,rotations = output[0]
        self.assertTrue(mask.all())
        tip = rotations @ skin[0,:3]
        angle = np.arctan2(tip[:,1],tip[:,0])
        self.assertTrue(np.all(np.diff(np.r_[0.,angle,np.pi/2.])>0.))
        self.assertTrue(np.all(np.linalg.norm(tip-lines[:,:3],axis=1)>.009))

    def test_near_extension_shares_reach_with_clavicle(self):
        world = {k:np.eye(4)[None] for k in range(4)}
        for k,pos in enumerate([[0.,0.,0.],[0.,.14,0.],[.3,.14,.01],[.60,.14,0.]]):
            world[k][0,:3,3] = pos
        local = {k:np.eye(3)[None] for k in world}
        target = np.array([[.596,.14,0.]])
        new = sub._reach(world,local,[1,2,3],target,local[3],np.array([[0.,0.,1.]]),0)
        np.testing.assert_allclose(new[2][0],np.eye(3),atol=1.e-8)
        position = np.zeros(3)
        basis = np.eye(3)
        for k in world:
            if k:
                position += basis @ (world[k][0,:3,3]-world[k-1][0,:3,3])
            basis = basis @ new[k][0]
        np.testing.assert_allclose(position,target[0],atol=1.e-9)
        np.testing.assert_allclose(basis,np.eye(3),atol=1.e-9)
        self.assertGreater(np.trace(new[0][0]),1.+2.*np.cos(np.radians(3.)))

    def test_rotation_keys_only_on_live_grasp_and_immutable_inputs(self):
        roles = {'LeftShoulder':0,'LeftArm':1,'LeftForeArm':2,'LeftHand':3,'LeftHandIndex1':4}
        names = list(roles)
        parents = [-1,0,1,2,3]
        offset = np.array([[0.,0.,0.],[0.,.1,0.],[.3,0.,0.],[.26,.1,0.],[.04,0.,0.]])
        bind = np.tile(np.eye(4),(5,1,1))
        bind[:,:3,3] = np.cumsum(offset,axis=0)
        curves = {name:np.tile([*delta,0.,0.,0.,1.,1.,1.],(5,1)) for name,delta in zip(names,offset)}
        curves[names[4]][:,5] = [0.,0.,4.,8.,12.]
        before = {name:v.copy() for name,v in curves.items()}
        shaft = np.tile([.65,.2,0.,0.,1.,0.,1.],(5,1))
        w = np.ones(5)
        surface = (shaft,np.array([[.016,.03],[.016,.03],[.018,.03],[.02,.03],[.02,.03]]),
                   {'LeftHand':(np.array([4]),np.array([[.64,.2,0.,1.]]))})
        a = dict(names=names,bind=bind,parents=parents,roles=roles,order=list(range(5)),
                 _contacts=dict(surface=surface,grip={'LeftHand':(None,None,w)},
                                clearance={'LeftHand':(w>0.,{})}))
        with patch.object(sub,'_euler',side_effect=lambda seq,ref:ref):
            keys = sub._solve(a,{'edits':{'LeftHand':[[3,4,None]]}},[np.eye(4)]*5,curves)
        self.assertIn('LeftHandIndex1',keys)
        for times,values in keys.values():
            self.assertTrue(((times>1.) & (times<2.)).all())
            self.assertTrue((np.diff(times)>0.).all())
            self.assertTrue(np.isfinite(values).all())
        for name,value in curves.items():
            np.testing.assert_array_equal(value,before[name])


if __name__ == '__main__':
    unittest.main()
