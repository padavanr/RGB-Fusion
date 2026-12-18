"""Cross-section contacts use the actual placed prop and weighted fingertip skin."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from mocap.retarget import animation_layers as layers, prop_hands, prop_surface
from mocap.retarget.full_body_ik import _turn
if __package__:
    from .test_prop_hands import _rig, _preview, fixtures
else:
    from test_prop_hands import _rig, _preview, fixtures


def box(x=.016,z=.022):
    p = np.array([[-1,-1,-1],[1,-1,-1],[1,-1,1],[-1,-1,1],
                  [-1,1,-1],[1,1,-1],[1,1,1],[-1,1,1]])*[x,.12,z]
    f = np.array([[0,1,2],[0,2,3],[4,6,5],[4,7,6],[1,5,6],[1,6,2],
                  [2,6,7],[2,7,3],[3,7,4],[3,4,0],[0,4,5],[0,5,1]])
    return p,f


class SurfaceTests(unittest.TestCase):
    def test_signed_gap_in_placed_socket_with_reversed_winding_and_air(self):
        v,f = box()
        m = np.eye(4)
        m[:3,:3] = _turn(np.array([.56,.35,-.7]))
        m[:3,3] = [1.,-.7,-.3]
        p = v @ m[:3,:3].T+m[:3,3]
        for faces in (f,f[:,::-1]):
            gap = prop_surface._surface(p,faces,m)
            actual = gap(np.array([[.014,0.,0.],[.017,0.,0.],[0.,0.,.025]]))
            np.testing.assert_allclose(actual,[-2.,1.,3.],atol=.8)
        self.assertIsNone(prop_surface._surface(p,f[:1],m))
        self.assertIsNone(prop_surface._surface(p+2.,f,m))

    def test_missing_skin_and_unmapped_hand_keep_baseline(self):
        pair = np.eye(4),{}
        self.assertIs(prop_surface.fit({},'LeftHand',pair,{},np.eye(4),32.),pair)
        partial = np.eye(4),{'LeftHandIndex1':np.array([1.,0.,0.,0.])}
        self.assertIs(prop_surface.fit({},'LeftHand',partial,{},np.eye(4),32.),partial)

    def test_passage_clears_an_overhang_at_zero_weight_and_preserves_a_seated_grasp(self):
        params,_,_ = fixtures.PadFitTest.skinned()
        with TemporaryDirectory() as temp:
            a = _rig(params,Path(temp))
            p,_,_ = _preview(params,a['folder'])
            socket,_ = prop_hands.prepare(a,32.)['LeftHand']
            posed = np.tile(np.eye(4),(len(a['bind'])+1,1,1))
            bind = a['bind'][a['roles']['LeftHand']]
            point,turn = bind[:3,3].copy(),bind[:3,:3].copy()
            goal = point,turn,1.
            xyz = (p[:,:3]-socket[:3,3]) @ socket[:3,:3]
            v,f = box(.012,.012)
            v[:,1] *= .2
            v += xyz[0]
            prop = dict(custom={'data':'test'},kind='rifle',length_cm=85.,spacing_cm=30.)
            surface = dict(prop=prop,local=np.eye(4),posed=posed,fingers={},amount=0.)
            def passage(g,weight):
                return prop_hands.passage(a,'LeftHand',socket,point,turn,g,weight,surface=surface)
            with patch.object(prop_surface,'geometry',return_value=(v,f,None)) as read:
                self.assertIs(passage(goal,1.),goal)
                far = (point+1.,turn,1.)
                self.assertEqual(passage(far,0.)[2],1.)
                read.assert_not_called()
                corrected,orientation,strength = passage(goal,0.)
                np.testing.assert_array_equal(passage(goal,0.)[0],corrected)
                read.assert_called_once()
            delta = (corrected-point) @ socket[:3,:3]
            self.assertGreater(np.max(abs(xyz+delta-xyz[0])-[.012,.024,.012],axis=1).min(),.0)
            self.assertLess(np.linalg.norm(delta),.1)
            self.assertIs(orientation,turn)
            self.assertEqual(strength,1.)

    def test_adjusted_local_quaternions_clear_box_and_reach_it_on_mixed_skin(self):
        params,_,_ = fixtures.PadFitTest.skinned()
        with TemporaryDirectory() as temp:
            a = _rig(params,Path(temp))
            p,packed,rows = _preview(params,a['folder'])
            socket,rot = prop_hands.prepare(a,32.)['LeftHand']
            original = {k:v.copy() for k,v in rot.items()}
            v,f = box()
            def distances(q):
                skin = np.tile(np.eye(4),(len(a['bind'])+1,1,1))
                pose = layers._pose(skin,0,a,q)
                mat = pose[packed[:,0].astype(int),:3]
                weighted = np.einsum('vij,vj->vi',mat,p.repeat(rows[:,1],axis=0))*packed[:,1,None]
                xyz = (np.add.reduceat(weighted,rows[:,0],axis=0)-socket[:3,3]) @ socket[:3,:3]
                d = np.max(abs(xyz)-[.016,.12,.022],axis=1)
                return d.reshape(5,-1).min(1)
            raw = distances(rot)
            self.assertLess(raw.min(),-.003)
            with patch.object(prop_surface,'geometry',return_value=(v,f,None)), \
                    patch.object(prop_surface,'_mesh',side_effect=AssertionError('reloaded skin')):
                adjusted,turns = prop_surface.fit(a,'LeftHand',(socket,rot),{},np.eye(4),32.)
            self.assertIs(adjusted,socket)
            self.assertEqual(turns.keys(),rot.keys())
            for name,q in rot.items():
                np.testing.assert_array_equal(q,original[name])
                self.assertAlmostEqual(np.linalg.norm(turns[name]),1.)
            final = distances(turns)
            self.assertGreater(final.min(),0.,final)
            self.assertLess(final.max(),.004,final)
