"""Shared Y-up geometry, rigid prop placement and fractional hand attachment."""
import unittest

import numpy as np

from mocap.retarget import grip_subframes as sub
from mocap.retarget import prop_export, prop_mesh
from mocap.retarget.full_body_ik import _turn
from mocap.retarget.mapping import A


class PropMeshTests(unittest.TestCase):
    def test_sword_guard_clears_leading_thumb_without_moving_blade_tip(self):
        for spacing,length in ((10.,38.),(14.1,104.),(38.,66.),(38.,300.)):
            for diameter in (12.,32.,70.):
                with self.subTest(spacing=spacing,length=length,diameter=diameter):
                    v,f,_ = prop_mesh.geometry(dict(kind='sword',diameter_mm=diameter,
                                                     spacing_cm=spacing,length_cm=length))
                    slot = spacing*.005
                    np.testing.assert_allclose([v[:,1].min(),v[:,1].max()],
                                               [-slot-.09,length*.01-slot-.09],atol=1.e-7)
                    for y in (slot,-slot):
                        grip = v[(v[:,1]>=y-.060)&(v[:,1]<=y+.087)]
                        radius = np.hypot(grip[:,0],grip[:,2])
                        self.assertAlmostEqual(radius.max(),diameter*.0005,places=6)
                    a,b,d = v[f].transpose(1,0,2)
                    self.assertGreater(np.linalg.norm(np.cross(b-a,d-a),axis=1).min(),1.e-12)

    def test_horizontal_props_match_sockets_and_have_exportable_colours(self):
        for kind,sizes in (('pistol',[(16,0),(22,0),(32,0)]),
                           ('rifle',[(78,22),(78,38),(96,32),(125,22),(125,38)])):
            for length,spacing in sizes:
                for diameter in (24,34,46):
                    with self.subTest(kind=kind,length=length,spacing=spacing,diameter=diameter):
                        item = dict(kind=kind,diameter_mm=diameter,spacing_cm=spacing,length_cm=length)
                        v,f,c = prop_mesh.geometry(item)
                        self.assertEqual(v.dtype,np.float32)
                        self.assertEqual(f.dtype,np.uint32)
                        self.assertEqual(v.shape,c.shape)
                        self.assertTrue(np.all(np.isfinite(v)))
                        self.assertLess(f.max(),len(v))
                        self.assertTrue(np.all(c[f]==c[f[:,0]][:,None]))
                        colours = set(map(tuple,c))
                        self.assertGreaterEqual(len(colours),6)
                        self.assertTrue(colours<=set(map(tuple,prop_mesh.COLORS)))
                        a,b,d = v[f].transpose(1,0,2)
                        normals = np.cross(b-a,d-a)
                        self.assertGreater(np.linalg.norm(normals,axis=1).min(),1.e-12)
                        self.assertGreater(np.sum(a*normals),0.)
                        # The leading palm and both extremities share one local frame.
                        back = (-.30 if spacing else -.20)*length*.01
                        np.testing.assert_allclose([v[:,2].min(),v[:,2].max()],
                                                   [back,back+length*.01],atol=1.e-7)
                        depth = .075 if kind=='pistol' else .055
                        grip = v[(v[:,1]>=-.080)&(v[:,1]<=.070)&(abs(v[:,2])<depth)]
                        self.assertGreater(len(grip),32)
                        np.testing.assert_allclose(np.hypot(grip[:,0],grip[:,2]),
                                                   diameter*.0005,atol=1.e-7)
                        if spacing:
                            butt = v[v[:,2]==v[:,2].min()]
                            np.testing.assert_allclose(butt.mean(0),[0.,.070,back],atol=1.e-7)
                            # The support hand closes around Z, clear of the upper shell.
                            front = v[:,2]-spacing*.01
                            fore = v[(front>=-.070)&(front<=.092)&(abs(v[:,1]-.065)<.055)]
                            self.assertGreaterEqual(len(fore),72)
                            np.testing.assert_allclose(np.hypot(fore[:,0],fore[:,1]-.065),
                                                       diameter*.0005,atol=1.e-7)
                        else:
                            tip = v[v[:,2]==v[:,2].max()]
                            np.testing.assert_allclose(tip.mean(0),[0.,.102,.008*length],atol=1.e-7)

    def test_horizontal_props_reject_impossible_dimensions(self):
        for kind,length,spacing in (('pistol',22,0),('rifle',96,32)):
            item = dict(kind=kind,length_cm=length,diameter_mm=34,spacing_cm=spacing)
            for change in (dict(length_cm=15),dict(length_cm=33),dict(length_cm=126),
                           dict(diameter_mm=23.9),dict(diameter_mm=46.1),dict(spacing_cm=21),
                           dict(spacing_cm=38.1),dict(spacing_cm=np.nan),dict(length_cm=np.inf)):
                with self.subTest(kind=kind,change=change), self.assertRaises(ValueError):
                    prop_mesh.geometry(dict(item,**change))

    def test_sizes_grip_origin_and_triangle_materials(self):
        for kind in ('sword','staff','hammer','torch'):
            for diameter,spacing,length in ((12.,10.,38.),(32.,16.,120.),(70.,38.,300.)):
                with self.subTest(kind=kind,diameter=diameter):
                    item = dict(kind=kind,diameter_mm=diameter,spacing_cm=spacing,length_cm=length)
                    v,f,c = prop_mesh.geometry(item)
                    self.assertEqual(v.shape[1],3)
                    self.assertEqual(v.shape,c.shape)
                    self.assertEqual(f.shape[1],3)
                    self.assertEqual(f.dtype,np.uint32)
                    self.assertTrue(np.all(np.isfinite(v)))
                    self.assertTrue(((0.<=c)&(c<=1.)).all())
                    self.assertGreaterEqual(len(np.unique(c,axis=0)),5)
                    self.assertLess(f.max(),len(v))
                    self.assertTrue(np.all(c[f]==c[f[:,0]][:,None]))
                    a,b,d = v[f].transpose(1,0,2)
                    normals = np.cross(b-a,d-a)
                    self.assertGreater(np.linalg.norm(normals,axis=1).min(),1.e-12)
                    self.assertGreater(np.sum(a*normals),0.)
                    self.assertAlmostEqual(np.ptp(v[:,1]),length*.01,places=5)
                    if kind!='staff':
                        self.assertAlmostEqual(v[:,1].min(),-spacing*.005-.09,places=6)
                    for sign in (-1,1):
                        grip = v[abs(v[:,1]-sign*spacing*.005)<.03]
                        radius = np.hypot(grip[:,0],grip[:,2])
                        self.assertAlmostEqual(radius.max(),diameter*.0005,places=6)

    def test_unknown_item_and_no_room_for_shaft(self):
        item = dict(kind='sword',diameter_mm=32.,spacing_cm=16.,length_cm=120.)
        for invalid in [dict(kind='unknown'),dict(length_cm=25.),
                        dict(diameter_mm=-1.),dict(length_cm=float('nan'))]:
            with self.assertRaises(ValueError):
                prop_mesh.geometry(dict(item,**invalid))

    def test_rigid_keys_include_scene_placement_and_keep_quaternion_signs(self):
        frames = np.tile(np.eye(4),(4,1,1))
        frames[:,:3,3] = [[0.,0.,0.],[.04,.04,.7],[1.,0.,-.6],[.1,.2,.3]]
        for i,degrees in enumerate((158.,176.,183.,196.)):
            frames[i,:3,:3] = _turn(np.array([0.,np.deg2rad(degrees),0.]))
        placement = np.eye(4)
        placement[:3,:3] = _turn(np.array([.04,.03,-.2]))
        placement[:3,3] = [.4,.15,-1.]
        p,q,scale = prop_export._channels(frames,placement)
        self.assertTrue(((q[1:]*q[:-1]).sum(1)>0.).all())
        np.testing.assert_allclose(scale,np.ones(3))
        point = np.array([.003,.92,-.032])
        actual = (sub._matrix(q) @ (A @ point)+p) @ A
        expected = (placement @ frames @ np.r_[point,1.])[:,:3]
        np.testing.assert_allclose(actual,expected,atol=1.e-8)
        frames[1,0,0] = np.nan
        with self.assertRaises(ValueError):
            prop_export._channels(frames,None)

    def test_full_wrist_attachment_preserves_axis_roll_and_offset(self):
        a,b = np.eye(4),np.eye(4)
        a[:3,:3] = _turn(np.array([.2,.3,.1]))
        b[:3,:3] = _turn(np.array([-.29,1.8,.22]))
        b[:3,3] = [.1,.06,.02]
        wrist = np.eye(4)
        wrist[:3,:3] = _turn(np.array([.32,.1,-.23]))
        wrist[:3,3] = [.08,.1,-.04]
        t = np.array([.5])
        line = np.zeros((1,7))
        line[0,:3] = (a[:3,3]+b[:3,3])*.5
        p,r = sub._rigid_grip((a@wrist)[None],(b@wrist)[None],a[None],b[None],t,line)
        prop = sub._matrix(sub._nlerp(sub._quat(a[:3,:3])[None],sub._quat(b[:3,:3])[None],t))[0]
        np.testing.assert_allclose(prop[:,1],line[0,3:6])
        np.testing.assert_allclose(prop @ wrist[:3,:3],r[0])
        np.testing.assert_allclose(prop @ wrist[:3,3]+line[0,:3],p[0])

    def test_partial_release_only_rounds_intervals_crossing_the_shaft(self):
        samples = np.array([.25,.5,.75,.25,.5,.75])
        indices = np.array([3,3,3,4,4,4])
        shaft = np.tile([0.,0.,0.,0.,1.,0.,.34],(6,1))
        radius = np.full(6,.016)
        poses = np.tile(np.eye(4),(6,1,1))
        poses[:,0,3] = [.030,.004,.030,.04,.05,.06]
        hand = np.array([0]),np.array([[0.,0.,0.,1.]])
        anchors = dict(bind=np.eye(4)[None],_contacts=dict(surface=(None,None,{'LeftHand':hand})))
        shift = sub._passage(anchors,'LeftHand',{0:poses},indices,samples,shaft,radius)
        self.assertTrue(np.all(poses[:,0,3]+shift[:,0]>radius))
        np.testing.assert_allclose(shift[0],shift[2])
        np.testing.assert_allclose(shift[3:],0.)
        self.assertLess(np.linalg.norm(shift,axis=1).max(),.013)


if __name__ == '__main__':
    unittest.main()
