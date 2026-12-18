"""One visible installed copy, two independent trajectories and a portable bake."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from mocap import prop_ui, prop_view
from mocap.retarget import animation_layers as layers, magazine, prop_custom, prop_mesh, prop_motion
if __package__:
    from .test_full_body_ik import _rig
    from .test_magazine_hand import _prop
else:
    from test_full_body_ik import _rig
    from test_magazine_hand import _prop


class MagazineTest(unittest.TestCase):
    def test_support_holds_world_axis_as_hands_depart_separately(self):
        from mocap.retarget import prop_drop
        from unittest.mock import patch
        p = dict(_prop(0),reload={'drop':3},drop_frame=14,resting=True,
                 keys=[[0,'both_right']],settle=dict(start=8,down=[0.,.1,.2,.3,.3,.3,.3],hands=[14,9]))
        p['track'] = dict(samples=[[0.]*5+[0.,-1.,0.]]*18)
        a = dict(frames=18,roles={},bind=[])
        timing = prop_motion.timing(a,p,30.)
        np.testing.assert_array_equal(timing[14,:2],[1,0])
        np.testing.assert_array_equal(timing[15,:2],[0,0])
        control = np.eye(4)
        control[1,3] = 2.
        profile = dict(prop=p)
        with patch('mocap.retarget.contact_lock.frames_for',return_value=np.zeros(18)), \
                patch.object(layers,'preview_frame',return_value=None), \
                patch.object(prop_motion,'transform',return_value=control):
            for frame in (14,8,11,9,13):
                rot,pos,locked = prop_drop.seated(a,profile,frame,30.,np.eye(3),np.ones(3)*frame)
                self.assertTrue(locked)
                np.testing.assert_allclose(rot[:,2],[0.,-1.,0.],atol=1.e-7)
                np.testing.assert_allclose(pos,[0.,2.-p['settle']['down'][frame-8],0.])

    def test_discard_without_spare_uses_one_mesh_and_one_track(self):
        from unittest.mock import patch
        from mocap.retarget import prop_export
        item = dict(_prop(0),reload={'drop':5})
        profile = dict(version=1,layers=[],prop=item)
        with TemporaryDirectory() as folder:
            a = dict(_rig(),frames=12,folder=Path(folder))
            source = np.tile(np.eye(4),(12,len(a['names'])+1,1,1))
            np.save(a['folder']/'preview-frames.npy',source)
            a['_prop_output'] = np.full((12,4,4),np.nan)
            layers._resolved(source,np.arange(12),a,profile)
            self.assertNotIn('_magazine_output',a)
            tracks = prop_export.tracks(a,profile)
            self.assertEqual(list(tracks),['RGB_Prop','RGB_Magazine'])
            with patch.object(prop_export,'_mesh',side_effect=lambda name,*a:name):
                names = prop_export.add_meshes(None,item,None,tracks,())
            self.assertEqual(names,('RGB_Prop_rifle','RGB_Magazine_Mesh'))
            for f in (11,0,5,7):
                pose = layers.preview_frame(source[f],f,a,profile)
                placed = prop_view.place(pose,f,(a,item))
                np.testing.assert_allclose(placed[2],np.stack([v[f] for v in tracks.values()]))
                self.assertEqual(len(prop_view.mesh(placed)[1]),len(prop_mesh.geometry(item)[1]))

    def test_islands_reconstitute_the_original_after_model_placement(self):
        p = dict(_prop(0),placement=dict(scale=1.3,angles=[21.,14.,-4.],offset_cm=[3.,-4.,7.]))
        whole = prop_mesh.geometry(p)
        shell = magazine.body(p)
        v,f,c = magazine.geometry(p)
        self.assertEqual(len(f)+len(shell[1]),len(whole[1]))
        self.assertGreater(len(shell[1]),len(f))
        m = magazine.socket(p)
        seated = v @ m[:3,:3].T+m[:3,3]
        points = np.concatenate((shell[0][shell[1]],seated[f]))
        colors = np.concatenate((shell[2][shell[1]],c[f]))
        def ordered(x):
            return sorted(map(tuple,np.round(x.reshape(-1,3)*1.e4).astype(int)))
        np.testing.assert_allclose(points.mean((0,1)),whole[0][whole[1]].mean((0,1),dtype=float),atol=1.e-7)
        self.assertEqual(ordered(colors),ordered(whole[2][whole[1]]))
        for pt in seated:
            self.assertLess(np.linalg.norm(whole[0]-pt,axis=1).min(),1.e-6)

    def test_unsupported_geometry_and_incompatible_manual_grip_stay_rigid(self):
        prop = _prop(0)
        single = prop_custom.pack(np.array([[0.,0.,0.],[0.,0.,.9],[0.,.07,.2]]),
                                  np.array([[0,1,2]]),np.ones((3,3)))
        p = dict(prop,custom=single,track=dict(samples=[None]*52))
        self.assertFalse(magazine.available(p))
        self.assertNotIn('reload',prop_ui.with_reload(p,p['reload']))
        p = dict(prop,keys=[[0,'both_right']],track=p['track'])
        self.assertNotIn('reload',prop_ui.with_reload(p,p['reload']))
        self.assertIn('reload',prop)

    def test_invalid_key_order_and_overlapping_owner_are_rejected(self):
        prop = _prop(1)
        for override in [dict(seat=52),dict(insert=24),dict(hand=0),dict(hand=False),
                         dict(pickup=9),dict(release=44),dict(drop=-1),dict(drop=1.2)]:
            p = dict(prop,reload=dict(prop['reload'],**override))
            with self.assertRaises(ValueError):
                prop_motion.validate(p,52)

    def test_scrub_and_export_share_the_world_fall_and_camera_is_applied_once(self):
        with TemporaryDirectory() as folder:
            a = dict(_rig(),frames=66,folder=Path(folder))
            source = np.tile(np.eye(4),(66,len(a['names'])+1,1,1))
            source[:,:,0,3] = np.arange(66)[:,None]*.003
            np.save(a['folder']/'preview-frames.npy',source)
            p = dict(_prop(0),stance=True)
            profile = dict(version=1,layers=[],prop=p)
            move = np.eye(4)
            move[:3,:3] = prop_motion._rotation([0.,40.,0.])
            move[:3,3] = [.4,.2,.1]
            def sample(i):
                pose = layers.preview_frame(source[i],i,a,profile)
                placed = prop_view.place(pose,i,(a,p),move)
                world,_,_ = prop_view.mesh(placed)
                count = len(magazine.body(p)[0])
                v = magazine.geometry(p)[0]
                for k,mat in enumerate(placed[2][1:]):
                    segment = world[count+k*len(v):count+(k+1)*len(v)]
                    np.testing.assert_allclose(segment,v@mat[:3,:3].T+mat[:3,3],atol=1.e-6)
                return placed[2]
            end = sample(65)
            a['_prop_output'] = np.full((66,4,4),np.nan)
            layers._resolved(source,np.arange(66),a,profile)
            old,new = magazine.baked(a,profile)
            frame = a['_prop_output'] @ magazine.socket(p)
            np.testing.assert_allclose(old[:11],frame[:11])
            np.testing.assert_allclose(new[35:],frame[35:])
            self.assertGreater(old[10,1,3]-old[-1,1,3],.3)
            np.testing.assert_allclose(old[-1],old[-5])
            self.assertGreater(np.linalg.norm(new[24,:3,3]-new[35,:3,3]),.1)
            for i in [65,9,10,12,24,30,35,59]:
                matrices = np.stack((a['_prop_output'][i],old[i],new[i]))
                np.testing.assert_allclose(sample(i),move@matrices,atol=1.e-6)
            np.testing.assert_allclose(end,sample(65))
            del a['_magazine_output']
            with self.assertRaises(ValueError):
                magazine.baked(a,profile)
