"""A single detached magazine must neither add a spare nor alter palm IK."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from mocap import prop_view
from mocap.retarget import animation_layers as layers, contact_lock, magazine, prop_custom
from mocap.retarget import prop_export, prop_motion as motion
if __package__:
    from .test_full_body_ik import _rig
    from .test_magazine_hand import _prop
else:
    from test_full_body_ik import _rig
    from test_magazine_hand import _prop


def _ejection(drop=8,**changes):
    p = dict(_prop(0),keys=[[0,'both_right']],reload=dict(drop=drop))
    p.update(changes)
    return p


def _scene(folder,n=54):
    a = dict(_rig(),frames=n,folder=Path(folder))
    frames = np.tile(np.eye(4),(n,len(a['names'])+1,1,1))
    frames[:,:,0,3] = np.arange(n)[:,None]*.005
    np.save(a['folder']/'preview-frames.npy',frames)
    return a,frames


class MagazineEjectionTests(unittest.TestCase):
    def test_strict_single_release_does_not_require_a_free_hand(self):
        for side in motion.MODES:
            for frame in (0,10):
                p = _ejection(frame,keys=[[0,side]])
                self.assertIs(motion.validate(p,12),p)
        p = _ejection(8,drop_frame=9)
        self.assertIs(motion.validate(p,12),p)
        for event in (None,{},[],{'drop':False},{'drop':1.5},{'drop':-1},{'drop':11},
                      {'drop':0,'hand':0},{'drop':1,'pickup':2},{'drop':7,'extra':0}):
            with self.subTest(event=event),self.assertRaises(ValueError):
                motion.validate(_ejection(reload=event),12)
        for drop in (7,8):
            with self.assertRaises(ValueError):
                motion.validate(_ejection(8,drop_frame=drop),12)
        with self.assertRaises(ValueError):
            motion.validate(_ejection(0),1)
        sheet = prop_custom.pack([[0.,0.,0.],[0.,0.,.9],[0.,.07,.2]],[[0,1,2]],np.ones((3,3)))
        with self.assertRaises(ValueError):
            motion.validate(_ejection(custom=sheet),12)

    def test_same_solved_pose_and_weapon_before_and_after_ejection(self):
        with TemporaryDirectory() as folder:
            a,frames = _scene(folder)
            for side in ('left','right'):
                for carry in (None,dict(offset_cm=[2.,5.,1.],angles=[0.,15.,12.])):
                    prop = _ejection(keys=[[0,'both_'+side],[10,side],[34,'both_'+side]])
                    if carry:
                        prop['carry'] = carry
                    profile = dict(version=1,layers=[],prop=prop)
                    baseline = deepcopy(profile)
                    del baseline['prop']['reload']
                    with patch('mocap.retarget.magazine_hand.constrain') as loading_hand:
                        for i in (0,8,7,9,10,30,34,53):
                            raw = layers.preview_frame(frames[i],i,a,baseline)
                            expected = motion.transform(raw,i,a,baseline['prop'])
                            pose = layers.preview_frame(frames[i],i,a,profile)
                            weapon = motion.transform(pose,i,a,prop)
                            np.testing.assert_array_equal(raw,pose)
                            np.testing.assert_array_equal(expected,weapon)
                            self.assertIsNone(magazine.current(pose,i,a,prop,weapon))
                        loading_hand.assert_not_called()
                    self.assertNotIn('_magazine_current',a)

    def test_scrubbing_bake_and_following_weapon_release_are_independent(self):
        with TemporaryDirectory() as folder:
            a,frames = _scene(folder)
            prop = _ejection(drop_frame=19)
            profile = dict(version=1,layers=[],prop=prop,
                           contacts=contact_lock.settings(25.,feet=False,grip=False))
            motion.validate(prop,len(frames))

            def sample(i):
                pose = layers.preview_frame(frames[i],i,a,profile)
                weapon = motion.transform(pose,i,a,prop)
                old,new = magazine.preview(pose,i,a,prop,weapon)
                self.assertIsNone(new)
                return weapon,old

            # Jump to a point where both items have already landed.
            last = sample(53)
            a['_prop_output'] = np.full((len(frames),4,4),np.nan)
            layers._resolved(frames,np.arange(len(frames)),a,profile)
            self.assertNotIn('_magazine_output',a)
            old,new = magazine.baked(a,profile)
            self.assertIsNone(new)
            weapon = motion.baked(a,profile)
            seated = weapon @ magazine.socket(prop)
            np.testing.assert_allclose(old[:9],seated[:9],atol=1.e-7)
            self.assertGreater(np.linalg.norm(old[9]-seated[9]),.001)
            self.assertGreater(old[8,1,3]-old[19,1,3],.3)
            self.assertGreater(weapon[19,1,3]-weapon[-1,1,3],.3)
            self.assertGreater(np.linalg.norm(old[-1]-seated[-1]),.1)
            np.testing.assert_allclose(old[-1],old[-5])
            for i in (53,1,8,9,16,19,20,45,19,9):
                np.testing.assert_allclose(sample(i),(weapon[i],old[i]),atol=1.e-6)
            np.testing.assert_allclose(last,sample(53),atol=1.e-6)

    def test_first_frame_drop_and_previous_replacement_cache(self):
        with TemporaryDirectory() as folder:
            a,frames = _scene(folder,2)
            p = _ejection(0)
            profile = dict(version=1,layers=[],prop=p)
            pose = layers.preview_frame(frames[0],0,a,profile)
            first = motion.transform(pose,0,a,p)
            a['_prop_output'] = np.stack((first,first))
            a['_magazine_output'] = np.full_like(a['_prop_output'],np.nan)
            a['_magazine_current'] = p,0,np.eye(4)
            old,new = magazine.baked(a,profile)
            self.assertIsNone(new)
            self.assertIsNone(magazine.current(pose,0,a,p,first))
            np.testing.assert_allclose(old[0],first @ magazine.socket(p))
            self.assertTrue(np.isfinite(old).all())
            self.assertGreater(np.linalg.norm(old[1]-old[0]),.001)

    def test_preview_and_export_use_exactly_one_detachable_copy(self):
        with TemporaryDirectory() as folder:
            a,frames = _scene(folder,40)
            p = _ejection(5,placement=dict(scale=.95,angles=[5.,12.,-8.],offset_cm=[2.,0.,1.]))
            profile = dict(version=1,layers=[],prop=p)
            a['_prop_output'] = np.full((len(frames),4,4),np.nan)
            layers._resolved(frames,np.arange(len(frames)),a,profile)
            tracks = prop_export.tracks(a,profile)
            self.assertEqual(set(tracks),{'RGB_Prop','RGB_Magazine'})
            camera = np.eye(4)
            camera[:3,:3] = motion._rotation([4.,31.,6.])
            camera[:3,3] = [.07,.1,.02]
            body,mag = magazine.body(p),magazine.geometry(p)
            for frame in (0,5,6,39):
                pose = layers.preview_frame(frames[frame],frame,a,profile)
                item = prop_view.place(pose,frame,(a,p),camera)
                world,faces,_ = prop_view.mesh(item)
                self.assertEqual(len(faces),len(body[1])+len(mag[1]))
                self.assertEqual(len(world),len(body[0])+len(mag[0]))
                expected = camera @ tracks['RGB_Magazine'][frame]
                np.testing.assert_allclose(item[2][1],expected,atol=1.e-7)
                np.testing.assert_allclose(world[len(body[0]):],
                                           mag[0] @ expected[:3,:3].T+expected[:3,3],atol=1.e-6)
