"""One item, a moving body, independently timed hands and a portable clip."""
import unittest
from copy import deepcopy
from tempfile import TemporaryDirectory

import numpy as np

from mocap import prop_ui
from mocap.prop_binding import bind, rebind
from mocap.retarget import animation_layers as layers, prop_motion as motion
from mocap.retarget.prop_observation import adjust
if __package__:
    from .test_full_body_ik import _rig
else:
    from test_full_body_ik import _rig


class MotionTest(unittest.TestCase):
    def setUp(self):
        self.anchors = dict(_rig(),frames=40)
        self.prop = dict(kind='sword',diameter_mm=32.,length_cm=120.,spacing_cm=16.,motion='strike',
                         keys=[[0,'right'],[11,'both_right'],[24,'left'],[34,'right']],
                         offset_cm=[0.]*3,angles=[0.]*3,stance=True)
        self.profile = dict(version=1,layers=[],prop=self.prop)
        self.base = np.tile(np.eye(4),(40,1+len(self.anchors['names']),1,1))

    def test_seek_and_export(self):
        a = self.anchors
        a['_prop_output'] = np.full((40,4,4),np.nan)
        layers.validate(self.profile,40,a['roles'])
        layers._resolved(self.base,np.arange(40),a,self.profile)
        baked = motion.baked(a,self.profile)
        weights = motion.timing(a,self.prop,30.)
        self.assertTrue(np.all(weights[:,:2].max(1)==1.))
        for f in reversed(range(40)):
            pose = layers.preview_frame(self.base[f],f,a,self.profile)
            t = motion.transform(pose,f,a,self.prop)
            np.testing.assert_allclose(baked[f],t,atol=1.e-7)
            for i,h in enumerate(motion.HANDS):
                if weights[f,i]==1.:
                    socket = motion._hands(a,self.prop)[h][0]
                    palm = pose[a['roles'][h]] @ socket
                    np.testing.assert_allclose(palm[:3,3],t[:3,3]+t[:3,1]*motion._slot(self.prop,i),atol=.0002)
                    np.testing.assert_allclose(palm[:3,1],t[:3,1],atol=.0001)
        self.assertGreater(np.ptp(baked[:,1,3]),.1)

    def test_duplicate_keys_and_invalid_state(self):
        for item in (dict(keys=[[1,'right']]),dict(keys=[[0,'left'],[0,'right']]),dict(length_cm=25.),
                     dict(keys=[[0,'both']]),dict(offset_cm=[0,'x',0]),dict(angles=[1.,np.nan,1.]),
                     dict(kind='../model'),dict(diameter_mm=True)):
            with self.assertRaises(ValueError):
                layers.validate(dict(self.profile,prop=dict(self.prop,**item)),40)

    def firearm(self,kind,lead):
        rifle = kind=='rifle'
        return dict(self.prop,kind=kind,motion='guard',length_cm=96. if rifle else 22.,
                    spacing_cm=26. if rifle else 0.,keys=[[0,'both_'+lead]],stance=False)

    def test_two_hands_mirror_and_stock(self):
        a = self.anchors
        arms = np.stack([a['bind'][a['roles'][side+'Arm'],:3,3] for side in ('Left','Right')])
        for kind in motion.FIREARMS:
            for lead,side in enumerate(('left','right')):
                prop = self.firearm(kind,side)
                profile = dict(self.profile,prop=prop)
                layers.validate(profile,40,a['roles'])
                pose = layers.preview_frame(self.base[0],0,a,profile)
                item = motion.transform(pose,0,a,prop)
                hands = motion._hands(a,prop,lead)
                for j,h in enumerate(motion.HANDS):
                    palm = pose[a['roles'][h]] @ hands[h][0]
                    np.testing.assert_allclose(palm,item @ motion.socket_frame(prop,j,lead),atol=.0002)
                if kind=='rifle':
                    # The short arm on this rig causes the solver to pivot
                    # the prop around the original guard contact.
                    forward = np.array([0.,-.1,1.])/np.sqrt(1.01)
                    target = motion.shoulder_point(arms,np.eye(3),lead,forward)
                    np.testing.assert_allclose((item @ np.r_[motion.butt(prop),1.])[:3],target,atol=.0002)
                else:
                    gap = np.linalg.norm(motion.socket_frame(prop,0,lead)[:3,3]-
                                         motion.socket_frame(prop,1,lead)[:3,3])
                    self.assertTrue(.02<gap<.05)

    def test_video_track_is_portable_and_returns_to_capture_in_gap(self):
        p = self.firearm('pistol','left')
        points = [.3,.6,.7,.2]
        rows = [points+[0. if 15<=f<24 else 1.] for f in range(40)]
        with TemporaryDirectory() as source:
            track = bind(source,(640,320),p,[[0,*points]],rows)
            self.assertNotIn(source,str(track))
        p.update(track=track,motion='video')
        motion.validate(p,40)
        basis = np.eye(3)[:,[1,2,0]]
        axis = adjust(p,0,basis,2)[0][:,2]
        np.testing.assert_allclose(axis,[-2/np.sqrt(5),1/np.sqrt(5),0.],atol=1.e-6)
        np.testing.assert_allclose(adjust(p,16,basis,2)[0],basis)
        a = self.anchors
        def at(frame,prop):
            pose = layers.preview_frame(self.base[frame],frame,a,dict(self.profile,prop=prop))
            return motion.transform(pose,frame,a,prop)
        np.testing.assert_allclose(at(19,p),at(19,dict(p,motion='follow')),atol=1.e-6)
        np.testing.assert_allclose(at(39,p),at(0,p),atol=1.e-6)
        self.assertGreater(np.linalg.norm(at(19,p)-at(0,p)),.1)
        for bad in (None,dict(track,path='local.mp4'),dict(track,marks=[]),dict(track,samples=rows),
                    dict(track,samples=track['samples'][1:])):
            with self.assertRaises(ValueError):
                motion.validate(dict(p,track=bad),40)
        for col,val in ((0,np.nan),(4,1.3),(5,0.),(9,.3),(12,.2)):
            invalid = deepcopy(p)
            invalid['track']['samples'][0][col] = val
            with self.assertRaises(ValueError):
                motion.validate(invalid,40)

    def test_new_lead_clears_only_the_unavailable_palm_registration(self):
        p = self.firearm('pistol','right')
        points = [.3,.6,.7,.2]
        with TemporaryDirectory() as source:
            track = bind(source,(640,320),p,[[0,*points]],[points+[1.]]*40)
        for sample in track['samples']:
            sample[11] = .033
        old = p['keys']
        p.update(track=track,keys=[[0,'right'],[12,'both_left'],[30,'right']])
        moved = rebind(None,p,old)
        self.assertEqual(moved['marks'],track['marks'])
        self.assertEqual([r[11] for r in moved['samples']],[.033]*12+[0.]*18+[.033]*10)
        self.assertTrue(all(r[11]==.033 for r in track['samples']))
        p['keys'] = [[0,'right']]
        self.assertIs(rebind(None,p,old),track)

    def test_fore_end_release_respects_edit(self):
        # Use the short fore-end for the 54 cm arms on this test rig.
        p = dict(self.firearm('rifle','right'),length_cm=78.,spacing_cm=22.)
        profile = dict(self.profile,prop=p)
        a = self.anchors
        held = layers.preview_frame(self.base[0],0,a,profile)
        profile['prop'] = dict(p,keys=[[0,'both_right'],[10,'right'],[28,'both_right']])
        goals = {}
        motion.constrain(held,19,a,profile,goals)
        idx = a['roles']['LeftHand']
        wrist = (held[idx] @ a['bind'][idx])[:3,3]
        self.assertGreater(np.linalg.norm(goals['LeftHand'][0]-wrist),.04)
        manual = {'LeftHand':(wrist,None,1.)}
        motion.constrain(held,19,a,profile,manual)
        np.testing.assert_allclose(manual['LeftHand'][0],wrist)
        free = {}
        motion.constrain(self.base[0],19,a,profile,free)
        self.assertNotIn('LeftHand',free)

    def test_replace_and_remove_grip_change(self):
        old = deepcopy(self.prop['keys'])
        changed = prop_ui.change(old,11,'both_left')
        self.assertEqual(changed[1],[11,'both_left'])
        self.assertEqual(motion.mode(dict(self.prop,keys=changed),12),'both_left')
        self.assertEqual(prop_ui.change(changed,11,None),[old[0],*old[2:]])
        self.assertEqual(prop_ui.change(changed,0,None),changed)
        self.assertEqual(old,self.prop['keys'])

    def test_short_tail_and_followed_handoff(self):
        a = self.anchors
        for edge in (1,2,38,39):
            prop = dict(self.prop,motion='follow',stance=False,keys=[[0,'right'],[edge,'left']])
            posed = dict(self.profile,prop=prop)
            weights = motion.timing(a,prop,60.)
            self.assertTrue(np.all(weights[:,:2].max(1)==1.))
            for f in range(max(0,edge-4),min(edge+4,len(self.base))):
                pose = layers.preview_frame(self.base[f],f,a,posed)
                self.assertTrue(np.isfinite(motion.transform(pose,f,a,prop)).all())

    def test_follow_and_manual_offset_are_rigid(self):
        pose = self.base[0]
        for kind in motion.KINDS:
            prop = dict(self.prop,motion='follow',kind=kind,angles=[4.,0.,5.],offset_cm=[0.,2.,1.])
            channels = dict(self.profile,prop=prop)
            result = layers.preview_frame(pose,0,self.anchors,channels)
            prop_world = motion.transform(result,0,self.anchors,prop)
            np.testing.assert_allclose(prop_world[:3,:3].T @ prop_world[:3,:3],np.eye(3),atol=1.e-6)
            self.assertTrue(np.isfinite(prop_world).all())
