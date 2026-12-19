"""Stable drop leaves the object unbound and blends only the arms."""
import unittest
from unittest.mock import patch
import numpy as np
from mocap.prop_ui import release_at, imported
from mocap.retarget import animation_layers as layers, prop_motion as motion
if __package__:
    from .test_full_body_ik import _rig
else:
    from test_full_body_ik import _rig


class ReleaseCandidateTests(unittest.TestCase):
    def setUp(self):
        self.a = dict(_rig(), frames=28)
        a = self.a
        self.raw = np.tile(np.eye(4), (a['frames'], len(a['names'])+1, 1, 1))
        self.base = dict(version=1, layers=[])
        self.prop = dict(kind='staff', motion='follow', keys=[[0,'right'],[4,'both_right']],
                         diameter_mm=32., length_cm=120., spacing_cm=26.,
                         angles=[0.,15.,0.], offset_cm=[0.]*3, stabilize=False)
        self.original = release_at(self.prop, 12, 28, resting=False)

    def test_preview_fades_local_grip_without_following_the_free_model(self):
        p = dict(self.base, prop=self.original)
        m = self.raw
        with patch.object(layers.contact_lock, 'frames_for', return_value=m):
            fixed = np.stack([layers.preview_frame(v,i,self.a,p) for i,v in enumerate(m)])
            fresh = {k:v for k,v in self.a.items() if not k.startswith('_')}
            with patch('mocap.retarget.prop_drop.release_blend', return_value={}):
                old = np.stack([layers.preview_frame(v,i,fresh,p) for i,v in enumerate(m)])
            np.testing.assert_array_equal(fixed[:12],old[:12])
            np.testing.assert_array_equal(fixed[17:],old[17:])
            for r in ('Root','Hips','Spine','LeftFoot','RightFoot'):
                np.testing.assert_array_equal(fixed[:,self.a['roles'][r]],old[:,self.a['roles'][r]])
            changed = []
            for side in ('Left','Right'):
                r=self.a['roles'][side+'Hand']
                legacy_jump=np.linalg.norm(old[12,r]-old[11,r])
                if legacy_jump > 1e-5:
                    changed.append(r)
                    self.assertLess(np.linalg.norm(fixed[12,r]-fixed[11,r]),legacy_jump*.45)
            self.assertTrue(changed)
            for i in (15,12,17,14,12):
                np.testing.assert_allclose(layers.preview_frame(m[i],i,self.a,p),fixed[i],atol=1e-9)
                np.testing.assert_allclose(motion.transform(fixed[i],i,self.a,p['prop']),
                                           motion.transform(old[i],i,fresh,p['prop']),atol=1e-9)
            np.testing.assert_array_equal(motion.timing(self.a,p['prop'],30.)[12:,:2],0.)
            curves = layers._resolved(m,np.arange(len(m)),self.a,p)
            for i in (12,15,17):
                check=layers._pose(m[i],i,self.a,{k:v[i] for k,v in curves.items()})
                np.testing.assert_allclose(check,fixed[i],atol=1e-8)

    def test_manual_hand_edit_outranks_prop_and_keeps_captured_prop_path(self):
        a = self.a
        frame = 10
        hand = a['roles']['RightHand']
        single = dict(self.prop,keys=[[0,'right']])
        old = dict(self.base, prop=single)
        before = layers.preview_frame(self.raw[frame],frame,a,old)
        path = motion.transform(before,frame,a,single)
        layer = dict(name='Hand edit',mute=False,weight=1.,keys={'RightHand':[[10,0.,0.,42.]]})
        p = dict(self.base,prop=single,layers=[layer],contacts=layers.contact_lock.settings(30.,feet=False,grip=False))
        layers.contact_lock.key(p['contacts'],'RightHand',3,len(self.raw),'auto')
        layers.contact_lock.key(p['contacts'],'RightHand',6,len(self.raw),'free')
        layers.contact_lock.key(p['contacts'],'RightHand',16,len(self.raw),'auto')
        free = layers.preview_frame(self.raw[frame],frame,a,p)
        base = layers.preview_frame(self.raw[frame],frame,a,dict(self.base,layers=[layer]))
        self.assertGreater(np.linalg.norm(free[hand]-before[hand]),.1)
        np.testing.assert_allclose(free[hand],base[hand],atol=1.e-8)
        np.testing.assert_allclose(motion.transform(free,frame,a,single),path,atol=1.e-8)
        curves = layers._resolved(self.raw,np.arange(len(self.raw)),a,p)
        for i in (5,10,16):
            expected=layers.preview_frame(self.raw[i],i,a,p)
            exported=layers._pose(self.raw[i],i,a,{k:v[i] for k,v in curves.items()})
            np.testing.assert_allclose(expected,exported,atol=1.e-8)

    def test_opening_either_hand_preserves_two_hand_continuity_and_offsets(self):
        a = self.a
        raw = self.raw.copy()
        p = dict(self.base, prop=dict(self.prop,keys=[[0,'both_right']]))
        for side in ('Left','Right'):
            raw[12:] = [layers._pose(m,f,a,{side+'ForeArm':layers._rotation(np.array([0., f-10., 0.]))})
                        for f,m in enumerate(raw[12:],12)]
        config = layers.contact_lock.settings(30.,feet=False,grip=False)
        held = [layers.preview_frame(m,i,a,p) for i,m in enumerate(raw)]
        path = []
        for f,m in enumerate(raw):
            ordinary = layers.preview_frame(m,f,a,p)
            path.append(motion.transform(ordinary,f,a,p['prop']))
        for side in ('Left','Right'):
            with self.subTest(side=side), patch.object(layers.contact_lock,'frames_for',return_value=raw):
                hand = side+'Hand'
                other = a['roles'][('Left' if side=='Right' else 'Right')+'Hand']
                wrist = a['roles'][hand]
                e = dict(p,contacts={**config,'edits':{}})
                layers.contact_lock.key(e['contacts'],hand,8,len(raw),'free')
                layers.contact_lock.key(e['contacts'],hand,11,len(raw),'free')
                layers.contact_lock.key(e['contacts'],hand,20,len(raw),'auto')
                same = layers.preview_frame(raw[8],8,a,e)
                np.testing.assert_allclose(same,held[8],atol=1.e-8)
                for f in (12,8,19,10,20):
                    pose=layers.preview_frame(raw[f],f,a,e)
                    np.testing.assert_allclose(pose[other],held[f][other],atol=1.e-8)
                    np.testing.assert_allclose(motion.transform(pose,f,a,p['prop']),path[f],atol=1.e-8)
                # The free arm tracks underlying motion rather than holding a world-space pose.
                later=layers.preview_frame(raw[15],15,a,e)
                self.assertGreater(np.linalg.norm(later[wrist]-same[wrist]),1.e-3)
                # Explicit FK animation is layered on the offset, but never moves the other hand.
                authored=dict(e,layers=[dict(name='Free edit',mute=False,weight=1.,
                                            keys={hand:[[8,0.,0.,0.],[15,0.,0.,25.]]})])
                edit=layers.preview_frame(raw[15],15,a,authored)
                self.assertGreater(np.linalg.norm(edit[wrist]-later[wrist]),.05)
                np.testing.assert_allclose(edit[other],held[15][other],atol=1.e-8)
                curves=layers._resolved(raw,np.arange(len(raw)),a,authored)
                rebake=layers._pose(raw[15],15,a,{k:v[15] for k,v in curves.items()})
                np.testing.assert_allclose(rebake,edit,atol=1.e-8)

    def test_regrip_approaches_the_key_without_pulling_the_other_hand(self):
        a = self.a
        raw = self.raw
        c = layers.contact_lock
        held = dict(self.base,prop=dict(self.prop,keys=[[0,'both_right']]))
        config = c.settings(30.,feet=False,grip=False)
        free = dict(held,contacts=config,layers=[
            dict(name='Reach away',mute=False,weight=1.,keys={'RightHandIK':[[4,0.,0.,0.],[11,8.,-10.,0.]]})])
        c.key(config,'RightHand',4,len(raw),'free')
        c.key(config,'RightHand',20,len(raw),'auto')
        roles = a['roles']
        def wrist(profile,f):
            pose=layers.preview_frame(raw[f],f,a,profile)
            return pose,(pose[roles['RightHand']]@a['bind'][roles['RightHand']])[:3,3]
        with patch.object(c,'frames_for',return_value=raw):
            with patch.object(layers,'_grip_approach',return_value=None):
                _, old_before=wrist(free,19)
                _, old_after=wrist(free,20)
                early,_=wrist(free,11)
            near,before=wrist(free,19)
            after,end=wrist(free,20)
            np.testing.assert_allclose(after,wrist(free,20)[0],atol=1.e-10)
            np.testing.assert_allclose(wrist(free,11)[0],early,atol=1.e-10)
            np.testing.assert_allclose(near[roles['LeftHand']],wrist(held,19)[0][roles['LeftHand']],atol=1.e-8)
            self.assertLess(np.linalg.norm(end-before), np.linalg.norm(old_after-old_before)*.65)

    def test_released_fingers_fade_to_mocap_without_moving_wrist_or_overwriting_keys(self):
        a = dict(_rig(), frames=24)
        names, roles, parents = a['names'], a['roles'], a['parents']
        sockets = {}
        fingers = {}
        grip = layers._rotation(np.array([0., 0., 63.]))
        for side in ('Left','Right'):
            hand, finger = side+'Hand', side+'HandIndex1'
            names.append(finger)
            roles[finger] = len(names)-1
            parents.append(roles[hand])
            bind = a['bind'][roles[hand]].copy()
            bind[0,3] += .035
            a['bind'] = np.concatenate((a['bind'],bind[None]))
            sockets[hand] = (a['bind'][roles[hand]], {finger:grip})
            fingers[hand] = finger
        a['order'] = layers._order(parents)
        bare = np.tile(np.eye(4),(a['frames'],len(names)+1,1,1))
        own = fingers['RightHand']
        other = fingers['LeftHand']
        for f in range(len(bare)):
            bare[f] = layers._pose(bare[f],f,a,{own:layers._rotation(np.array([0.,0.,float(f)]))})

        def local(pose, role):
            world = pose[:len(names)] @ a['bind']
            idx = roles[role]
            return np.linalg.solve(world[parents[idx]],world[idx])

        contacts = layers.contact_lock.settings(30.,feet=False,grip=False)
        held = dict(self.base,prop=dict(self.prop,keys=[[0,'both_right']]))
        free = dict(held,contacts=contacts)
        for f, state in ((5,'free'),(8,'free'),(20,'auto')):
            layers.contact_lock.key(contacts,'RightHand',f,len(bare),state)
        with patch.object(motion,'_basic_hands',return_value=sockets):
            held_start = layers.preview_frame(bare[5],5,a,held)
            opened = [layers.preview_frame(bare[f],f,a,free) for f in range(len(bare))]
            np.testing.assert_allclose(opened[5],held_start,atol=1.e-8)
            errors = [np.linalg.norm(local(opened[f],own)-local(bare[f],own)) for f in range(5,12)]
            self.assertTrue(all(x>y for x,y in zip(errors[:5],errors[1:6])),errors)
            self.assertLess(max(errors[5:]),1.e-8)
            for f in (5,8,11,17,20):
                reference=layers.preview_frame(bare[f],f,a,held)
                np.testing.assert_allclose(local(opened[f],other),local(reference,other),atol=1.e-8)
            np.testing.assert_allclose(local(opened[20],own),local(layers.preview_frame(bare[20],20,a,held),own),atol=1.e-8)
            authored=dict(free,layers=[dict(name='Finger edit',mute=False,weight=1.,
                                           keys={own:[[5,0.,0.,25.],[8,0.,0.,0.]]})])
            for f in (5,7,8):
                edited=layers.preview_frame(bare[f],f,a,authored)
                expected=layers.preview_frame(bare[f],f,a,dict(self.base,layers=authored['layers']))
                np.testing.assert_allclose(local(edited,own),local(expected,own),atol=1.e-8)
                for role in ('RightHand','LeftHand'):
                    np.testing.assert_allclose(edited[roles[role]],opened[f][roles[role]],atol=1.e-8)
            curves=layers._resolved(bare,np.arange(len(bare)),a,free)
            for f in (5,7,8,11,20):
                rebuilt=layers._pose(bare[f],f,a,{k:v[f] for k,v in curves.items()})
                np.testing.assert_allclose(rebuilt,opened[f],atol=1.e-8)

    def test_choose_lead_without_automatic_second_hand(self):
        from types import SimpleNamespace
        from mocap.retarget.prop_custom import pack
        cube=np.array([[x,y,z] for y in (-.6,.6) for x,z in [(-.02,-.02),(.02,-.02),(.02,.02),(-.02,.02)]])
        faces=[[0,1,2],[0,2,3],[4,6,5],[4,7,6],[0,4,5],[0,5,1],
               [1,5,6],[1,6,2],[2,6,7],[2,7,3],[3,7,4],[3,4,0]]
        custom=pack(cube,faces,np.full_like(cube,.6))
        editor=SimpleNamespace(anchors=self.a,fps=30.,n=len(self.raw))
        for keys,wanted in (([[0,'both_left'],[6,'right']],'left'),
                            ([[0,'right'],[9,'both_right']],'right')):
            with patch('mocap.prop_autogrip.capture_grip',return_value=keys):
                got=imported(editor,custom)
                self.assertEqual(got['keys'],[[0,wanted]])


if __name__ == '__main__':
    unittest.main()
