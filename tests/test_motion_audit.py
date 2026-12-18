"""Numerical checks for the same read-only preview used by Motion Audit."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest

import numpy as np

from mocap.motion_audit import analyse, automatic, Cancelled
from mocap.retarget import animation_layers as layers, contact_lock
from mocap.retarget.mapping import NAMES, PARENTS


class MotionAuditTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = folder = Path(temp.name)
        self.n = 120
        names = sorted(NAMES)
        ids = {role:names.index(role) for role in NAMES}
        ids['Root'] = ids['Hips']
        parents = [-1]*len(names)
        for i in range(1,len(NAMES)):
            parents[ids[NAMES[i]]] = ids[NAMES[PARENTS[i]]]
        bind = np.tile(np.eye(4),(len(names),1,1))
        bind[:,:3,:3] *= .01
        bind[:,1,3] = 1.
        for side,sign in [('Left',1),('Right',-1)]:
            for role,x,y,z in [('Arm',.21,1.4,0.),('ForeArm',.50,1.4,.04),('Hand',.78,1.4,0.),
                               ('UpLeg',.1,1.,0.),('Leg',.1,.5,.04),('Foot',.1,.08,0.),('ToeBase',.1,.03,.13)]:
                bind[ids[side+role],:3,3] = [sign*x,y,z]
        data = dict(version=1,frames=self.n,roles=ids,parents=parents,names=names,bind=bind.tolist())
        (folder/'animation-anchors.json').write_text(json.dumps(data),encoding='utf8')
        self.raw = np.tile(np.eye(4,dtype=np.float32),(self.n,len(names)+1,1,1))
        np.save(folder/'preview-frames.npy',self.raw)
        self.track = [[i,0.,0.,(-1.)**i] for i in range(self.n)]
        self.profile = dict(version=1, contacts=contact_lock.settings(30.,feet=False,grip=False),
                            layers=[dict(name='Keys',weight=1.,mute=False,keys={'LeftForeArm':self.track})])

    def test_selects_an_additive_layer_and_remeasures_actual_poses(self):
        original = deepcopy(self.profile)
        updates = []
        result = analyse(self.folder,self.profile,30.,smooth=True,progress=updates.append)
        self.assertEqual(self.profile,original)
        np.testing.assert_array_equal(np.load(self.folder/'preview-frames.npy'),self.raw)
        self.assertEqual(updates,sorted(updates))
        self.assertEqual((updates[0],updates[-1]),(0,100))
        self.assertEqual(len(result['trials']),2)
        before,after = result['before'],result['after']
        self.assertEqual(before['peaks'][0]['role'],'LeftHand')
        self.assertLess(after['metrics']['noise_mm'],before['metrics']['noise_mm']*.5)
        self.assertLess(after['affected'],before['affected'])
        self.assertIsNone(before['metrics']['grip'])
        self.profile['layers'].append(result['layer'])
        recomputed = analyse(self.folder,self.profile,30.)['before']
        np.testing.assert_allclose(recomputed['risk'],after['risk'],atol=1.e-5)
        self.profile['layers'][-1]['mute'] = True
        np.testing.assert_array_equal(analyse(self.folder,self.profile,30.)['before']['risk'],before['risk'])

    def test_auto_pulse_bake_protects_source_contacts_handoffs_and_rod(self):
        anchors = layers.load_anchors(self.folder)
        poses = np.stack([layers.preview_frame(m,i,anchors,self.profile)
                          for i,m in enumerate(self.raw)])
        np.save(self.folder/'preview-frames.npy', poses)
        source = np.zeros((self.n,4),bool)
        source[12:19,2] = True
        envelope = np.zeros((self.n,2))
        envelope[33:39,0] = .25
        rod = np.zeros((self.n,2,7))
        rod[65:78,0,6] = .5
        np.savez(self.folder/'motion-source-contacts.npz',active=source)
        np.savez(self.folder/'motion-mixamo-contact-plan.npz',handoff_envelope=envelope)
        np.save(self.folder/'handle-preview.npy',rod)
        fresh = dict(self.profile,layers=[])
        out,info = automatic(anchors,fresh,30.)
        self.assertTrue(info['applied'])
        self.assertLess(info['after']['noise_mm'],info['before']['noise_mm']*.7)
        self.assertFalse(fresh['layers'])
        layer, = out['layers']
        self.assertIn('Pulse Auto',layer['name'])
        for i in np.flatnonzero(source[:,2] | (envelope[:,0]>0) | (rod[:,0,6]>0)):
            np.testing.assert_array_equal(layers.preview_frame(poses[i],i,anchors,out),poses[i])
        layer['mute'] = True
        rerun,info = automatic(anchors,out,30.)
        self.assertIs(rerun,out)
        self.assertFalse(info['applied'])
        for i,m in enumerate(poses):
            np.testing.assert_array_equal(layers.preview_frame(m,i,anchors,out),m)

    def test_auto_avoids_full_solve_on_clean_data_or_previous_edits(self):
        from unittest.mock import patch
        anchors = layers.load_anchors(self.folder)
        with patch('mocap.motion_audit.analyse',side_effect=AssertionError):
            fresh = dict(self.profile,layers=[])
            self.assertEqual(automatic(anchors,fresh,30.)[1]['reason'],'smooth')
            self.assertIs(automatic(anchors,self.profile,30.)[0],self.profile)
            contact_lock.override(fresh['contacts'],'RightHand',3,49,'free')
            self.assertEqual(automatic(anchors,fresh,30.)[1]['reason'],'existing')

    def test_auto_filters_shared_drift_but_preserves_a_punch_and_grip(self):
        anchors = layers.load_anchors(self.folder)
        i = np.arange(self.n)
        # A translating actor, sub-centimetre coherent shake and one strike.
        self.raw[:,:-1,0,3] = (.01*i+.0015*(-1.)**i)[:,None]
        wrist = anchors['roles']['RightHand']
        self.raw[60:64,wrist,2,3] += [.13,.25,.13,.01]
        np.save(self.folder/'preview-frames.npy',self.raw)
        rod = np.zeros((self.n,2,7))
        rod[16:25,0,6] = .25
        np.save(self.folder/'handle-preview.npy',rod)
        fresh = dict(self.profile,layers=[])
        out,info = automatic(anchors,fresh,30.)
        self.assertTrue(info['applied'])
        self.assertLess(info['after']['body_mm'],.75*info['before']['body_mm'])
        layer, = out['layers']
        self.assertIn('Root',layer['keys'])
        for frame in [0,1,118,119,*range(14,27),*range(58,66)]:
            self.assertEqual(layers.value(layer,'Root',frame),[0.,0.,0.])
        self.assertLessEqual(np.linalg.norm(np.asarray(layer['keys']['Root'])[:,1:],axis=1).max(),.25)
        self.assertIs(automatic(anchors,out,30.)[0],out)
        self.assertIsNone(analyse(self.folder,fresh,30.,smooth=True)['layer'])
        np.testing.assert_array_equal(np.load(self.folder/'preview-frames.npy'),self.raw)

    def test_auto_small_head_tremor_does_not_move_the_hands(self):
        anchors = layers.load_anchors(self.folder)
        self.profile['layers'][0]['keys'] = {'Head':self.track}
        poses = np.stack([layers.preview_frame(m,i,anchors,self.profile)
                          for i,m in enumerate(self.raw)])
        np.save(self.folder/'preview-frames.npy',poses)
        out,info = automatic(anchors,dict(self.profile,layers=[]),30.)
        self.assertTrue(info['applied'])
        self.assertLess(info['after']['head_deg'],.65*info['before']['head_deg'])
        self.assertEqual(list(out['layers'][0]['keys']),['Head'])
        hands = [anchors['roles'][s+'Hand'] for s in ('Left','Right')]
        for i,m in enumerate(poses):
            np.testing.assert_array_equal(layers.preview_frame(m,i,anchors,out)[hands],m[hands])

    def test_auto_preserves_smooth_polynomial_travel(self):
        anchors = layers.load_anchors(self.folder)
        t = np.linspace(0.,1.,self.n)
        self.raw[:,:-1,2,3] = (t*t*(3.-2.*t))[:,None]
        np.save(self.folder/'preview-frames.npy',self.raw)
        fresh = dict(self.profile,layers=[])
        self.assertIs(automatic(anchors,fresh,30.)[0],fresh)

    def test_auto_combines_arm_and_root_in_one_removable_layer(self):
        anchors = layers.load_anchors(self.folder)
        poses = np.stack([layers.preview_frame(m,i,anchors,self.profile)
                          for i,m in enumerate(self.raw)])
        poses[:,:-1,2,3] += (.001*(-1.)**np.arange(self.n))[:,None]
        np.save(self.folder/'preview-frames.npy',poses)
        updates = []
        fresh = dict(self.profile,layers=[])
        out,info = automatic(anchors,fresh,30.,updates.append)
        self.assertTrue(info['applied'])
        self.assertEqual(updates,sorted(updates))
        layer, = out['layers']
        self.assertIn('Root',layer['keys'])
        self.assertIn('LeftForeArm',layer['keys'])
        self.assertLess(info['after']['noise_mm'],info['before']['noise_mm']*.5)
        layer['mute'] = True
        for i,m in enumerate(poses):
            np.testing.assert_array_equal(layers.preview_frame(m,i,anchors,out),m)

    def test_protects_the_burst_stop_and_a_baked_grip_even_when_unlocked(self):
        handle = np.zeros((self.n,2,7),np.float32)
        handle[20:40,0,6] = 1.
        handle[19,0,6] = handle[40,0,6] = .25
        np.save(self.folder/'handle-preview.npy',handle)
        for i in range(70,76):
            self.track[i][3] += (i-69)*10.
        for i in range(76,self.n):
            self.track[i][3] += 60.
        result = analyse(self.folder,self.profile,30.,smooth=True)
        self.assertIsNotNone(result['layer'])
        for role in result['layer']['keys']:
            for frame in [*range(19,41),*range(69,78)]:
                self.assertEqual(layers.value(result['layer'],role,frame),[0.,0.,0.])

    def test_no_layer_for_clean_motion_or_a_locked_take(self):
        self.profile['layers'].clear()
        r = analyse(self.folder,self.profile,30.,smooth=True)
        self.assertIsNone(r['layer'])
        self.assertFalse(r['before']['peaks'])
        self.assertEqual(r['reason'],'smooth')
        handle = np.zeros((self.n,2,7),np.float32)
        handle[:,:,6] = 1.
        np.save(self.folder/'handle-preview.npy',handle)
        r = analyse(self.folder,self.profile,30.,smooth=True)
        self.assertEqual(r['reason'],'busy')
        self.assertIsNone(r['before']['metrics']['noise_mm'])

    def test_unreachable_pinned_foot_has_a_target_error_and_can_cancel(self):
        target = np.eye(4)
        target[:3,3] = [2.,.08,0.]
        contact_lock.override(self.profile['contacts'],'LeftFoot',30,40,'pin',target)
        r = analyse(self.folder,self.profile,30.)
        peak = r['before']['peaks'][0]
        self.assertEqual((peak['key'],peak['role']),('support','LeftFoot'))
        self.assertTrue(30 <= peak['frame'] < 40)
        stop = Event()
        with self.assertRaises(Cancelled):
            analyse(self.folder,self.profile,30.,smooth=True,cancel=stop,
                    progress=lambda pct:stop.set() if pct>5 else None)
