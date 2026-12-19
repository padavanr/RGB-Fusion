"""Visible free fall, handoff and independent video observations."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from mocap import prop_autogrip as grip
if __package__:
    from .test_prop_autogrip import SIZE, fixture
else:
    from test_prop_autogrip import SIZE, fixture


class FallTests(unittest.TestCase):
    def test_explicit_release_preserves_handoff_and_frees_both_hands(self):
        from mocap.prop_ui import release_at
        from mocap.retarget import prop_drop, prop_motion as motion
        base=dict(kind='staff', motion='follow', keys=[[0,'right'],[4,'both_right']],
                  diameter_mm=32.,length_cm=120.,spacing_cm=20.,angles=[0.]*3,offset_cm=[0.]*3)
        released=release_at(base,8,16)
        self.assertEqual(released['drop_frame'],7)
        self.assertTrue(released['resting'])
        self.assertEqual(released['keys'],base['keys'])
        a={'frames':16}
        table=motion.timing(a,released,30.)
        np.testing.assert_array_equal(table[7,:2],[1,1])
        np.testing.assert_array_equal(table[8:,:2],np.zeros((8,2)))
        goals={'LeftHand':object()}
        with patch.object(prop_drop,'prepare') as prepare, patch.object(prop_drop,'let_go') as let_go:
            self.assertEqual(motion.constrain(None,8,a,{'prop':released},goals),{})
            prepare.assert_called_once()
            let_go.assert_not_called()
        self.assertEqual(list(goals),['LeftHand'])
        self.assertEqual(release_at(released,None,16),base)
        alternate=dict(base,keys=[[0,'right'],[4,'both_right'],[8,'left']])
        replay=release_at(alternate,8,16)
        np.testing.assert_array_equal(motion.timing({'frames':16},replay,30.),table)
        self.assertEqual(release_at(replay,None,16),alternate)
        self.assertFalse(release_at(base,1,16,resting=False)['resting'])
        for bad in (-1,0,16,1.5,True):
            with self.assertRaises(ValueError):
                release_at(base,bad,16)

    def trajectory(self, kind='rifle', fps=30., spin=0.):
        self.kind = kind
        self.fps = fps
        self.start = round(.7*fps)
        n = round(2*fps)
        t = np.maximum(0.,np.arange(n)-self.start)/fps
        self.shift = 400.*np.minimum(.75,4.905*t*t)
        length,left,right = {'rifle':(1.,.59,.30),'sword':(.88,-.20,-.10),
                             'pistol':(.22,.04,.04)}[kind]
        self.points = np.tile([300.+200.*length,200.],(n,2,1))
        self.points[:,:,1] += self.shift[:,None]
        axis = np.column_stack((np.cos(t*spin),np.sin(t*spin)))
        self.points += 200.*length*axis[:,None,:]*np.array([[[-1.],[1.]]])
        self.hands = np.tile([[300.+400.*left,200.],[300.+400.*right,200.]],(n,1,1))
        self.visible = np.ones(n,bool)
        self.score = np.ones((n,2))
        self.open = np.zeros((n,2),bool)
        self.scale = np.full(n,400.)

    def detect(self):
        return grip._release({'kind':self.kind},self.points,self.visible,self.hands,
                             self.score,self.open,self.scale,self.fps)

    def test_onset_from_observed_gravity_with_different_frame_rates(self):
        for fps in (15.,23.976,25.,30.,50.,59.94,120.):
            for kind in ('pistol','rifle','sword'):
                with self.subTest(kind=kind,fps=fps):
                    self.trajectory(kind,fps)
                    self.assertEqual(self.detect(),self.start)

    def test_tumbling_sword_hilt_is_not_the_centre_of_mass(self):
        self.trajectory('sword',spin=5.)
        self.points[:,:,0] *= -1.
        self.hands[:,:,0] *= -1.
        self.assertEqual(self.detect(),self.start)

    def test_no_release_on_camera_motion_handoff_or_brief_flight(self):
        for delay in (0,5,13):
            self.trajectory()
            self.hands[self.start+delay:,0,1] += self.shift[self.start+delay:]
            self.assertIsNone(self.detect())
        self.trajectory()
        self.hands[:,:,1] += self.shift[:,None]
        self.assertIsNone(self.detect())
        self.trajectory()
        self.points[self.start+13:,:,1] = 200.
        self.assertIsNone(self.detect())

    def test_stationary_object_or_one_tracker_jump_is_insufficient(self):
        self.trajectory()
        self.points[:,:,1] = 200.
        self.hands[:,:,1] -= self.shift[:,None]
        self.assertIsNone(self.detect())
        self.hands[:,:,1] = 200.
        self.points[self.start+1:,:,1] = 475.
        self.assertIsNone(self.detect())

    def test_weak_wrist_drift_requires_a_visible_arc_and_a_prior_hold(self):
        self.trajectory('pistol')
        i = self.start-12
        self.hands[i:,:,0] += 150.
        self.score[i:] = .32
        self.assertEqual(self.detect(),self.start)
        self.score[i:] = .87
        self.assertIsNone(self.detect())
        self.score[i:] = .32
        self.visible[i-1:i+4] = False
        self.assertIsNone(self.detect())
        self.visible[:] = True
        self.open[:i] = True
        self.assertIsNone(self.detect())

    def test_occluded_fall_missing_support_wrist_and_untrusted_gap(self):
        self.trajectory()
        self.visible[self.start+3:] = False
        self.assertIsNone(self.detect())
        self.visible[:] = True
        self.score[self.start:,0] = 0.
        self.assertIsNone(self.detect())
        self.score[:] = 1.
        self.visible[self.start+4] = False
        self.points[self.start+4] = 0.  # Never fit a fallback during this gap.
        self.assertEqual(self.detect(),self.start)

    def test_secondary_observations_only_change_drop_frame(self):
        kind,track,body,hands = fixture('rifle',(.59,0.),(.30,0.),1.)
        body[:,0,:2] = [600.,300.]
        self.trajectory()
        prop = dict(kind=kind,motion='video',keys=[[0,'both_right']],
                    track=dict(size=SIZE,samples=track.tolist()))
        with patch.object(grip,'_read',return_value=(body,hands,30.)):
            grip.context(prop,Path())
            initial = prop['stock_contact']
            for width in (5,14):
                rows = np.zeros((len(track),width))
                rows[:,:5] = track
                rows[:,[1,3]] += self.shift[:,None]/SIZE[1]
                before = rows.copy()
                grip.context(prop,Path(),observations=rows)
                self.assertEqual(prop['drop_frame'],self.start)
                self.assertEqual(prop['stock_contact'],initial)
                self.assertEqual(prop['track']['samples'],track.tolist())
                np.testing.assert_array_equal(rows,before)
                rows[self.start:,4] = .18
                grip.context(prop,Path(),observations=rows)
                self.assertNotIn('drop_frame',prop)
                rows[:] = before
                rows[self.start:,[0,2]] += 1.
                grip.context(prop,Path(),observations=rows)
                self.assertNotIn('drop_frame',prop)
                rows[:] = before
                rows[self.start:,1] = np.nan
                grip.context(prop,Path(),observations=rows)
                self.assertNotIn('drop_frame',prop)
            with self.assertRaises(ValueError):
                grip.context(prop,Path(),observations=rows[:-1])
