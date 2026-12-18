"""Temporal decisions from synthetic hand, shoulder and silhouette tracks."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from mocap import prop_auto, prop_autogrip as grip
if __package__:
    from .test_prop_autogrip import SIZE, fixture
else:
    from test_prop_autogrip import SIZE, fixture


class ContactEvidenceTests(unittest.TestCase):
    def test_stock_holds_through_occlusion_then_eases_off_and_back(self):
        body = np.ones((60,12,3))
        body[:,:2,:2] = [[100.,120.],[240.,120.]]
        base = np.tile([240.,120.],(60,1))
        base[5,1] += 200.  # One bad mask.
        base[12:44,1] += 200.
        seen = np.ones(60,bool)
        seen[12:24] = False
        scale = np.full(60,400.)
        w = np.asarray(grip._stock_contact(body,base,seen,scale,30.))
        np.testing.assert_array_equal(w[:20],1.)
        np.testing.assert_array_equal(w[30:38],0.)
        np.testing.assert_array_equal(w[50:],1.)
        self.assertTrue(np.all(np.diff(w[18:32])<=0.))
        self.assertTrue(np.all(np.diff(w[38:52])>=0.))
        self.assertLess(np.max(abs(np.diff(w))),.5)
        self.assertIsNone(grip._stock_contact(body,base,np.zeros_like(seen),scale,30.))

    def test_context_records_visible_fall_and_removes_stale_release(self):
        kind,track,body,hands = fixture('rifle',(.59,0.),(.30,0.),1.)
        body[:,0,:2] = [600.,300.]
        original = track.copy()
        start = 16
        elapsed = np.maximum(0.,np.arange(len(track))-start)/30.
        track[:,[1,3]] += (400.*np.minimum(.8,4.905*elapsed**2)/SIZE[1])[:,None]
        prop = dict(kind=kind,shoulder=True,motion='video',keys=[[0,'both_right']],
                    track=dict(size=SIZE,samples=track.tolist()))
        with patch.object(grip,'_read',return_value=(body,hands,30.)):
            grip.context(prop,Path())
            self.assertLessEqual(start,prop['drop_frame'])
            self.assertLessEqual(prop['drop_frame'],start+4)
            self.assertNotIn('shoulder',prop)
            self.assertEqual(prop['stock_contact'][0],1.)
            self.assertEqual(prop['stock_contact'][-1],0.)
            prop['track']['samples'] = original.tolist()
            grip.context(prop,Path())
            self.assertNotIn('drop_frame',prop)
            self.assertEqual(prop['keys'],[[0,'both_right']])

    def test_moving_hands_occlusion_and_handoff_are_not_drops(self):
        n = 48
        shift = np.minimum(280.,np.maximum(0.,np.arange(n)-12)*24.)
        axis = np.tile([[300.,200.],[700.,200.]],(n,1,1))
        axis[:,:,1] += shift[:,None]
        hands = np.tile([[536.,200.],[420.,200.]],(n,1,1))
        seen = np.ones(n,bool)
        def detect(palms, visible):
            return grip._release({'kind':'rifle'},axis,visible,palms,np.ones((n,2)),
                                 np.zeros((n,2),bool),np.full(n,400.),30.)
        self.assertEqual(detect(hands,seen),12)
        self.assertIsNone(detect(hands,shift==0.))
        hands[:,0,1] += shift  # The front hand still supports the object.
        self.assertIsNone(detect(hands,seen))
        hands[:,1,1] += shift  # Both hands descend with the object.
        self.assertIsNone(detect(hands,seen))

    def test_silhouette_direction_follows_actor_and_ignores_distant_mask(self):
        mask = np.zeros((160,320),bool)
        mask[76:85,50:280] = True
        body = np.zeros((2,12,3))
        body[:,:2] = [[30.,65.,1.],[45.,65.,1.]]
        body[:,4] = [75.,80.,1.]
        body[1,:,0] = 319.-body[1,:,0]
        with patch.object(grip,'landmarks',return_value=(body,None)), \
                patch.object(prop_auto,'_boxes',return_value=None):
            for kind in ('rifle','sword'):
                with self.subTest(kind=kind):
                    rows = prop_auto.evidence(Path(),2,[320,160],[
                        (0,kind,.9,mask),(1,kind,.9,mask[:,::-1]),(0,kind,.9,np.roll(mask,60,axis=0))])
                    self.assertEqual([r[0] for r in rows],[0,1])
                    a,b = (r[3] for r in rows)
                    self.assertGreater(a[2]-a[0],.55)
                    self.assertGreater(b[0]-b[2],.55)
                    self.assertAlmostEqual(a[0]+b[0],1.,delta=.02)
