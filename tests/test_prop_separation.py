"""Visual separation requires a coherent blade, not just a lost wrist track."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from mocap.prop_separation import sword_release


def shot(action='drop', lead='right', fps=30):
    n = fps+9
    last = fps//2
    size = [480,360]
    body = np.ones((n,12,3))
    for j in (0,1):
        body[:,j::2,:2] = [60.+j*60.,45.]+220.*np.array([[0.,y] for y in (0.,.3,.56,.51,.94,1.37)])
    body[:,2:4,2] = 0.
    primary = int(lead=='right')
    sign = 1 if primary else -1
    frames,samples = [],[]
    for i in range(n):
        t = (i-last)*30/fps
        y = int(round(165.-np.clip(t,-4.,6.)*12.))
        body[i,4+primary,:2] = [220.,y]
        body[i,5-primary,:2] = [80.,120.]
        # Object tracker freezes. A lost track alone says nothing about a drop.
        rear = max(y,165.)
        samples.append([220/480,rear/360,(220+sign*135)/480,(rear-24)/360,.9])
        fall = min(9.,max(0.,t))
        if action=='duplicate':
            fall = min(fall,2.)
        start = int(rear+14.*fall)
        end = int(start-24+8*fall)
        if action=='swing':
            start,end = y,int(y-24+14*fall)
        if action=='catch' and t>0:
            body[i,5-primary,:2] = [220.+sign*65.,.5*(start+end)]
        if action=='cut' and t>0:
            body[i,:2,0] += 160.
        if action=='occluded' and t>0:
            body[i,4+primary,2] = 0.
        image = np.full((360,480,3),40,np.uint8)
        if action=='opponent':
            # Two unrelated blades, seen on opposite sides of the raised hand.
            side = -1 if t>0 else 1
            cv2.line(image,(220+side*54,start),(220+side*174,end),(244,244,244),3,cv2.LINE_AA)
        elif action!='missing':
            cv2.line(image,(220,start),(220+sign*135,end),(244,244,244),3,cv2.LINE_AA)
        # A long, stationary high-contrast background edge.
        cv2.line(image,(20,210),(460,245),(255,255,255),2)
        frames.append(image)
    prop = dict(kind='sword',motion='video',keys=[[0,lead]],track=dict(size=size,samples=samples))
    return prop,body,frames,last


class PropSeparationTests(unittest.TestCase):
    def detect(self, action, lead='right', fps=30):
        prop,body,frames,last = shot(action,lead,fps)
        original = deepcopy(prop)
        with patch('mocap.prop_separation.landmarks',return_value=(body,None)), \
                patch('cv2.VideoCapture') as capture:
            cap = capture.return_value
            cap.get.side_effect = {cv2.CAP_PROP_FRAME_COUNT:len(frames),cv2.CAP_PROP_FPS:fps}.get
            def seek(_,start):
                cap.read.side_effect = ((True,img) for img in frames[start:])
                return True
            cap.set.side_effect = seek
            released = sword_release(Path(),prop,fps)
            if capture.called:
                cap.release.assert_called_once()
            self.assertEqual(prop,original)
        return released,last

    def test_last_contact_for_both_sides(self):
        for lead in ('left','right'):
            for fps in (24,30,60):
                with self.subTest(lead=lead,fps=fps):
                    released,last = self.detect('drop',lead,fps)
                    self.assertEqual(released,last)

    def test_no_drop_when_still_held_or_caught(self):
        for action in ('swing','catch'):
            with self.subTest(action=action):
                self.assertIsNone(self.detect(action)[0])

    def test_ambiguous_evidence_is_not_a_release(self):
        for action in ('missing','cut','occluded','duplicate','opponent'):
            with self.subTest(action=action):
                self.assertIsNone(self.detect(action)[0])

    def test_skip_missing_data_and_other_modes(self):
        prop,_,_,_ = shot()
        with patch('cv2.VideoCapture') as capture, \
                patch('mocap.prop_separation.landmarks',return_value=(None,None)) as read:
            for changes in (dict(kind='rifle'),dict(motion='follow'),dict(track=None),
                            dict(keys=[[0,'right'],[14,'left']])):
                self.assertIsNone(sword_release(Path(),dict(prop,**changes),30))
            read.assert_not_called()
            self.assertIsNone(sword_release(Path(),prop,30))
            capture.assert_not_called()
