"""Recognise only a complete exchange, using synthetic video and body points."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from mocap.prop_reload import detect


def sequence(fps=30, lead='right', action='swap'):
    # Two light parts on a dark background, viewed from either side. Move
    # the entire prop across the frame to exercise local stabilisation.
    n = 3*fps
    size = [360,260]
    drop,leave,insert,seat,release,back = [round(t*fps) for t in (.67,.8,1.93,2.1,2.30,2.50)]
    event = dict(hand=int(lead=='left'),drop=drop,insert=insert,seat=seat,release=release)
    pair = 'both_'+lead
    keys = [[0,pair],[leave,lead],[back,pair]]
    frames,samples = [],[]
    body = np.ones((n,12,3))
    for j in (0,1):
        body[:,j::2,:2] = [70.+30.*j,30.]+140.*np.array([[0.,y] for y in (0.,.3,.56,.51,.94,1.37)])
    body[:,2:4,2] = 0.
    offsets = [leave,leave+round(.3*fps),insert-round(.35*fps),insert,seat,release,back]
    for i in range(n):
        image = np.full((size[1],size[0],3),28,np.uint8)
        start = np.array([53+round(i*.30),40+round(9.*np.sin(i/fps))])
        def point(x,y):
            p = start+np.rint(np.array([x,y])*220.).astype(int)
            if lead=='left':
                p[0] = size[0]-1-p[0]
            return p
        def block(x,y,w,h,light):
            cv2.rectangle(image,point(x,y),point(x+w,y+h),(light,)*3,-1)
        block(0.,-.03,1.,.125,120)
        dt = max(0.,(i-drop)/fps)
        old = .10+min(1.,4.1*dt*dt)
        if action=='fixed':
            old = .10
        if action!='lost' or i<=drop:
            block(.46,old,.087,.17,206)
        if action not in ('fixed','no_return') and i>=insert-round(.30*fps):
            u = np.clip((i-insert)*6/fps,0.,1.)
            y = .10+max(0.,(insert-i)/fps)
            block(.46,y,.087,.29-.12*u,177)
        x = np.interp(i,offsets,[.84,.20,.34,.50,.51,.53,.85])
        y = np.interp(i,offsets,[.10,.61,.52,.34,.18,.16,.11])
        if action=='held' and 0.<dt<.46:
            x,y = .50,old+.085
        if action=='empty_hand':
            x,y = .82,.13
        hand = event['hand']
        body[i,4+hand,:2] = point(x,y)
        body[i,5-hand,:2] = point(.35,.10)
        frames.append(image)
        samples.append([*(point(0.,0.)/size),*(point(1.,0.)/size),.9])
    prop = dict(kind='rifle',keys=keys,motion='video',spacing_cm=30.,
                track=dict(size=size,samples=samples))
    return prop,body,frames,event


class ReloadTests(unittest.TestCase):
    def check(self, fps=30, lead='right', action='swap'):
        prop,body,frames,event = sequence(fps,lead,action)
        original = deepcopy(prop)
        with patch('mocap.prop_reload.landmarks',return_value=(body,None)), \
                patch('cv2.VideoCapture') as capture:
            cap = capture.return_value
            cap.get.side_effect = {cv2.CAP_PROP_FRAME_COUNT:len(frames),cv2.CAP_PROP_FPS:fps}.get
            def seek(_,start):
                cap.read.side_effect = ((True,img) for img in frames[start:])
                return True
            cap.set.side_effect = seek
            actual = detect(Path(),prop,fps)
            cap.release.assert_called_once()
            self.assertEqual(prop,original)
        return actual,event

    def test_follow_both_directions_at_different_rates(self):
        for fps in (24,30,60):
            for lead in ('left','right'):
                with self.subTest(fps=fps,lead=lead):
                    actual,expected = self.check(fps,lead)
                    self.assertIsNotNone(actual)
                    self.assertEqual(actual['hand'],expected['hand'])
                    self.assertLess(actual['drop'],actual['pickup'])
                    self.assertLess(actual['pickup'],actual['insert'])
                    for name in ('drop','insert','seat','release'):
                        self.assertLessEqual(abs(actual[name]-expected[name]),max(2,round(.06*fps)),name)

    def test_lost_or_held_part_empty_hand_and_no_replacement(self):
        for action in ('fixed','lost','held','no_return','empty_hand'):
            with self.subTest(action=action):
                self.assertIsNone(self.check(action=action)[0])

    def test_skip_missing_data_and_other_modes(self):
        prop,_,_,_ = sequence()
        with patch('cv2.VideoCapture') as capture, \
                patch('mocap.prop_reload.landmarks',return_value=(None,None)) as read:
            for changes in (dict(kind='pistol'),dict(kind='sword'),dict(motion='follow'),
                            dict(track=None),dict(keys=[[0,'right']])):
                self.assertIsNone(detect(Path(),dict(prop,**changes),30))
            read.assert_not_called()
            self.assertIsNone(detect(Path(),prop,30))
            capture.assert_not_called()
