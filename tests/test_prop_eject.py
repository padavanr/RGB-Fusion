"""An ejection needs independent motion, an empty seat and a retained body."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from mocap.prop_eject import detect

if __package__:
    from .test_prop_reload import sequence
else:
    from test_prop_reload import sequence


class EjectTests(unittest.TestCase):
    def analyse(self, prop, body, frames, fps=30):
        original = deepcopy(prop)
        with patch('mocap.prop_eject.landmarks',return_value=(body,None)), \
                patch('cv2.VideoCapture') as capture:
            cap = capture.return_value
            cap.get.side_effect = {cv2.CAP_PROP_FRAME_COUNT:len(frames),cv2.CAP_PROP_FPS:fps}.get
            cap.read.side_effect = ((True,img) for img in frames)
            result = detect(Path(),prop,fps)
            cap.release.assert_called_once()
        self.assertEqual(original,prop)
        return result

    def test_only_the_lower_piece_falls_at_different_rates_and_sides(self):
        for fps in (24,30,60):
            for lead in ('left','right'):
                with self.subTest(fps=fps,lead=lead):
                    p,body,frames,event = sequence(fps,lead,'no_return')
                    if lead=='left':
                        frames = [255-frame for frame in frames]
                    p['keys'] = [[0,'both_'+lead]]
                    result = self.analyse(p,body,frames,fps)
                    self.assertIsInstance(result,int)
                    self.assertLessEqual(abs(result-event['drop']),1)

    def test_complete_replacement_occlusion_and_fixed_grips_do_not_count(self):
        for action in ('swap','lost','held','fixed','empty_hand'):
            with self.subTest(action=action):
                p,body,frames,_ = sequence(action=action)
                self.assertIsNone(self.analyse(p,body,frames))

    def test_short_piece_returns_without_visible_insert_motion(self):
        p,body,frames,event = sequence(action='no_return')
        _,_,intact,_ = sequence(action='fixed')
        start = event['drop']+24
        frames[start:] = intact[start:]
        self.assertIsNone(self.analyse(p,body,frames))

    def test_held_piece_or_unverified_hand_does_not_count(self):
        p,body,frames,_ = sequence(action='no_return')
        _,held,_,_ = sequence(action='held')
        self.assertIsNone(self.analyse(p,held,frames))
        for hand in (4,5):
            missing = body.copy()
            missing[:,hand,2] = 0.
            self.assertIsNone(self.analyse(p,missing,frames))

    def test_descent_of_the_entire_item_or_missing_attachment(self):
        p,body,frames,e = sequence(action='no_return')
        for action in ('whole','detached'):
            with self.subTest(action=action):
                images = [im.copy() for im in frames]
                for i,im in enumerate(images):
                    line = p['track']['samples'][i]
                    y = round(line[1]*im.shape[0])
                    if action=='whole' and i>e['drop']:
                        # Remove the upper body instead of leaving it in hand.
                        im[:y+21] = 28
                    if action=='detached' and i<=e['drop']:
                        im[y+22:] = 28
                self.assertIsNone(self.analyse(p,body,images))

    def test_track_confidence_and_later_weapon_release(self):
        p,body,frames,e = sequence(action='no_return')
        self.assertIsNone(self.analyse(dict(p,drop_frame=e['drop']),body,frames))
        self.assertEqual(self.analyse(dict(p,drop_frame=len(frames)-1),body,frames),e['drop'])
        for row in p['track']['samples']:
            row[4] = 0.
        self.assertIsNone(self.analyse(p,body,frames))

    def test_declines_invalid_inputs_and_existing_exchange(self):
        p,_,_,_ = sequence(action='no_return')
        with patch('cv2.VideoCapture') as cap, \
                patch('mocap.prop_eject.landmarks',return_value=(None,None)) as read:
            for updates in (dict(motion='follow'),dict(kind='staff'),dict(track=None),
                            dict(track={'samples':[]}),dict(keys=[]),dict(reload={'drop':0})):
                self.assertIsNone(detect(Path(),dict(p,**updates),30))
            read.assert_not_called()
            self.assertIsNone(detect(Path(),p,30))
            cap.assert_not_called()
