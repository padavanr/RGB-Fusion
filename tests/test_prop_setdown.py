"""Visible set-down versus lost observations, camera motion and a handoff."""
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from mocap.prop_setdown import setdown


def simulate(mode='setdown', fps=30):
    n = round(1.3*fps)
    last = round(.3*fps)
    release = last+round(.4*fps)
    size = [320,240]
    rng = np.random.default_rng(16)
    background = rng.integers(50,150,(320,420),dtype=np.uint8)
    base = rng.integers(160,245,(19,19),dtype=np.uint8)
    base[3:7,3:16] = 15
    palms = np.ones((n,12,3))
    for j in (0,1):
        palms[:,j::2,:2] = [[80+j*28,y] for y in (70,100,126,121,164,207)]
    palms[:,2:4,2] = 0.  # Visible wrists, hidden elbows.
    rows = []
    images = []
    for i in range(n):
        shift = round(30*i/fps)
        down = round(36*np.clip((i-last)/(.22*fps),0.,1.))
        y = 60+down
        x = 130+shift
        if mode=='carry':
            x += round(95*max(0,i-release)/fps)
        start = 60-down if mode=='pan' else 60
        gray = background[start:start+240,65-shift:385-shift].copy()
        if mode!='vanish' or i<=last:
            gray[y:y+72,x-4:x+4] = 25
            gray[y-9:y+10,x-9:x+10] = base
        images.append(cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR))
        if i<=last or (mode=='reappear' and i>=n-2):
            rows.append([x/320,(y-6)/240,x/320,(y+69)/240,.9])
        else:
            rows.append(rows[-1][:4]+[0.])
        palms[i,4,:2] = [x-7,y]
        palms[i,5,:2] = [x-8,y+24]
        if i>release:
            palms[i,4,:2] = [x-36,y]
            palms[i,5,:2] = [x-50,y+30]
            if mode=='unknown':
                palms[i,4,2] = 0.
            if mode=='handoff' or (mode=='return' and i>release+round(.3*fps)):
                palms[i,5,:2] = [x+7,y+24]
    track = dict(size=size,samples=rows)
    prop = dict(kind='rifle',motion='video',track=track)
    with patch('mocap.prop_autogrip.landmarks',return_value=(palms,None)), patch('cv2.VideoCapture') as capture:
        reader = capture.return_value
        reader.get.side_effect = {cv2.CAP_PROP_FPS:fps,cv2.CAP_PROP_FRAME_COUNT:n}.__getitem__
        reader.read.side_effect = [(True,a) for a in images[last:]]
        result = setdown(Path(),prop,fps)
        if capture.called:
            reader.release.assert_called_once()
    return result,release


class SetdownTests(unittest.TestCase):
    def test_partial_occlusion_and_camera_pan(self):
        for fps in (24,30,60):
            with self.subTest(fps=fps):
                result,expected = simulate(fps=fps)
                self.assertEqual(result,expected)

    def test_motion_without_supported_rest_is_inconclusive(self):
        for mode in ('pan','carry','vanish','reappear'):
            with self.subTest(mode=mode):
                self.assertIsNone(simulate(mode)[0])

    def test_both_visible_palms_must_depart_without_returning(self):
        for mode in ('handoff','unknown','return'):
            with self.subTest(mode=mode):
                self.assertIsNone(simulate(mode)[0])

    def test_other_kinds_and_non_video_are_skipped(self):
        with patch('cv2.VideoCapture') as capture:
            for kind in ('sword','pistol','staff','hammer'):
                self.assertIsNone(setdown(Path(),dict(kind=kind,motion='video',track={'version':1}),30))
            self.assertIsNone(setdown(Path(),dict(kind='rifle',motion='follow'),30))
            capture.assert_not_called()
