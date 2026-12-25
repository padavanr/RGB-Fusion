"""CPU regressions: short/reacquired Steady Blinks and opt-in per-region references."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from mocap.face_data import CHANNELS, CONTOURS, POINTS
from mocap.face_neutral import (
    FILE, apply_neutral, apply_offsets, neutral_frames, regional_frames, reset_neutral, set_neutral,
)
from mocap.face_smoothing import steady_eyes


NAMES = ['mouthSmileLeft', 'eyeBlinkRight', 'eyeLookUpLeft', 'eyeBlinkLeft', 'jawOpen']


def expected_steady(values, good, fps):
    """Independent scalar order statistic; no SciPy or shared product helper."""
    out = values.copy()
    segments = []
    for i in np.flatnonzero(good):
        if not segments or (i-segments[-1][-1])/fps > .25:
            segments.append([])
        segments[-1].append(i)
    radius = round(fps)
    n = 2*radius+1
    for ids in segments:
        signals = np.minimum(values[ids, 1], values[ids, 3])
        for j, i in enumerate(ids):
            window = sorted(signals[min(len(ids)-1, max(0, j+k))] for k in range(-radius, radius+1))
            rest = window[n//5]
            out[i, [1, 3]] = np.clip((signals[j]-rest)/max(np.float32(1)-rest, np.float32(.1)), 0, 1)
    return out


class SteadyBlinkEdgeTest(unittest.TestCase):
    def test_one_valid_frame_and_empty_take(self):
        values = np.full((7, len(NAMES)), .75, dtype=np.float32)
        valid = np.array([False, False, False, True, False, False, False]); saved = values.copy()
        result = steady_eyes(values, valid, 60., NAMES)
        np.testing.assert_array_equal(result[3], [.75, 0., .75, 0., .75])
        np.testing.assert_array_equal(result[~valid], saved[~valid]); np.testing.assert_array_equal(values, saved)
        np.testing.assert_array_equal(steady_eyes(values, ~np.ones_like(valid), 60., NAMES), saved)
        self.assertEqual(steady_eyes(values[:0], valid[:0], 24., NAMES).shape, (0,len(NAMES)))

    def test_short_rank_filter_with_window_longer_than_take(self):
        rng = np.random.default_rng(51525)
        for fps in (23.976, 30., 60., 120.):
            for size in (2, 5, 16, 43):
                with self.subTest(fps=fps, size=size):
                    values = rng.random((size, len(NAMES)), dtype=np.float32)
                    valid = rng.random(size) > .25; valid[0] = True
                    expected = expected_steady(values, valid, fps)
                    np.testing.assert_array_equal(steady_eyes(values, valid, fps, NAMES), expected)

    def test_exact_quarter_second_and_longer_reset_are_distinct(self):
        # 24fps: two actual observations SIX frames apart are .25s, SEVEN are longer.
        for distance in (6, 7):
            with self.subTest(distance=distance):
                v = np.full((27+distance, len(NAMES)), .02, dtype=np.float32)
                valid = np.zeros(len(v), bool); valid[:24] = True; next_index = 23+distance
                valid[next_index:] = True; v[next_index:, [1,3]] = .85
                got = steady_eyes(v,valid,24.,NAMES)
                np.testing.assert_array_equal(got, expected_steady(v,valid,24.))
                if distance == 6:
                    self.assertGreater(float(got[next_index,1]), .8)
                else:
                    self.assertEqual(float(got[next_index,1]), 0.)
                    earlier = v.copy(); earlier[:24,[1,3]] = .7
                    np.testing.assert_array_equal(got[next_index:], steady_eyes(earlier,valid,24.,NAMES)[next_index:])

    def test_long_unbroken_take_matches_original_order_statistic(self):
        v = np.random.default_rng(66).random((140,len(NAMES)),dtype=np.float32); valid=np.ones(len(v),bool)
        np.testing.assert_array_equal(steady_eyes(v,valid,60.,NAMES), expected_steady(v,valid,60.))


class RegionalNeutralEdgeTest(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory();self.addCleanup(temp.cleanup);self.p=Path(temp.name)
        self.a=SimpleNamespace(root=self.p,identity='take-A',ids=[11,22],index={11:0,22:1},valid=np.ones((2,6),bool))
        self.a.valid[0,4]=False
        self.other={'frame':3, 'note':'retain'}

    def write(self, people, identity='take-A'):
        (self.p/FILE).write_text(json.dumps({'version':1,'identity':identity,'people':people}),encoding='utf8')

    def test_legacy_and_invalid_actor_region_references(self):
        self.write({'11':{'frame':0},'22':self.other});self.assertEqual(neutral_frames(self.a),{11:0,22:3});self.assertEqual(regional_frames(self.a),{})
        self.write({'11':{'regions':{'lids':True,'mouth':4,'unknown':5}},'22':{'regions':{'lids':0}}});self.assertEqual(regional_frames(self.a),{22:{'lids':0}})
        self.write({'11':{'frame':0,'regions':{'mouth':1}}}, identity='old-take');self.assertEqual(neutral_frames(self.a),{});self.assertEqual(regional_frames(self.a),{})

    def test_layering_reset_and_performer_isolation(self):
        self.write({'22':self.other});set_neutral(self.a,11,0);set_neutral(self.a,11,1,region='lids');set_neutral(self.a,11,2,region='mouth')
        self.assertEqual(regional_frames(self.a),{11:{'lids':1,'mouth':2}});self.assertEqual(neutral_frames(self.a),{11:0,22:3})
        reset_neutral(self.p,11,region='lids');self.assertEqual(regional_frames(self.a),{11:{'mouth':2}});self.assertEqual(neutral_frames(self.a)[11],0)
        set_neutral(self.a,11,5);self.assertEqual(regional_frames(self.a),{});self.assertEqual(neutral_frames(self.a)[11],5)
        reset_neutral(self.p,11);self.assertEqual(json.loads((self.p/FILE).read_text('utf8'))['people'], {'22':self.other})
        with self.assertRaises(ValueError):set_neutral(self.a,11,4,region='lids')

    def test_lids_and_mouth_do_not_recalibrate_gaze_brows_or_each_other(self):
        values=np.random.default_rng(133).random((6,len(CHANNELS)),dtype=np.float32);saved=values.copy()
        lid_names={'eyeBlinkLeft','eyeWideLeft','eyeSquintLeft','eyeBlinkRight','eyeWideRight','eyeSquintRight'}
        def delta(frame,col):
            ref=values[frame,col]
            return np.clip((values[:,col]-ref)/max(np.float32(1)-ref,np.float32(.1)),0,1)
        for whole in (None,0):
            for regions in ({'lids':1},{'mouth':2},{'lids':1,'mouth':2}):
                expected=values.copy()
                for j,name in enumerate(CHANNELS):
                    key='lids' if name in lid_names else 'mouth' if name.startswith(('mouth','jaw','tongue')) else None
                    ref=regions.get(key, whole)
                    if ref is not None:expected[:,j]=delta(ref,j)
                np.testing.assert_array_equal(apply_neutral(values,CHANNELS,whole,regions),expected)
        np.testing.assert_array_equal(values,saved)

    def test_offset_overrides_preserve_corners_brows_and_nose(self):
        offsets=np.random.default_rng(342).normal(size=(6,len(POINTS),3)).astype(np.float32);saved=offsets.copy()
        eyelids=(set(CONTOURS[0])|set(CONTOURS[1]))-{33,133,362,263};mouth=set(CONTOURS[4])|set(CONTOURS[5]);result=apply_offsets(offsets,0,{'lids':1,'mouth':2})
        for j,p in enumerate(POINTS):
            ref=1 if p in eyelids else 2 if p in mouth else 0
            np.testing.assert_array_equal(result[:,j],offsets[:,j]-offsets[ref,j]);
        np.testing.assert_array_equal(offsets,saved)
