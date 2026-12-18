"""Short gaps in the automatic single-person detector."""
import unittest

import numpy as np

from mocap.engines import _ActorTrack


class ActorTrackTests(unittest.TestCase):
    actor = [20., 10., 78., 130.]
    other = [98., 18., 148., 122.]
    back = [28., 12., 84., 131.]

    def follow(self, *rows, fps=30.):
        track = _ActorTrack(fps)
        for row in rows:
            track.append(np.array(row, dtype=np.float32).reshape(-1, 4))
        return track

    def test_visible_opponent_is_not_the_original_actor(self):
        for fps in (24., 30., 60., 120.):
            gaps = int(.15 * fps)
            track = self.follow([self.actor, self.other], *([[self.other]] * gaps),
                                [self.other, self.back], [self.back, self.other], fps=fps)
            self.assertEqual(track.observed, [True] + [False] * gaps + [True, True])
            np.testing.assert_array_equal(track.boxes[-2:], [self.back, self.back])

    def test_missing_detections_keep_the_gap_open(self):
        track = self.follow([], [self.actor, self.other], [], [self.other], [],
                            [self.other, self.back])
        self.assertEqual(track.observed, [False, True, False, False, False, True])
        np.testing.assert_array_equal(track.boxes[-1], self.back)

    def test_no_return_keeps_baseline_track(self):
        track = self.follow([self.actor, self.other], [self.other], [self.other])
        self.assertTrue(all(track.observed))
        np.testing.assert_array_equal(track.boxes[-1], self.other)
        track = self.follow([self.actor, self.other], *([[self.other]] * 10),
                            [self.other, self.back])
        self.assertTrue(all(track.observed))
        np.testing.assert_array_equal(track.boxes[-1], self.other)

    def test_fast_motion_without_an_existing_competitor(self):
        track = self.follow([self.actor], [self.other], [self.back, self.other])
        self.assertTrue(all(track.observed))
        np.testing.assert_array_equal(track.boxes[-1], self.other)

    def test_unrelated_detection_at_the_edge_is_not_a_recovery(self):
        track = self.follow([self.actor, self.other], [self.other],
                            [[10., 25., 34., 130.], self.other])
        self.assertTrue(all(track.observed))
        np.testing.assert_array_equal(track.boxes[-1], self.other)
