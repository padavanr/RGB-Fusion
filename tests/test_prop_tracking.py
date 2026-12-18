"""Directed prop observations on generated video, with no external footage."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from mocap.prop_tracking import track


class PropTrackingTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.video = Path(root.name) / "moving.avi"

    def _render(self, hidden=(), n=54):
        size = (320, 192)
        rng = np.random.default_rng(128)
        image = rng.integers(30, 60, (size[1], size[0], 3), dtype=np.uint8)
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"MJPG"), 30, size)
        self.assertTrue(writer.isOpened())
        expected = []
        try:
            for f in range(n):
                frame = image.copy()
                angle = np.radians(1.7 * (f - n / 2))
                center = [110 + 2*f, 96 + 9*np.sin(.15*f)]
                v = np.array([np.cos(angle), np.sin(angle)]) * (42 + .16*f)
                axis = center + np.outer([-1, 1], v)
                expected.append((axis / size).ravel())
                if f not in hidden:
                    a, b = np.rint(axis).astype(int)
                    cv2.line(frame, a, b, (225, 225, 225), 7, cv2.LINE_AA)
                    for t in (.04, .13, .52, .78):
                        cv2.circle(frame, np.rint(a + (b-a)*t).astype(int), 3, (20, 20, 20), -1)
                writer.write(frame)
        finally:
            writer.release()
        return np.array(expected)

    def test_middle_mark_tracks_translation_turn_and_scale_in_both_directions(self):
        expected = self._render()
        marks = [[27, *expected[27]]]
        progress = []
        got = np.array(track(self.video, len(expected), marks, lambda d, n: progress.append((d, n))))
        self.assertEqual(progress, [(d, 54) for d in range(55)])
        self.assertEqual(got.shape, (54, 5))
        np.testing.assert_allclose(got[27], [*expected[27], 1.])
        self.assertTrue(np.all((got >= 0) & (got <= 1)))
        self.assertGreater(got[:, 4].min(), .45)
        errors = (got[:, :4] - expected) * [320, 192, 320, 192]
        self.assertLess(np.linalg.norm(errors.reshape(-1, 2), axis=1).max(), 5.)

    def test_second_mark_restores_after_obstruction_without_fake_measurements(self):
        expected = self._render(hidden=range(16, 38))
        marks = [[i, *expected[i]] for i in (46, 8)]
        progress = []
        got = np.array(track(self.video, 54, marks, lambda d, n: progress.append((d, n))))
        self.assertEqual(progress, [(d, 91) for d in range(92)])
        self.assertTrue(np.all(got[16:38, 4] == 0))
        self.assertTrue(np.all(got[[0, 15, 38, 53], 4] > .45))
        self.assertTrue(np.all(got[:, 2] > got[:, 0]))
        for i in [8, 46]:
            np.testing.assert_allclose(got[i], [*expected[i], 1.])
        self.assertLess(np.abs(got[:, :4] - expected).max(), .09)

    def test_unobserved_ends_hold_and_opposite_marks_never_collapse(self):
        self._render(hidden=range(15), n=15)
        a = [.3, .5, .7, .5]
        b = [.7, .5, .3, .5]
        got = np.array(track(self.video, 15, [[2, *a], [12, *b]]))
        self.assertEqual(np.flatnonzero(got[:, 4]).tolist(), [2, 12])
        np.testing.assert_allclose(got[0, :4], a)
        np.testing.assert_allclose(got[-1, :4], b)
        axis = (got[:, 2:4] - got[:, :2]) * [320, 192]
        np.testing.assert_allclose(np.linalg.norm(axis, axis=1), 128.)

    def test_conflicting_matches_on_two_identical_objects_are_not_observations(self):
        frame = np.full((192, 320, 3), 30, dtype=np.uint8)
        for y in (35, 155):
            cv2.line(frame, (100, y), (220, y), (230, 230, 230), 16)
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 192))
        try:
            for _ in range(13):
                writer.write(frame)
        finally:
            writer.release()
        marks = [[i, 100/320, y/192, 220/320, y/192] for i, y in ((0, 35), (12, 155))]
        got = np.array(track(self.video, 13, marks))
        self.assertGreater(got[1, 4], .7)
        self.assertGreater(got[11, 4], .7)
        self.assertEqual(got[6, 4], 0.)

    def test_cancel_during_reverse_pass_releases_reader(self):
        self._render(n=8)

        def cancel(done, total):
            if done == 3:
                raise InterruptedError("cancelled")

        with self.assertRaisesRegex(InterruptedError, "cancelled"):
            track(self.video, 8, [[6, .25, .5, .6, .5]], cancel)
        self.video.unlink()

    def test_invalid_or_incomplete_input(self):
        self._render(n=2)
        good = [0, .1, .2, .5, .6]
        for marks in ([], [good, good], [[.5, *good[1:]]], [[2, *good[1:]]],
                      [[0, .1, .2, .1, .2]], [[0, .1, np.nan, .5, .6]], [[0, -1, .2, .5, .6]]):
            with self.subTest(marks=marks), self.assertRaises(ValueError):
                track(self.video, 2, marks)
        with self.assertRaises(ValueError):
            track(self.video, 5, [good])
