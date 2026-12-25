"""Guard unboxed face reacquisition when an actual multi-face scout is ambiguous."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from mocap import face_capture as capture


class UnboxedIdentityTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((720, 1280, 3), np.uint8)

    @staticmethod
    def geometry(x):
        a = np.linspace(0, 2*np.pi, 478, endpoint=False)
        raw = np.stack((x+180*np.cos(a),360+240*np.sin(a),0*a), axis=1)
        raw[1,:2] = (x,360)
        raw[33,:2] = (x-105,300)
        raw[263,:2] = (x+105,300)
        return raw

    @staticmethod
    def result(*faces):
        return SimpleNamespace(face_landmarks=list(faces),
                               face_blendshapes=[object() for _ in faces])

    @staticmethod
    def fake_read(_patch, _place, detect, _mp, _cv2, _np, *, single=False):
        result = detect(None)
        if not result.face_landmarks or not result.face_blendshapes:
            return None
        if single and (len(result.face_landmarks) != 1 or len(result.face_blendshapes) != 1):
            return None
        return result.face_landmarks[0], result.face_blendshapes[0]

    def read(self, tracker, frame, previous=None, own=None):
        with patch.object(capture, 'read_face', side_effect=self.fake_read):
            return tracker.read(self.image, own, previous, frame, 30, None, None, np)

    def test_initial_multi_face_retries_immediately_until_unique(self):
        a,b = self.geometry(350),self.geometry(680)
        scout = Mock()
        scout.detect.side_effect = [self.result(a,b), self.result(), self.result(a)]
        stream = Mock()
        stream.detect_for_video.return_value = self.result(a)
        tracker = capture.PortraitTracker(stream, scout)
        self.assertIsNone(self.read(tracker,0))
        self.assertTrue(tracker.ambiguous)
        self.assertIsNone(self.read(tracker,1))
        self.assertTrue(tracker.ambiguous)
        self.assertEqual(stream.detect_for_video.call_count,0)
        row=self.read(tracker,2)
        self.assertIsNotNone(row)
        np.testing.assert_array_equal(row[0],a)
        self.assertFalse(tracker.ambiguous)
        self.assertEqual(scout.detect.call_count,3)
        stream.detect_for_video.assert_called_once_with(None,67)

    def test_ambiguous_gap_does_not_switch_to_distant_bystander(self):
        a,b=self.geometry(350),self.geometry(630)
        prior=(a[1,:2],np.ptp(a[:468,0]))
        # This second one would otherwise pass the older broad portrait
        # continuity threshold; confirmed multi-face ambiguity is stricter.
        self.assertTrue(capture.portrait_geometry(b,self.image,None,prior,np))
        scout=Mock();scout.detect.side_effect=[self.result(a),self.result(a,b),self.result(b),self.result(a)]
        stream=Mock();stream.detect_for_video.return_value=self.result(a)
        tracker=capture.PortraitTracker(stream,scout)
        self.assertIsNotNone(self.read(tracker,0))
        self.assertIsNone(self.read(tracker,1,prior))
        self.assertTrue(tracker.ambiguous)
        self.assertIsNone(self.read(tracker,2,prior))
        self.assertTrue(tracker.ambiguous)
        self.assertEqual(stream.detect_for_video.call_count,1)
        row=self.read(tracker,3,prior)
        self.assertIsNotNone(row)
        np.testing.assert_array_equal(row[0],a)
        self.assertFalse(tracker.ambiguous)

    def test_explicit_actor_box_never_enters_unboxed_ambiguity_mode(self):
        a,b=self.geometry(350),self.geometry(680)
        scout=Mock();scout.detect.return_value=self.result(a,b)
        stream=Mock()
        tracker=capture.PortraitTracker(stream,scout)
        box=np.array([80,20,600,700.])
        self.assertIsNone(self.read(tracker,0,own=box))
        self.assertFalse(tracker.ambiguous)
        # Existing body route can fall back to its own selected crop. The
        # portrait scout's old cadence for boxed actors remains unchanged.
        self.assertIsNone(self.read(tracker,1,own=box))
        self.assertEqual(scout.detect.call_count,1)
        self.assertEqual(stream.detect_for_video.call_count,0)


if __name__ == '__main__':
    unittest.main()

