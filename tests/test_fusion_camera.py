"""Regression cases for the quick-start probe using real LK and a tiny in-memory decoder."""
import unittest
from unittest.mock import patch
from pathlib import Path
import cv2
import numpy as np
from mocap.fusion_camera import is_static_camera


class CameraProbeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.bg = rng.integers(10, 250, size=(360, 640, 3), dtype=np.uint8)
        self.bg = cv2.GaussianBlur(self.bg, (5, 5), 1.5)

    def check(self, motion, expected=False, first=0, end=2, base=None, fps=25):
        with patch.object(cv2, 'VideoCapture') as capture:
            cap = capture.return_value
            i = int(first * fps)
            def props(prop):
                return {cv2.CAP_PROP_FPS:fps, cv2.CAP_PROP_FRAME_COUNT:50, cv2.CAP_PROP_FRAME_WIDTH:640,
                        cv2.CAP_PROP_FRAME_HEIGHT:360, cv2.CAP_PROP_POS_MSEC:1000*(i-1)/max(1,fps)}[prop]
            cap.get.side_effect = props
            def decode():
                nonlocal i
                frame = motion(i, self.bg.copy() if base is None else base.copy())
                # A nonstationary subject at the center must not count as scenery.
                if frame is not None:
                    cv2.circle(frame, (250+i*3,194), 65, (5,5,5), -1)
                i += 1
                return frame is not None, frame
            cap.read.side_effect = decode
            result = is_static_camera(Path(__file__), first, end)
            self.assertIs(result, expected)
            if capture.called:
                cap.release.assert_called_once()

    def test_locked_and_moving_subject(self):
        self.check(lambda i,b:b, True)
        self.check(lambda i,b:b, True, first=.4, end=1.6)

    def test_flat_background_and_logo(self):
        self.check(lambda i,b:b, base=np.zeros_like(self.bg))
        logo = np.zeros_like(self.bg)
        logo[20:100,20:160] = self.bg[20:100,20:160]
        self.check(lambda i,b:b, base=logo)

    def test_pan_bump_and_cut(self):
        self.check(lambda i,b:np.roll(b, i//12, axis=1))
        self.check(lambda i,b:np.roll(b, 5 if i==29 else 0, axis=0))
        self.check(lambda i,b:b if i<49 else 255-b)
        self.check(lambda i,b:cv2.warpAffine(b, cv2.getRotationMatrix2D((320,180),0,1+i*.0004),(640,360)))

    def test_incomplete_or_out_of_scope(self):
        self.check(lambda i,b:None if i==45 else b)
        self.check(lambda i,b:b, fps=0)
        self.check(lambda i,b:b, end=1/25)
        self.check(lambda i,b:b, end=16)
        self.assertFalse(is_static_camera(Path(__file__).parent,0,1))
        self.assertFalse(is_static_camera('https://invalid.invalid/example.mp4',0,1))
        self.assertFalse(is_static_camera(Path(__file__),float('nan'),1))


if __name__ == '__main__':
    unittest.main()
