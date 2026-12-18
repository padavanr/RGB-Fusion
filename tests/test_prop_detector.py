"""Sparse detection boundaries without importing a model or accessing a real GPU."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from mocap import prop_detector as detector


class DetectorTests(unittest.TestCase):
    def test_palm_crop_and_class_ambiguity(self):
        xy = np.zeros((2, 21, 3))
        xy[0] = [100, 110, .7]
        xy[0, 0, 0] = 125
        hands = detector._hands_at(xy, [320, 180])
        self.assertEqual(hands[1], 25.)
        near = np.zeros((180, 320), np.uint8)
        near[91:106, 52:104] = 1
        far = np.roll(near, 160, axis=1)
        self.assertIsNone(detector._candidate('rifle', .95, far, hands))
        self.assertIsNone(detector._candidate('rifle', .51, near, hands))
        self.assertEqual(detector._candidate('pistol', .51, near, hands)[0], 'pistol')
        self.assertIsNone(detector._hands_at(xy * 0, [320, 180]))

    def test_filter_duplicates_and_keep_both_sides_of_a_long_prop(self):
        first = np.zeros((100, 120), np.uint8)
        first[10:20, 20:70] = 1
        second = np.roll(first, 33, axis=0)
        third = np.roll(first, 68, axis=0)
        result = detector._best([('pistol', .3, third), ('rifle', .9, first),
                                 ('rifle', .8, first), ('rifle', .4, second)])
        self.assertEqual([item[1] for item in result], [.9, .4])
        first[40:42, 75:80] = 1
        self.assertEqual(detector._clean('pistol', first).sum(), 500)
        self.assertEqual(detector._clean('sword', first).sum(), 510)

    def test_offline_worker_cancellation_while_loading_and_no_partial_results(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for fn in ('runtime_exmr/python.exe', 'models/sam31/sam3.1_multiplex_fp16.safetensors', 'input.mp4'):
                path = root/fn
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            proc = Mock(pid=1)
            proc.poll.return_value = None
            progress = Mock(side_effect=[None, InterruptedError()])
            with patch.dict(os.environ, RGB_MOCAP_TRACK_RUNTIME=temp), patch('mocap.sam31_runtime.location'), \
                    patch('mocap.processing_guard.ProcessingGuard'), \
                    patch('mocap.prop_detector.subprocess.Popen', return_value=proc) as start:
                with self.assertRaises(InterruptedError):
                    detector.detect(root, [5, 0], progress)
            self.assertEqual(progress.call_count, 2)
            self.assertEqual(start.call_args.kwargs['env']['HF_HUB_OFFLINE'], '1')
            self.assertIn('-I', start.call_args.args[0])
            self.assertFalse(start.call_args.kwargs['cwd'].exists())
            proc.kill.assert_called_once()
            proc.wait.assert_called_once()

    def test_packed_results_and_bounds(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)/'result.npz'
            mask = np.eye(5, 9, dtype=np.uint8)
            data = dict(frames=[2], kinds=['sword'], scores=[.8], packed=[np.packbits(mask)])
            np.savez(path, size=[9, 5], **data)
            [(frame, kind, score, loaded)] = detector._load(path, [2])
            self.assertEqual((frame, kind, score), (2, 'sword', .8))
            np.testing.assert_array_equal(loaded, mask)
            np.savez(path, size=[65535, 65535], **data)
            with self.assertRaises(RuntimeError):
                detector._load(path, [2])
            with self.assertRaises(RuntimeError):
                detector.detect(Path(temp), [0])
            with self.assertRaises(ValueError):
                detector.detect(Path(temp), list(range(33)))
