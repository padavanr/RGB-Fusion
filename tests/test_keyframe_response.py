"""Check the frozen network against fresh synthetic motion examples."""
import unittest

import numpy as np

from mocap.keyframe_response import predict
from tools.train_keyframe_dynamics import examples


class ResponseTest(unittest.TestCase):
    def test_held_out_error_and_normalization(self):
        features, expected = examples(7598, 2048)
        actual = predict(features)
        self.assertEqual(actual.shape, (2048, 4))
        self.assertTrue(np.all((0. <= actual) & (actual <= 1.)))
        rms = np.sqrt(np.mean((actual-expected)**2, axis=0))
        self.assertTrue((rms < .045).all(), rms)
        np.testing.assert_allclose(predict(features[1]), actual[1], atol=1e-6)
        np.testing.assert_allclose(predict(np.full(6, 2.)), predict(np.ones(6)))
        np.testing.assert_allclose(predict(np.full(6, -1.)), predict(np.zeros(6)))
