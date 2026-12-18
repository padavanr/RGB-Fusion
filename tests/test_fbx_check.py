import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from mocap.retarget.fbx_check import _pose, compare


class ExportCheckTest(unittest.TestCase):
    def test_readback_relative_error(self):
        original = np.tile(np.eye(4)[:3],(20,7,1,1))
        actual = original.copy()
        actual[9,1,1,3] = -.005
        actual[3,4,:,:3] = Rotation.from_euler('y',3.,degrees=True).as_matrix()
        actual[6,0,2,2] = .95
        np.testing.assert_allclose(compare(original,actual),[5.,3.,.05])

    def test_singular_nan_and_wrong_size(self):
        data = np.eye(4)[:3]
        for other in (np.zeros_like(data),data*np.nan,data[:2]):
            with self.assertRaises(ValueError):
                compare(data,other)

    def test_fractional_time_is_not_rounded(self):
        from unittest.mock import Mock
        scene = Mock()
        arm = Mock(matrix_world=np.eye(4))
        _pose(scene,arm,[Mock(matrix=np.eye(4))],1.+89*1.001)
        args,kw = scene.frame_set.call_args
        self.assertEqual(args,(90,))
        self.assertAlmostEqual(kw['subframe'],.089)
