import unittest

import numpy as np

from mocap.fusion_depth import (
    _fit_plane,
    _ruler,
    _scale_travel,
    preserve_support,
    calibrate_travel,
    validate_depth,
)


def precision(**values):
    return {
        "mode": "precision",
        "width": 1280,
        "height": 720,
        "height_m": 1.8,
        "distance_m": 3.0,
        "points": [[0.1691176471, 0.8882110294], [0.8308823529, 0.8882110294]],
        "time": 0.0,
        **values,
    }


class DepthTests(unittest.TestCase):
    def test_calibration_keeps_planted_pivot_and_ankle_direction(self):
        from mocap.fusion_support import _legs

        n = 30
        pose = np.tile(np.eye(3)[:, :2].ravel(), (n, 12, 1))
        rest = np.zeros((12, 3))
        rest[[1, 2], 0] = [-0.1, 0.1]
        rest[[4, 5], 1:] = [-0.45, 0.1]
        rest[[7, 8], 1:] = [-0.9, 0]
        before = np.zeros((n, 3))
        travel = before.copy()
        travel[:, 0] = np.linspace(0, 0.06, n)
        contacts = np.zeros((n, 4))
        contacts[:, 0] = 1
        visible = np.ones(n, dtype=bool)
        corrected = preserve_support(pose, before, travel, rest, contacts, visible, 60)
        old, orientation = _legs(pose, travel, rest)
        new, adjusted = _legs(corrected, travel, rest)
        self.assertLess(np.ptp(new[:, 7, 0]), 0.005)
        np.testing.assert_allclose(adjusted[:, 7], orientation[:, 7], atol=1e-8)
        np.testing.assert_array_equal(new[:, 8], old[:, 8])
        for flags, scores in ((~visible, contacts), (visible, None), (visible, contacts * 0)):
            out = preserve_support(pose, before, travel, rest, scores, flags, 60)
            np.testing.assert_array_equal(out, pose)

    def test_bad_reference(self):
        for config in [
            precision(points=[[0.2, 0.2], [0.21, 0.2]]),
            precision(distance_m=0),
            precision(height_m=np.nan),
            precision(time=-1),
            precision(width=0),
            precision(points=[[2, 0.8], [0.8, 0.8]]),
            {},
            None,
        ]:
            with self.assertRaises(ValueError):
                validate_depth(config, fixed=True)
        with self.assertRaises(ValueError):
            validate_depth(precision(), fixed=False)
        self.assertEqual(
            validate_depth({"mode": "auto"}, fixed=False), {"mode": "auto"}
        )

    def test_camera_floor_with_outliers(self):
        x, z = np.meshgrid(np.linspace(-2, 2, 16), np.linspace(3, 10, 16))
        points = np.stack((x, 1.3 + 0.012 * x + 0.09 * z, z), axis=-1).reshape(-1, 3)
        points[:10, 1] += 1.0
        normal, h, error = _fit_plane(points, np.array([0.0, 1.0, 0.0]))
        expected = np.array([-0.012, 1.0, -0.09])
        np.testing.assert_allclose(
            normal, expected / np.linalg.norm(expected), atol=0.006
        )
        self.assertAlmostEqual(h, 1.3 / np.linalg.norm(expected), delta=0.025)
        self.assertLess(error, 0.01)

    def test_renderer_ruler(self):
        k = np.array([[1920.0, 0.0, 640.0], [0, 1919.88, 360.0], [0.0, 0.0, 1.0]])
        normal = np.array([0.0, 1.0, 0.0])
        self.assertAlmostEqual(_ruler(precision(), k, normal, 0.99), 3.0, places=6)
        with self.assertRaises(ValueError):
            _ruler(precision(points=[[0.2, 0.5], [0.5, 0.9]]), k, normal, 0.99)

    def test_full_solver_known_floor(self):
        n = 90
        pose = np.tile(np.eye(3)[:, :2].reshape(6), (n, 52, 1))
        travel = np.zeros((n, 3), np.float32)
        travel[:, 1] = 0.9
        travel[:, 2] = np.linspace(0, 2, n)
        rest = np.zeros((22, 3))
        rest[[7, 8, 10, 11], 1] = -0.9
        camera = np.column_stack([np.zeros((n, 2)), travel[:, 2] + 5])
        kp = np.ones((n, 2, 5, 3))
        kp[:, :, :, 0] = 640
        kp[:, :, :, 1] = 360 + 1000 / camera[:, None, None, 2]
        args = {
            "fixed": True,
            "travel": travel,
            "pose": pose,
            "rest": rest,
            "contacts": np.ones((n, 4)),
            "fps": 30,
            "camera": camera,
            "down": np.tile([0.0, 1.0, 0.0], (n, 1)),
            "keypoints": kp,
            "k": np.array(
                [[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]]
            ),
            "size": (1280, 720),
            "valid": np.ones(n, bool),
            "stature": 1.5,
        }
        config = precision(
            points=[[0.25, 0.75], [0.75, 0.75]], distance_m=640 / 180 * 1.2
        )
        out, report = calibrate_travel(config, **args)
        self.assertAlmostEqual(report["scale_z"], 1.2, places=5)
        self.assertAlmostEqual(out[-1, 2], 2.4, places=5)
        np.testing.assert_array_equal(out[:, 1], travel[:, 1])
        np.testing.assert_array_equal(out[0], travel[0])
        auto, _ = calibrate_travel({"mode": "auto"}, **args)
        np.testing.assert_array_equal(auto, travel)
        args["keypoints"] = None
        with self.assertRaises(ValueError):
            calibrate_travel(config, **args)
        result, _ = calibrate_travel({"mode": "auto"}, **args)
        np.testing.assert_array_equal(result, travel)
        args["fixed"] = False
        result, _ = calibrate_travel({"mode": "auto"}, **args)
        np.testing.assert_array_equal(result, travel)

    def test_no_drift_on_stationary_clip(self):
        for n in (1, 2, 20, 900):
            root = np.tile([1.5, 0.6, -3.0], (n, 1))
            np.testing.assert_allclose(_scale_travel(root, [0.7, 0.9], 60), root)
