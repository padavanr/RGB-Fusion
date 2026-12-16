"""Static-camera Auto should recover visible crossings without inventing motion."""

import unittest

import numpy as np

from mocap.fusion_depth import calibrate_travel


def crossing(fps=30, direction=1):
    """Two steps observed from a fixed camera, with under-travel in world X."""
    n = 4 * fps
    phase = np.clip((np.arange(n) / fps - 1) / 2, 0, 1)
    progress = phase**2 * (3 - 2*phase)
    motion = direction * 2.0 * progress
    travel = np.zeros((n, 3), np.float32)
    travel[:, 0] = 0.3 * motion
    travel[:, 1] = 0.92
    camera = np.zeros((n, 3))
    camera[:, 0] = -motion
    camera[:, 2] = 6.0
    contacts = np.ones((n, 4))
    contacts[(phase > 0) & (phase <= 0.5), 2:] = 0
    contacts[(phase > 0.5) & (phase < 1), :2] = 0
    rest = np.zeros((22, 3))
    rest[[1, 2], 0] = [-0.1, 0.1]
    rest[[4, 5], 1] = -0.45
    rest[[7, 8, 10, 11], 1] = -0.9
    points = np.ones((n, 2, 5, 3))
    steps = np.column_stack((np.maximum(0, progress * 2 - 1), np.minimum(1, progress * 2)))
    feet_x = direction * 2 * steps + [-0.1, 0.1]
    points[..., 0] = 640 - 1000 * feet_x[:, :, None] / 6
    points[..., 1] = 360 + 1000 / 6
    return dict(
        fixed=True, fps=fps, size=(1280, 720), stature=1.75,
        pose=np.tile(np.eye(3)[:, :2].ravel(), (n, 52, 1)),
        travel=travel, rest=rest, camera=camera, keypoints=points,
        contacts=contacts, down=np.tile([0., 1., 0.], (n, 1)),
        k=np.array([[1000., 0., 640.], [0., 1000., 360.], [0., 0., 1.]]),
        valid=np.ones(n, dtype=bool),
    )


class AutoStepTests(unittest.TestCase):
    def assert_unchanged(self, inputs):
        baseline = inputs["travel"].copy()
        motion, stats = calibrate_travel({"mode": "auto"}, **inputs)
        np.testing.assert_array_equal(motion, baseline)
        self.assertNotIn("lateral_correction_m", stats)

    def test_symmetric_steps_preserve_depth_and_support_endpoints(self):
        for fps in (24, 30, 60, 120):
            for direction in (-1, 1):
                with self.subTest(fps=fps, direction=direction):
                    inputs = crossing(fps, direction)
                    before = inputs["travel"].copy()
                    motion, stats = calibrate_travel({"mode": "auto"}, **inputs)
                    np.testing.assert_array_equal(inputs["travel"], before)
                    np.testing.assert_array_equal(motion[:, 1:], before[:, 1:])
                    np.testing.assert_array_equal(motion[:fps], before[:fps])
                    self.assertLess(float(np.ptp(motion[-fps:, 0])), 0.001)
                    self.assertAlmostEqual(motion[-1, 0], 2 * direction, delta=0.15)
                    self.assertAlmostEqual(stats["lateral_correction_m"], 1.4 * direction, delta=0.15)
                    self.assertLess(float(np.abs(np.diff(motion[:, 0])).max()) * fps, 3.5)

    def test_reject_cropped_or_hidden_ankles(self):
        for issue in ("crop", "lost", "weak", "invalid"):
            with self.subTest(issue=issue):
                data = crossing()
                if issue == "crop":
                    data["keypoints"][:, 0, 1, 1] = 720
                elif issue == "lost":
                    data["keypoints"][56:64, :, 1, 2] = 0
                elif issue == "weak":
                    data["keypoints"][:, 1, 1, 2] = 0.1
                else:
                    data["valid"][47:66] = False
                self.assert_unchanged(data)

    def test_no_travel_from_a_kick_or_inconsistent_camera(self):
        for issue in ("kick", "stationary", "wrong_way", "moving", "depth", "cut"):
            with self.subTest(issue=issue):
                data = crossing()
                if issue == "kick":
                    data["keypoints"][:, 0, :, 0] = 600
                elif issue == "stationary":
                    data["keypoints"][..., 0] = 640
                elif issue == "wrong_way":
                    data["keypoints"][..., 0] = 1280 - data["keypoints"][..., 0]
                elif issue == "moving":
                    data["fixed"] = False
                elif issue == "depth":
                    data["camera"][:, 2] += np.linspace(0, 4, len(data["camera"]))
                else:
                    data["camera"][60:, 0] -= 0.55
                self.assert_unchanged(data)

    def test_require_grounded_change_of_support(self):
        for issue in ("same_support", "no_support", "jump", "accurate"):
            with self.subTest(issue=issue):
                data = crossing()
                if issue == "same_support":
                    data["contacts"][:, 0] = 1
                elif issue == "no_support":
                    data["contacts"][:] = 0
                elif issue == "jump":
                    data["travel"][45:75, 1] += 0.45
                else:
                    data["travel"][:, 0] = -data["camera"][:, 0]
                self.assert_unchanged(data)

    def test_precision_keeps_its_own_calibration(self):
        from unittest.mock import patch

        data = crossing()
        config = dict(mode="precision", height_m=1.75, width=1280, height=720,
                      distance_m=3.0, time=0.0, points=[[0.3, 0.75], [0.7, 0.75]])
        with patch("mocap.fusion_depth._auto_steps", side_effect=AssertionError):
            _, report = calibrate_travel(config, **data)
        self.assertEqual(report["mode"], "precision")


if __name__ == "__main__":
    unittest.main()

