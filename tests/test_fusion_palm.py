"""Synthetic Y-up Easy Mode fixtures, with no imported characters or clips."""

import unittest

import numpy as np

from mocap.retarget.fusion_palm import correct_palm_contacts


def fixture(frames=45):
    rest = np.zeros((22, 3))
    rest[0, 1] = 0.77
    centres = {}
    geometry = {}
    for side, label in enumerate(("Left", "Right")):
        sign = 1 - 2 * side
        rest[13 + side] = [sign * 0.08, 0.45, 0.0]
        rest[16 + side] = [sign * 0.20, 0.46, 0.0]
        rest[18 + side] = [sign * 0.22, 0.20, -0.08]
        rest[20 + side] = [sign * 0.21, -0.06, 0.02]
        hand = rest[20 + side]
        for j, name in enumerate(("Index", "Middle", "Ring", "Pinky")):
            centres[label + "Hand" + name + "1"] = hand + [
                sign * (j - 1.5) * 0.02,
                0.0,
                0.10,
            ]
        geometry["palm_v" + str(side)] = hand + np.array(
            [[0.03, -0.02, 0.04], [-0.03, -0.02, 0.04]]
        )
    points = np.tile(rest, (frames, 1, 1))
    world = np.tile(np.eye(3), (frames, 22, 1, 1))
    data = {
        "rest": rest,
        "points": points,
        "root": points[:, 0].copy(),
        "world": world,
        "local": world.copy(),
    }
    curls = np.full((frames, 2, 5, 3), 18.0)
    return data, geometry, centres, curls


class TestExperimentalPalmSupport(unittest.TestCase):
    def assert_passthrough(self, data, geo, centres, curls):
        pose, bend, report = correct_palm_contacts(data, geo, 30.0, centres, curls)
        self.assertEqual(report["segments"], [])
        for name, value in data.items():
            np.testing.assert_array_equal(pose[name], value)
        np.testing.assert_array_equal(bend, curls)
        return report

    def test_planted_arms_only(self):
        for fps in (24.0, 29.97, 60.0):
            data, geo, centres, curls = fixture()
            before = {k: v.copy() for k, v in data.items()}
            out, bend, report = correct_palm_contacts(data, geo, fps, centres, curls)
            self.assertEqual(report["segments"], [[0, 45]])
            self.assertLess(report["max_reach_error_mm"], 0.01)
            self.assertTrue(np.all(out["points"][:, 20:22, 1] > 0))
            np.testing.assert_array_equal(bend[:, :, 1:], 0.0)
            np.testing.assert_array_equal(curls, 18.0)
            for name in data:
                np.testing.assert_array_equal(data[name], before[name])
            for key in ("points", "world", "local"):
                np.testing.assert_array_equal(out[key][:, :16], before[key][:, :16])
            np.testing.assert_array_equal(out["root"], before["root"])
            for side in range(2):
                for parent, joint in ((13, 16), (16, 18), (18, 20)):
                    parent += side
                    joint += side
                    delta = out["rest"][joint] - out["rest"][parent]
                    np.testing.assert_allclose(
                        out["points"][:, joint],
                        out["points"][:, parent] + out["world"][:, parent] @ delta,
                        atol=1.0e-7,
                    )
                    np.testing.assert_allclose(
                        out["world"][:, joint],
                        out["world"][:, parent] @ out["local"][:, joint],
                        atol=1.0e-7,
                    )
                    np.testing.assert_allclose(
                        np.linalg.det(out["world"][:, joint]), 1.0, atol=1.0e-7
                    )

    def test_height_offset(self):
        data, geo, centres, curls = fixture()
        data["points"][:, :, 1] += 1.7
        data["root"][:, 1] += 1.7
        self.assert_passthrough(data, geo, centres, curls)
        out, _, report = correct_palm_contacts(
            data, geo, 30.0, centres, curls, floor=1.7
        )
        self.assertTrue(report["segments"])
        self.assertGreater(out["points"][:, 20:22, 1].min(), 1.7)

    def test_insufficient_evidence(self):
        self.assert_passthrough(*fixture(4))
        for mode in ("one", "travel", "standing", "mapping", "surface", "collapsed"):
            data, geo, centres, curls = fixture()
            if mode == "one":
                data["points"][:, 21, 1] += 0.5
            if mode == "travel":
                data["points"][:, :, 0] += np.linspace(0.0, 1.0, 45)[:, None]
            if mode == "standing":
                data["points"][:, 16:18, 1] = 1.7
            if mode == "mapping":
                centres.pop("RightHandPinky1")
            if mode == "surface":
                geo.pop("palm_v1")
            if mode == "collapsed":
                data["points"][:, 17] = data["points"][:, 16]
            self.assert_passthrough(data, geo, centres, curls)

    def test_unsafe_transition_discarded(self):
        data, geo, centres, curls = fixture()
        data["points"][:15, :, 1] += 0.95
        self.assertTrue(
            self.assert_passthrough(data, geo, centres, curls)["unsafe_transition"]
        )

    def test_invalid_fps_or_pose(self):
        data, geo, centres, curls = fixture()
        with self.assertRaises(ValueError):
            correct_palm_contacts(data, geo, 0.0, centres, curls)
        data["points"][3, 20, 1] = np.nan
        with self.assertRaises(ValueError):
            correct_palm_contacts(data, geo, 30.0, centres, curls)
