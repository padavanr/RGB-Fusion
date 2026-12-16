import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mocap.retarget.pipeline import _retarget_root, restore_take_space
from mocap.retarget.source import _precision_xz, stamp


class PrecisionRetargetTests(unittest.TestCase):
    def test_only_committed_flow_precision_enables_metric_ground_travel(self):
        with tempfile.TemporaryDirectory() as folder:
            project = Path(folder)
            placement = project / "flow_world.json"
            stats = {}
            self.assertFalse(_precision_xz(project, "flowhmr", stats))
            for record in ({}, {"fusion_depth": {"mode": "auto"}}):
                placement.write_text(json.dumps(record), encoding="utf8")
                self.assertFalse(_precision_xz(project, "flowhmr", stats))
            placement.write_text('{"fusion_depth":{"mode":"precision"}}', encoding="utf8")
            self.assertFalse(_precision_xz(project, "exmr", stats))
            self.assertEqual(stats, {})
            self.assertTrue(_precision_xz(project, "flowhmr", stats))
            self.assertEqual(stats, stamp([placement]))
            placement.write_text("{}", encoding="utf8")
            self.assertNotEqual(stats, stamp([placement]))

    def test_precision_keeps_metres_while_adapting_height(self):
        pelvis = np.array([[0, 1, 0], [1, 1.2, -2], [-0.5, 0.9, -4]])
        source = {
            "points": pelvis[:, None].copy(),
            "rest": np.array([[0.0, 1.0, 0.0]]),
            "origin": np.array([3.0, 0.25, 8.0]),
        }
        for ratio in (0.6, 1.3):
            rest = np.array([[0, ratio + 0.1, 0]])
            legacy = _retarget_root(source, rest, ratio)
            np.testing.assert_array_equal(legacy, pelvis * ratio + [0, rest[0, 1] - ratio, 0])
            metric = _retarget_root(dict(source, metric_xz=np.array(True)), rest, ratio)
            np.testing.assert_array_equal(metric[:, 1], legacy[:, 1])
            data = {"root": metric, "points": metric[:, None].copy()}
            restore_take_space(data, source)
            np.testing.assert_allclose(metric[:, [0, 2]], pelvis[:, [0, 2]] + [3, 8])
            np.testing.assert_array_equal(data["points"][:, 0], metric)
            np.testing.assert_array_equal(source["points"][:, 0], pelvis)


if __name__ == "__main__":
    unittest.main()
