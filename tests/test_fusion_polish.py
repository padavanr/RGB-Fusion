import unittest

import numpy as np

from mocap.retarget.fusion_polish import automatic, curls, polish, solve


class TestFusionPolish(unittest.TestCase):
    def motion(self):
        points = np.zeros((40, 22, 3))
        points[:, 0, 1] = 1.0
        points[:, 1:3, 1] = 0.9
        points[:, 4:6, 1] = 0.5
        points[:, 4:6, 2] = 0.1
        points[:, 7:9, 1] = 0.1
        points[:, 10:12, 2] = 0.2
        rest = points[0].copy()
        points[:, :, 0] += np.arange(40)[:, None] * 0.0005
        world = np.tile(np.eye(3), (40, 22, 1, 1))
        return {
            "points": points,
            "world": world,
            "local": world.copy(),
            "root": points[:, 0].copy(),
            "rest": rest,
        }

    def test_short_support_needs_adjacent_core(self):
        points = np.zeros((40, 22, 3))
        points[:, 1:3, 1] = .9
        points[:, 4:6, 1] = .5
        points[:, 7:9, 1] = .1
        rest = points[0].copy()
        a = dict(points=points, rest=rest)
        limit = .8 * .055
        points[12:, 8, 1] += limit + .004
        points[20:22, 8, 1] = .1 + limit - .002
        for jitter in (-.0005, .0, .0005):
            points[22, 8, 1] = .1 + limit + jitter
            self.assertEqual(automatic(a, 25)[1], [(0, 11), (20, 22)])
        points[22, 8, 1] = .1 + limit + .001
        self.assertEqual(automatic(a, 25)[1], [(0, 11)])
        points[22, 8, 1] = .1 + limit + .0002
        points[21, 8, 0] = .02
        self.assertEqual(automatic(a, 25)[1], [(0, 11)])
        points[21, 8, 0] = 0.
        points[20:22, 8, 1] = .1 + limit - .0002
        self.assertEqual(automatic(a, 25)[1], [(0, 11)])

    def test_locked_points(self):
        a = self.motion()
        holds = automatic(a, 25)
        self.assertEqual(holds, [[(0, 39)], [(0, 39)]])
        x = solve(a, holds, 25)["points"]
        self.assertLess(np.ptp(x[:, [7, 8, 10, 11]], axis=0).max(), 1e-7)
        np.testing.assert_allclose(
            np.linalg.norm(x[:, 4] - x[:, 1], axis=1), np.sqrt(0.17)
        )

    def test_travel(self):
        a = self.motion()
        a["points"][:, :, 0] += np.arange(40)[:, None] * 0.05
        self.assertEqual(automatic(a, 25), [[], []])

    def test_accelerating_push_off_releases_before_borderline_sample(self):
        a = self.motion()
        leg = 2 * np.sqrt(0.17)
        for rate in (0.319, 0.321):
            step = np.r_[np.full(6, .12), rate, np.full(32, .65)]
            lift = np.r_[0., np.cumsum(step)] * leg / 60
            for joint in (7, 10):
                a["points"][:, joint, 0] = 0.
                a["points"][:, joint, 1] = a["rest"][joint, 1] + lift
            self.assertEqual(automatic(a, 60)[0], [(0, 6)])

    def test_stable_contact_boundary(self):
        a = self.motion()
        x = a["points"]
        limit = 0.055 * 2 * np.sqrt(0.17)
        x[12:20, [8, 11], 1] += limit + 0.004
        x[21:, [8, 11], 1] += limit - 0.003
        for error in (-0.0005, 0., 0.0005):
            x[20, [8, 11], 1] = [0.1 + limit + error, limit + error]
            self.assertEqual(automatic(a, 30)[1], [(0, 11), (20, 39)])
        # A clearly raised shoe or a rapid descent cannot add a contact.
        x[20, [8, 11], 1] += 0.002
        self.assertEqual(automatic(a, 30)[1], [(0, 11), (21, 39)])
        x[20, [8, 11], 1] -= 0.002
        x[20, [8, 11], 0] += 0.05
        self.assertEqual(automatic(a, 30)[1], [(0, 11), (21, 39)])

    def test_settle_only_verified_landings(self):
        from mocap.retarget.fusion_polish import _landing_offsets

        a = self.motion()
        x = a["points"]
        x[:, [15, 20, 21], 1] = 0.8
        x[12:22, 0, 1] = np.interp(np.arange(10), [0, 5, 9], [0.8, 0.36, 0.72])
        x[12:24, 7:9, 1] += np.interp(np.arange(12), [0, 4, 8, 11],
                                      [0.01, 0.04, 0.04, 0.01])[:, None]
        geometry = {}
        for side in range(2):
            geometry[f"foot_v{side}"] = np.zeros((1, 3))
            geometry[f"foot_w{side}"] = np.eye(22)[[7 + side]]
        contacts = np.zeros((40, 4))
        contacts[13:24, [0, 2]] = 1
        jumps = [{"start": 2, "end": 12}]

        def result():
            return _landing_offsets(a, geometry, 30, contacts, jumps)

        down = result()
        self.assertGreater(down[17], 0.035)
        self.assertFalse(down[:13].any() or down[24:].any())
        self.assertTrue(np.all(x[:, 7, 1] - down >= 0.10))
        self.assertLess(np.abs(np.diff(down)).max(), 0.02)
        contacts[:, 2] = 0
        self.assertFalse(result().any())
        contacts[13:24, 2] = 1
        for joint in (4, 20):
            value = x[17, joint, 1]
            x[17, joint, 1] = 0.08
            self.assertFalse(result().any())
            x[17, joint, 1] = value
        x[17, 7, 0] += 0.40
        self.assertFalse(result().any())
        x[17, 7, 0] -= 0.40
        jumps.clear()
        self.assertFalse(result().any())

    def test_soles_follow_verified_landing_without_changing_roll_or_travel(self):
        from mocap.retarget.fusion_polish import _settle_soles

        a = self.motion()
        x = a["points"]
        x[:, 0, 1] = np.interp(np.arange(40), [12, 17, 26], [.80, .36, .86])
        x[:, [15, 20, 21], 1] = .8
        geom = {}
        for side in range(2):
            hip, knee, ankle, toe = (i + side for i in (1, 4, 7, 10))
            x[:, [hip, knee, ankle, toe], 0] += .12 if side else -.12
            x[:, hip, 1] = x[:, 0, 1]
            x[:, ankle, 1] += .028 if side else .001
            x[:, toe, 1] = x[:, ankle, 1] - .07
            half = (x[:, hip, 1] - x[:, ankle, 1]) / 2
            x[:, knee, 1] = x[:, ankle, 1] + half
            x[:, knee, 2] = np.sqrt(.17 - half**2)
            geom[f"foot_v{side}"] = np.zeros((1, 3))
            geom[f"foot_w{side}"] = np.eye(22)[[ankle]]
        a["root"] = x[:, 0].copy()
        contacts = np.zeros((40, 4))
        contacts[13:25, [0, 2]] = 1
        jumps = [{"start": 2, "end": 12}]
        old = x.copy()
        rotation = a["world"].copy()
        drop = _settle_soles(a, geom, 30, contacts, jumps)
        self.assertGreater(drop[17, 1], .024)
        self.assertFalse(drop[:, 0].any())
        self.assertFalse(drop[:13].any() or drop[25:].any())
        np.testing.assert_array_equal(x[:, [7, 8, 10, 11]][:, :, [0, 2]],
                                      old[:, [7, 8, 10, 11]][:, :, [0, 2]])
        np.testing.assert_array_equal(x[:, :4], old[:, :4])
        np.testing.assert_array_equal(a["world"][:, 7:], rotation[:, 7:])
        for i, j in ((2, 5), (5, 8)):
            np.testing.assert_allclose(np.linalg.norm(x[:, i] - x[:, j], axis=1), np.sqrt(.17))
        # A step with a moving ankle, one-sided support, and a hard drop budget.
        a["points"] = old.copy()
        a["points"][17, 8, 0] += .4
        self.assertFalse(_settle_soles(a, geom, 30, contacts, jumps).any())
        a["points"] = old.copy()
        self.assertFalse(_settle_soles(a, geom, 30, contacts, jumps, np.full(40, .085)).any())
        contacts[:, 2] = 0.
        self.assertFalse(_settle_soles(a, geom, 30, contacts, jumps).any())

    def test_interpolated_shoe_dip_uses_only_two_neighbouring_keys(self):
        from scipy.spatial.transform import Rotation
        from mocap.retarget.fusion_polish import _subframe_guard, _subframe_heights

        a = self.motion()
        frames = np.arange(6)
        geom = {}
        for side in range(2):
            geom[f"foot_v{side}"] = np.array([[0., .004 * side, 0.]])
            geom[f"foot_w{side}"] = np.eye(22)[[7 + side]]
        a["root"][:, 1] -= .00084
        a["points"][:, :, 1] -= .00084
        # Both endpoints clear the floor. Linear quaternion channels turn
        # the leg through vertical halfway between the third and fourth keys.
        rot = Rotation.from_rotvec(np.array([.047]*3 + [-.047]*3)[:, None] * [1., 0., 0.]).as_matrix()
        a["local"][frames, 1] = rot
        for bone in (1, 4, 7, 10):
            a["world"][frames, bone] = rot
            a["points"][frames, bone] = a["points"][frames, 1] + rot @ (a["rest"][bone] - a["rest"][1])
        before = _subframe_heights(a, geom, frames)
        self.assertLess(before[2, 1, 0], -.0008)
        previous = a["points"].copy()
        lift = _subframe_guard(a, geom, frames, 30, 2*np.sqrt(.17))
        np.testing.assert_array_equal(np.flatnonzero(lift[:, 0]), [2, 3])
        self.assertFalse(lift[:, 1].any())
        self.assertLess(lift.max(), .001)
        np.testing.assert_array_equal(previous[:, :, (0, 2)][:, [7, 8, 10, 11]],
                                      a["points"][:, :, (0, 2)][:, [7, 8, 10, 11]])
        self.assertGreater(_subframe_heights(a, geom, frames, 16).min(), -1e-5)
        self.assertFalse(_subframe_guard(a, geom, frames, 30, 2*np.sqrt(.17)).any())

    def test_repeatable_fingers(self):
        fr = np.tile(np.eye(4), (60, 52, 1, 1))
        for fps in (25, 30, 60):
            q = curls(fr, fps, {})
            self.assertEqual(q.shape, (60, 2, 5, 3))
            self.assertTrue(np.isfinite(q).all())
            self.assertLess(np.abs(np.diff(q, axis=0)).max(), 1e-7)

    def test_new_corrected_take_only_retargets_fingers(self):
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "rgb_fusion.json").write_text(json.dumps({"version": 8}))
            (p / "mixamo-rig.json").write_text(json.dumps({
                "semantic": {"easy_fingers": {"LeftHandIndex1": "a"}}
            }))
            info = {"names": list(range(52)), "frames_file": "chosen.npy"}
            (p / "sources.json").write_text(json.dumps([{"folder": str(p), "info": info}]))
            fr = np.tile(np.eye(4), (32, 52, 1, 1))
            fr[10:20, 25:28, :2, :2] = [[0, 1], [-1, 0]]
            np.save(p / "chosen.npy", fr)
            np.savez(p / "rgb_fusion.npz", boxes=np.zeros((32, 4)))
            receipt = {"fps": 30, "source_stats": {}}
            polish(p, p, "mixamo", receipt, "corrected_initial")
            np.testing.assert_allclose(np.load(p / "fusion-curls.npy"), curls(fr, 30, {}))
            self.assertNotIn("fusion_support", receipt)
            self.assertFalse((p / "fusion-target.json").exists())
            self.assertIn(str(p / "rgb_fusion.json"), receipt["source_stats"])

    def test_only_complete_finite_bakes_pass_verification(self):
        import json
        import tempfile
        from pathlib import Path
        from mocap.retarget.fusion_polish import verify_bake

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            verify_bake(p, {})
            np.savez(p / "mixamo-canonical.npz", names=["wrist"])
            np.save(p / "fusion-curls.npy", np.zeros((300, 2, 5, 3)))
            (p / "mixamo-rig.json").write_text(json.dumps({
                "semantic": {"easy_fingers": {"LeftHandIndex1": "index"}}
            }))
            receipt = {"frames": 300, "fusion_target": {}}
            for fault, diagnostic in (("finger", "Missing animated"), ("short", "Incomplete"),
                                      ("nan", "Invalid bone"), ("none", None)):
                bake = {"frames": 300, "keyed_bones": ["wrist"] if fault == "finger" else ["wrist", "index"]}
                (p / "bake.json").write_text(json.dumps(bake))
                frames = np.tile(np.eye(4), (299 if fault == "short" else 300, 3, 1, 1))
                if fault == "nan":
                    frames[-1, 1, 0, 0] = np.nan
                np.save(p / "preview-frames.npy", frames)
                if diagnostic:
                    with self.assertRaisesRegex(ValueError, diagnostic):
                        verify_bake(p, receipt)
                else:
                    verify_bake(p, receipt)
                    self.assertEqual(receipt["fusion_target"]["checked_frames"], 300)
                    self.assertEqual(receipt["fusion_target"]["finger_bones"], 1)

    def test_corrected_result_skipped(self):
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "rgb_fusion.json").write_text(json.dumps({"version": 5}))
            self.assertIsNone(polish(p, p, "mixamo", {}, "corrected"))

    def test_adjacent_support_transition(self):
        a = self.motion()
        a["points"][20:, :, 0] += 0.065
        a["root"][:] = a["points"][:, 0]
        x = solve(a, [[(0, 19), (20, 39)], []], 25)["points"][:, 7, 0]
        self.assertLess(abs(np.diff(x)).max(), 0.04)
        self.assertLess(np.ptp(x[2:17]), 1e-6)
        self.assertLess(np.ptp(x[22:36]), 1e-6)

    def test_occlusion_requires_matching_support(self):
        from mocap.retarget.fusion_polish import foot_context

        kp = np.ones((40, 2, 5, 3))
        kp[:, :, :, 1] = 500
        kp[:, 1, :, 0] = 240
        kp[16:21, 0, :, 2] = 0
        for lift in (0.0, 0.3):
            a = self.motion()
            a["points"][18, 7, 1] += lift
            hs = [[(2, 15), (21, 34)], []]
            q = foot_context(a, kp, hs, 25, 1080)
            self.assertEqual(len(hs[0]), 2 if lift else 1)
            self.assertTrue(np.all(q[16:21, 0] == 0))

    def test_heel_and_toe_lift_have_opposite_signs(self):
        from mocap.retarget.fusion_polish import foot_context

        kp = np.ones((40, 2, 5, 3))
        kp[:, :, :, 1] = 500
        kp[:, 1, :, 0] = 240
        kp[8:13, 0, 4, 1] -= 20
        kp[25:30, 0, 2:4, 1] -= 20
        q = foot_context(self.motion(), kp, [[(0, 39)], []], 25, 1080)
        self.assertGreater(q[10, 0], 0.1)
        self.assertLess(q[27, 0], -0.1)
