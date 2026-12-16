"""Single-camera Fusion on existing Find Person tracks. No models or GPU required."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from mocap import fusion_people as fp, fusion_worker, project_workspace as workspace
from mocap.people_store import load_people, media_receipt, save_people
from mocap.project_storage import manifest
from mocap.storage import atomic_json, sha256


class FusionPeopleTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.video = self.base / "Источник.mp4"
        self.video.write_bytes(b"source")
        self.out = self.base / "fusion"
        source = {"path":str(self.video), "bytes":6, "fps":60}
        saved = workspace.create(self.base / "find", self.video, source, "exmr")
        atomic_json(saved / "project.json", dict(workspace.read(saved), time_offset=5.))
        self.root = saved / "exmr"
        self.root.mkdir()
        (self.root / "input.mp4").write_bytes(b"prepared frames")
        (self.root / "observations.sqlite").write_bytes(b"observations")
        atomic_json(self.root / "project.json", dict(
            version=1, source=source, source_sha256=sha256(self.video), start=6., end=8., fps=60.,
            frames=120, width=640, height=360, stages={"old":{}}, workspace_root="..",
            pipeline={"model":"exmr"}, fps_mode="original", fps_num=60, fps_den=1))
        rows = []
        for i in (3, 5, 9):
            preview = self.root / str(i)
            preview.mkdir()
            np.savez(preview / "tracking.npz", boxes=np.full((120, 4), i), observed=np.ones(120), K=np.eye(3))
            rows.append(dict(id=i, name=f"Actor {i}", preview=str(i), color="#123456", observation_id=i+10,
                             checked=(i == 9), takes=[dict(project="old", first=0, end=120)]))
        save_people(self.root, dict(version=1, fingerprint="generation", input=media_receipt(self.root),
                                   observations="observations.sqlite", people=rows, active=9))
        self.request = dict(root=str(self.root), ids=[5, 3], fingerprint="generation")

    def select(self, **kw):
        params = dict(request=self.request, video=self.video, first=1.5, end=2.5,
                      mode="original", rife=False, depth={"mode":"auto"})
        return fp.selection(**dict(params, **kw))

    def test_reject_stale_or_ambiguous_selection(self):
        for invalid in ([], [3, 3], [3, 11], [True], "3"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.select(request=dict(self.request, ids=invalid))
        for options in (dict(mode="default"), dict(rife=True), dict(first=0.5), dict(end=3.1),
                        dict(end=1.54), dict(request=dict(self.request, fingerprint="older")),
                        dict(depth={"mode":"precision"})):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.select(**options)
        self.video.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.select()

    def test_snapshot_reuses_grid_and_replaces_only_new_take_lists(self):
        selection = self.select()
        ex = fp._scene(self.out / "ExMR", selection, self.video, "exmr", dict(static_camera=False))
        flow = fp._scene(self.out / "Flow", selection, self.video, "flowhmr", dict(camera_interval=0), ex)
        for project in (ex, flow):
            state = manifest(project)
            self.assertEqual((state["start"], state["end"], state["camera"]), (1., 3., "moving"))
            self.assertEqual(state["stages"], {})
            group = load_people(project)
            self.assertEqual(group["active"], 5)
            self.assertEqual([p["id"] for p in group["people"] if p["checked"]], [3, 5])
            self.assertEqual((project / group["observations"]).read_bytes(), b"observations")
            for p in group["people"]:
                self.assertEqual(p["observation_id"], p["id"]+10)
                self.assertEqual(p["takes"], [])
                preview = project / p["preview"]
                self.assertEqual(workspace.root_for(preview), workspace.root_for(project))
                self.assertEqual(sha256(preview / "tracking.npz"), sha256(self.root / str(p["id"]) / "tracking.npz"))
        self.assertFalse((ex / "input.mp4").samefile(self.root / "input.mp4"))
        self.assertTrue(all(p["takes"] for p in load_people(self.root)["people"]))

    def test_match_requires_identity_interval_and_equal_boxes(self):
        a = self.root / "3"
        b = self.root / "5"
        left = {(3, 0, 10):a, (5, 10, 20):b}
        fp._match(left, dict(reversed(list(left.items()))))
        for bad in ({(5, 0, 10):a}, {(3, 0, 10):a, (5, 10, 21):b},
                    {(3, 0, 10):b, (5, 10, 20):a}):
            with self.assertRaises(ValueError):
                fp._match(left, bad)

    def test_both_passes_keep_every_take_without_running_tracking(self):
        def prepare(stage, args, env, report):
            self.assertEqual(stage, "person")
            self.assertEqual(args[args.index("--first-frame")+1], "30")
            self.assertEqual(args[args.index("--end-frame")+1], "90")
            root = Path(args[args.index("--project")+1])
            i = int(args[args.index("--person-id")+1])
            person = next(p for p in load_people(root)["people"] if p["id"] == i)
            preview = root / person["preview"]
            paths = []
            for a, b in ([(30, 43), (80, 90)] if i == 3 else [(30, 90)]):
                take = preview / f"take-{a}"
                take.mkdir()
                atomic_json(take / "project.json", dict(manifest(preview), person_frames=[a, b]))
                np.savez(take / "tracking.npz", boxes=np.full((b-a, 4), i), observed=np.ones(b-a), K=np.eye(3))
                paths.append(str(take))
            if manifest(root)["pipeline"]["model"] == "flowhmr":
                paths.reverse()
            return [dict(type="person_prepared", projects=paths, person_id=i)]

        with patch.object(fp, "run_worker", side_effect=prepare), patch.object(fp, "run_jobs") as run, \
                patch.object(fp, "stage_source") as stage, patch.object(fp, "prepare_cameras"), \
                patch.object(fp, "export_context") as context, \
                patch.object(fusion_worker, "event"), patch("mocap.cli_workflows.missing_models", return_value=[]):
            fusion_worker.run(self.video, self.out, 1.5, 2.5, "original", "static", False, people=self.request)
        self.assertEqual(run.call_count, 2)
        for index, export in enumerate(("export", "flow_export")):
            jobs = run.call_args_list[index].args[0]
            self.assertTrue(all(s not in ("people", "sam31_people", "track") for s, _ in jobs))
            self.assertEqual(sum(s == export for s, _ in jobs), 3)
        self.assertEqual(stage.call_count, 3)
        self.assertEqual(context.call_count, 3)
        for call in stage.call_args_list:
            a, b = map(manifest, call.args[:2])
            self.assertEqual(a["person_id"], b["person_id"])
            self.assertEqual(a["person_frames"], b["person_frames"])
        self.assertEqual(json.loads((self.out / "fusion.json").read_text())["people"], [5, 3])
