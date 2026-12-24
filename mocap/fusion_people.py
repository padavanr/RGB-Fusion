"""Use one immutable Find Person result for both single-camera Fusion passes."""

import json
import os
from pathlib import Path
import shutil
from typing import NamedTuple

import numpy as np

from . import project_workspace as workspace
from .cli_workflows import one_event, run_jobs, run_worker
from .correction_settings import correction_options
from .motion_fps import saved_mode, saved_rate
from .motion_tools import MOTION_TOOLS, require_supported_project
from .people_store import load_people, media_receipt, safe_child, save_people
from .person_tracking import _link
from .project_storage import inherit_storage, manifest, source_video
from .rgb_fusion import stage_source
from .scene_camera import prepare_cameras
from .scene_export import context as export_context
from .scene_floor import ensure_config
from .storage import atomic_json, sha256
from .workflow_jobs import grouped_take_jobs, person_jobs, take_jobs


class Selection(NamedTuple):
    root: Path
    state: dict
    group: dict
    ids: list[int]
    offset: float


def selection(request, video, first, end, mode, rife, depth):
    """Validate selected IDs against the same source, timing and discovery generation."""
    if not isinstance(request, dict) or not isinstance(request.get("root"), str) or not request["root"]:
        raise ValueError("Select people from a Find Person project.")
    ids = request.get("ids")
    if (not isinstance(ids, list) or not ids or any(type(i) is not int or i < 1 for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Check at least one person in the list.")
    if len(ids) > 1 and depth["mode"] != "auto":
        raise ValueError("Choose automatic depth for multiple people.")
    root = Path(request["root"]).resolve(strict=True)
    if require_supported_project(root).key not in {"exmr", "flowhmr", "gvhmr"}:
        raise ValueError("Use Find Person on one video before running RGB Fusion.")
    state = manifest(root)
    group = load_people(root)
    if not group or not set(ids).issubset(p["id"] for p in group["people"]):
        raise ValueError("The selected people changed. Check the list again.")
    if request.get("fingerprint", group["fingerprint"]) != group["fingerprint"]:
        raise ValueError("The people tracks changed. Check the list again.")
    if saved_mode(state) != mode or bool(state.get("interpolation")) != rife:
        raise ValueError("Use the frame rate and interpolation from Find Person.")
    saved_root = workspace.root_for(root, state)
    offset = float(workspace.read(saved_root).get("time_offset", 0.)) if saved_root else 0.
    start = state["start"] - offset
    tolerance = .5 / state["fps"] + 1e-6
    if (first < start - tolerance or end > state["end"] - offset + tolerance
            or round((end - start) * state["fps"]) - round((first - start) * state["fps"]) < 4):
        raise ValueError("Choose at least four frames inside the Find Person range.")
    if not source_video(root, state).samefile(video) or sha256(video) != state["source_sha256"]:
        raise ValueError("The source video changed. Run Find Person again.")
    return Selection(root, state, group, ids, offset)


def _scene(base, selected, video, model, options, shared=None, lens=None):
    """Start a clean workspace on the exact prepared frame grid, with no inherited takes."""
    root, state, group, ids, offset = selected
    source = dict(state["source"], path=str(video.resolve()), bytes=video.stat().st_size)
    base = workspace.create(base, video, source, model)
    target = base / model
    start, end = state["start"] - offset, state["end"] - offset
    if saved_mode(state) == "original":
        rate = saved_rate(state)
        key = workspace.range_key(start, end, rate=rate, frames=(round(start*rate), round(end*rate)),
                                  source_hash=state["source_sha256"])
        target = target / "original" / key
    target.mkdir(parents=True, exist_ok=False)
    # Copy source media once, link only within this new Fusion run. Never link
    # a writable output into the user's original working project.
    for name in ("input.mp4", "preview.mp4", "preview.json"):
        if shared is not None and (shared / name).is_file():
            _link(shared / name, target / name)
        elif (root / name).is_file():
            shutil.copy2(root / name, target / name)
    if media_receipt(root) != group["input"] or media_receipt(target) != group["input"]:
        raise ValueError("The tracked video changed while preparing RGB Fusion.")
    keep = ("version", "source_sha256", "fps", "frames", "width", "height",
            "fps_mode", "fps_num", "fps_den", "interpolation")
    data = {k:state[k] for k in keep if k in state}
    from .manual_lens import KEY, matrix
    manual = matrix(lens, data["width"], data["height"])
    if manual is not None:
        data[KEY] = lens
    fixed = options["static_camera"] if model == "exmr" else options["camera_interval"] == -1
    data.update(source=source, start=start, end=end, stages={}, camera="static" if fixed else "moving",
                workspace_root=os.path.relpath(base, target), pipeline=dict(model=model, result="initial"),
                timeline=dict(start=start, step=1/state["fps"], frames=state["frames"]))
    if "original_times" in state:
        data["original_times"] = [t-offset for t in state["original_times"]]
    data["exmr_options" if model == "exmr" else "flow_options"] = options
    atomic_json(target / "project.json", data)
    generation = target / "people" / "fusion"
    generation.mkdir(parents=True)
    observations = generation / "observations.sqlite"
    shutil.copy2(safe_child(root, group["observations"]), observations)
    rows = []
    for p in group["people"]:
        preview = generation / f"person_{p['id']:04d}"
        preview.mkdir()
        for name in ("tracking.npz", "thumbnail.png"):
            src = safe_child(root, Path(p["preview"]) / name)
            if name == "tracking.npz" or src.is_file():
                shutil.copy2(src, preview / name)
        if manual is not None or state.get(KEY) is not None:
            # Adjust this newly copied preview only. Never edit the original discovery.
            file = preview / 'tracking.npz'
            with np.load(file, allow_pickle=False) as archive:
                payload = dict(archive)
            w, h = data['width'], data['height']
            f = float(np.hypot(w, h))
            payload['K'] = (manual if manual is not None else
                            np.array([[f, 0, w/2], [0, f, h/2], [0, 0, 1]], np.float32))
            np.savez_compressed(file, **payload)
        for name in ("input.mp4", "preview.mp4", "preview.json"):
            if (target / name).is_file():
                _link(target / name, preview / name)
        child = dict(data, people_root=os.path.relpath(target, preview), person_id=p["id"], person_preview=True)
        inherit_storage(target, preview, child)
        atomic_json(preview / "project.json", child)
        rows.append(dict(p, preview=preview.relative_to(target).as_posix(), takes=[], checked=p["id"] in ids))
    active = group["active"] if group.get("active") in ids else ids[0]
    save_people(target, dict(group, people=rows, active=active,
                             observations=observations.relative_to(target).as_posix(), input=media_receipt(target)))
    ensure_config(target)
    workspace.set_active(base, model, target)
    return target


def _prepare(root, ids, first, end, env, report):
    """Keep long absences split and identify every take independently of list order."""
    state = manifest(root)
    model = state["pipeline"]["model"]
    stages = [s for s in MOTION_TOOLS[model].stages() if s != "track"]
    jobs = person_jobs(root, ids, first, end, state, "initial", correction_options())
    paths = {}
    for (stage, args), ident in zip(jobs, ids):
        event = one_event(run_worker(stage, args, env, report), "person_prepared")
        if event["person_id"] != ident or not event["projects"]:
            raise ValueError("No matching person take was prepared.")
        for path in event["projects"]:
            path = safe_child(root, path)
            child = manifest(path)
            key = (ident, *child["person_frames"])
            if child["person_id"] != ident or key in paths or child["pipeline"]["model"] != model:
                raise ValueError("Unexpected or duplicate Fusion take.")
            paths[key] = path
    inference, post = take_jobs(paths.values(), stages, "initial")
    return paths, grouped_take_jobs(root, inference, [], post)


def _match(ex, flow):
    if not ex or ex.keys() != flow.keys():
        raise ValueError("ExMR and FlowHMR detected different people or take boundaries.")
    for key, path in ex.items():
        with np.load(path / "tracking.npz", allow_pickle=False) as a, \
                np.load(flow[key] / "tracking.npz", allow_pickle=False) as b:
            if not all(np.array_equal(a[name], b[name]) for name in ("observed", "boxes", "K")):
                raise ValueError("ExMR and FlowHMR must use identical person tracks.")


def reconstruct(selected, folder, video, first, end, levels, depth, flow_options, env, report):
    ids = selected.ids
    report(f"RGB Fusion · Reusing {len(ids)} selected person tracks")
    from .manual_lens import ENV
    lens = json.loads(env.get(ENV, 'null'))
    ex = _scene(folder / "ExMR", selected, video, "exmr", json.loads(env["RGB_MOCAP_EXMR_OPTIONS"]), lens=lens)
    flow = _scene(folder / "RGB Fusion", selected, video, "flowhmr", flow_options, shared=ex, lens=lens)
    ex_paths, ex_jobs = _prepare(ex, ids, first, end, env, report)
    flow_paths, flow_jobs = _prepare(flow, ids, first, end, env, report)
    _match(ex_paths, flow_paths)
    report(f"RGB Fusion 1/2 · ExMR · {len(ex_paths)} takes")
    run_jobs(ex_jobs, ex, env, report)
    for key, path in ex_paths.items():
        stage_source(path, flow_paths[key], levels, depth)
    report(f"RGB Fusion 2/2 · FlowHMR · {len(flow_paths)} takes")
    run_jobs(flow_jobs, flow, env, report)
    # Flow exports update their own mesh/joint files after the group camera
    # check. Refresh all camera receipts once the last actor is finished.
    prepare_cameras(flow)
    for path in flow_paths.values():
        export_context(flow, path)
    active = load_people(flow)["active"]
    for model, base, paths in (("exmr", folder/"ExMR", ex_paths), ("flowhmr", folder/"RGB Fusion", flow_paths)):
        first_take = next(path for key, path in paths.items() if key[0] == active)
        workspace.set_active(base, model, first_take, view={"trim_time":[first, end]})
    return ex, flow
