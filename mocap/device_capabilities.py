"""Optional, offline CPU-only landmark capture, independent of the CUDA body engines.

Usage: python -m mocap.device_capabilities --probe
       python -m mocap.device_capabilities --video clip.mp4 --model lite.task --out pose.npz
       python -m mocap.device_capabilities --export-bvh pose.npz --out proxy.bvh
On the Windows build use runtime_exmr/python.exe; an existing matching face-worker
overlay is selected automatically. An isolated worktree may set RGB_MOCAP_DATA to
the current data root. No installer is run and no packages/models are fetched.
This diagnostic/capture worker can run as a separate process; don't import ML runtimes in Qt.
Results are single-person image and hip-relative landmarks, not a world trajectory
or an ExMR/FlowHMR/MAMMA prediction. Optional BVH is a lightweight proxy only.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/pose_landmarker/'
             'pose_landmarker_lite/float16/1/pose_landmarker_lite.task')
MODEL_SIZE = 5777746
MODEL_SHA256 = '59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a'
MAX_FRAMES = 3600  # Bound memory when the container frame count is absent/wrong.
FORMAT = 'rgb_fusion_cpu_pose_lite_v1'
MISSING, SINGLE, AMBIGUOUS, INVALID = range(4)


def existing_cpu_overlay(source_root, data_root):
    """Find only the cache selected by the same lock as face_runtime.setup; never install."""
    lock = Path(source_root) / 'installer' / 'face-windows.lock'
    if not lock.is_file():
        return None
    lock_id = hashlib.sha256(lock.read_bytes()).hexdigest()[:16]
    packages = Path(data_root) / 'cache' / 'face_runtime' / lock_id / 'packages'
    return packages if (packages / 'mediapipe' / '__init__.py').is_file() else None


def _activate_cli_overlay():
    # Keep overlay/native extensions confined to the CLI process. Other OSes can
    # supply their own compatible MediaPipe + cv2 installation without CUDA.
    if sys.platform != 'win32' or sys.version_info[:2] != (3, 12) or sys.maxsize <= 2**32:
        return
    from .paths import HOME, ROOT
    packages = existing_cpu_overlay(ROOT, HOME)
    if packages is not None and str(packages) not in sys.path:
        sys.path.insert(0, str(packages))


def verified_model(path):
    path = Path(path)
    if path.stat().st_size != MODEL_SIZE:
        raise ValueError('Expected the version-1 float16 Pose Landmarker Lite model.')
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise ValueError('Pose Landmarker Lite bytes do not match the approved model.')
    return data


def _probe(load, name, func):
    try:
        return {'loaded': True, **func(load(name))}
    except (ImportError, OSError, AttributeError, RuntimeError) as exc:
        return {'loaded': False, 'reason': str(exc)}


def capabilities(load=None):
    """Runtime evidence only, not a matrix of claimed working capture models."""
    if load is None:
        from importlib import import_module as load

    def torch_info(t):
        # ROCm intentionally exposes torch.cuda; it must not be reported as NVIDIA.
        hip = getattr(t.version, 'hip', None)
        cu = getattr(t.version, 'cuda', None)
        return {'version': str(t.__version__), 'rocm_build': hip, 'cuda_build': cu,
                'cuda_or_hip_device_visible': bool(t.cuda.is_available()),
                'intel_xpu_device_visible': bool(getattr(t, 'xpu', None) and t.xpu.is_available())}

    info = {
        'scope': 'Current worker interpreter; visibility is not an end-to-end inference test.',
        'torch': _probe(load, 'torch', torch_info),
        'onnxruntime': _probe(load, 'onnxruntime', lambda m: {
            'registered_providers': list(m.get_available_providers())}),
        'mediapipe': _probe(load, 'mediapipe', lambda m: {
            'pose_task_api': hasattr(m.tasks.vision, 'PoseLandmarker'), 'version': str(m.__version__)}),
    }
    info['full_body_cuda_reconstruction_tested'] = False
    return info


def timestamp_ms(index, source_ms, fps, previous):
    """Prefer monotonic decoder PTS for VFR, otherwise advance by nominal period."""
    if not math.isfinite(fps) or not 0 < fps <= 1000:
        raise ValueError('Invalid video frame rate.')
    if math.isfinite(source_ms) and source_ms >= 0 and round(source_ms) > previous:
        return round(source_ms)
    if previous < 0:
        return round(index * 1000 / fps)
    nominal_step = round(index * 1000 / fps) - round((index - 1) * 1000 / fps)
    return previous + max(1, nominal_step)


def extract_sample(result):
    import numpy as np
    images = result.pose_landmarks
    world = result.pose_world_landmarks
    empty = lambda: np.full((33, 5), np.nan, np.float32)

    if not images and not world:
        return MISSING, empty(), empty()
    if len(images) > 1 or len(world) > 1:
        return AMBIGUOUS, empty(), empty()
    if len(images) != 1 or len(world) != 1:
        return INVALID, empty(), empty()
    try:
        def array(points):
            if len(points) != 33:
                raise ValueError('wrong landmark count')
            a = np.asarray([[p.x, p.y, p.z, p.visibility, p.presence]
                            for p in points], dtype=np.float32)
            if not np.isfinite(a).all() or np.any((a[:, 3:] < 0) | (a[:, 3:] > 1)):
                raise ValueError('invalid landmarks')
            return a
        return SINGLE, array(images[0]), array(world[0])
    except (AttributeError, TypeError, ValueError, OverflowError):
        return INVALID, empty(), empty()


@contextmanager
def _publication(out, *, suffix='.npz'):
    """Never overwrite the input/another file, even if the destination appears mid-run."""
    if out.suffix.lower() != suffix or out.exists():
        raise ValueError(f'Choose a new {suffix} output path; existing files are never replaced.')
    if not out.parent.is_dir():
        raise ValueError('Output directory does not exist.')
    fd, filename = tempfile.mkstemp(prefix='.pose-', suffix=suffix, dir=out.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            yield stream
        try:
            os.link(filename, out)
        except FileExistsError:
            raise ValueError('Destination appeared during capture; not overwritten.') from None
        except OSError as exc:
            raise OSError('Output needs a filesystem supporting hard links, e.g. NTFS.') from exc
    finally:
        Path(filename).unlink(missing_ok=True)


def capture(video, model, out, *, frames=None, progress=None):
    """Compute one local take. If two people are detected, emit an invalid gap, not guesses."""
    if frames is not None and not 1 <= frames <= MAX_FRAMES:
        raise ValueError(f'--frames must be between 1 and {MAX_FRAMES}.')
    video, out = Path(video), Path(out)
    if not video.is_file():
        raise ValueError('Input video not found.')
    if progress: progress('verify',0,1)
    model_bytes = verified_model(model)
    if progress: progress('verify',1,1)
    import cv2
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks.python import vision
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model_bytes,
                                          delegate=mp.tasks.BaseOptions.Delegate.CPU),
        running_mode=vision.RunningMode.VIDEO, num_poses=2, output_segmentation_masks=False)
    images, world, states, stamps = [], [], [], []
    start = time.monotonic()
    with _publication(out) as stream:
        reader = cv2.VideoCapture(str(video))
        try:
            if not reader.isOpened():
                raise ValueError('Could not open video.')
            fps = reader.get(cv2.CAP_PROP_FPS)
            raw_count = reader.get(cv2.CAP_PROP_FRAME_COUNT)
            declared = int(raw_count) if math.isfinite(raw_count) and raw_count > 0 else None
            if declared and declared > MAX_FRAMES and frames is None:
                raise ValueError(f'Experimental mode: split clips above {MAX_FRAMES} frames.')
            total = min(frames, declared) if frames and declared else (frames or declared or 0)
            if progress: progress('capture',0,total)
            with vision.PoseLandmarker.create_from_options(options) as detector:
                while frames is None or len(states) < frames:
                    ok, bgr = reader.read()
                    if not ok:
                        if declared and len(states) < min(frames or declared, declared):
                            raise ValueError('The video stopped decoding before the stated frame count.')
                        break
                    if len(states) >= MAX_FRAMES:
                        raise ValueError(f'Experimental mode: split clips above {MAX_FRAMES} frames.')
                    ts = timestamp_ms(len(states), reader.get(cv2.CAP_PROP_POS_MSEC), fps,
                                      stamps[-1] if stamps else -1)
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    result = detector.detect_for_video(frame, ts)
                    state, im, wo = extract_sample(result)
                    states.append(state); images.append(im); world.append(wo); stamps.append(ts)
                    if progress and (len(states)==1 or len(states)%10==0 or len(states)==total):
                        progress('capture',len(states),total)
        finally:
            reader.release()
        counts = {name: states.count(i) for i, name in enumerate(
            ('no_pose', 'one_pose', 'ambiguous', 'invalid'))}
        if not counts['one_pose']:
            raise ValueError(f'No valid single-person frames; no output written: {counts}')
        if progress: progress('capture',len(states),len(states))
        np.savez_compressed(stream, format=FORMAT, backend='mediapipe_cpu',
                            model_sha256=MODEL_SHA256, nominal_fps=fps,
                            columns=['x','y','z','visibility','presence'],
                            image_coordinate_system='normalized_xy_relative_z',
                            world_coordinate_system='hip_centered_meters_not_global',
                            status_labels=['no_pose','one_pose','ambiguous','invalid'],
                            state=np.asarray(states, np.uint8),
                            timestamp_ms=np.asarray(stamps, np.int64),
                            image_landmarks=np.stack(images), world_landmarks=np.stack(world))
    return {'backend':'CPU', 'decoded': len(states), **counts,
            'elapsed_seconds': round(time.monotonic()-start, 3), 'output': str(out)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--probe', action='store_true')
    modes.add_argument('--video', type=Path)
    modes.add_argument('--export-bvh', type=Path, help='Export experimental proxy BVH from a CPU pose NPZ.')
    parser.add_argument('--model', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--frames', type=int, help='Capture/export an explicit frame count.')
    parser.add_argument('--start-frame', type=int, help='BVH only: first frame, zero based (default 0).')
    parser.add_argument('--json-progress', action='store_true',help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    def progress(phase,current,total):
        if args.json_progress:
            print(json.dumps({'event':'progress','phase':phase,'current':current,'total':total}),flush=True)
    if args.probe:
        if any(v is not None for v in (args.model, args.out, args.frames,args.start_frame)):
            parser.error('--probe does not use capture options')
        _activate_cli_overlay()
        result = capabilities()
    elif args.export_bvh is not None:
        if args.model is not None or args.out is None:
            parser.error('--export-bvh requires --out and does not use --model')
        try:
            # Use ordinary scipy/numpy from the worker runtime, not the MediaPipe
            # face overlay's newer NumPy ABI.
            from .cpu_landmark_bvh import export_bvh
            result = export_bvh(args.export_bvh, args.out, start=args.start_frame or 0,frames=args.frames,progress=progress)
        except (ValueError, KeyError, TypeError, RuntimeError, OSError, ImportError) as exc:
            parser.exit(1,f'{exc}\n')
    else:
        if args.model is None or args.out is None or args.start_frame is not None:
            parser.error('--video requires --model and --out')
        _activate_cli_overlay()
        try:
            result = capture(args.video, args.model, args.out, frames=args.frames,progress=progress)
        except (ValueError, RuntimeError, OSError, ImportError) as exc:
            parser.exit(1, f'{exc}\n')
    if args.json_progress:
        print(json.dumps({'event':'result','result':result}),flush=True)
    else:
        print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
