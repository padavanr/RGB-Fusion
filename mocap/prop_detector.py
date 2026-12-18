"""Sparse SAM 3.1 image grounding. Only the disposable ExMR process loads Torch."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from mocap.runtime_registry import activate
    activate(Path(sys.executable).resolve().parents[1], 'exmr')

import numpy as np


KINDS = ('rifle', 'pistol', 'sword')
MAX_EDGE = 1280
MAX_SAMPLES = 32


def _hands_at(hands, size):
    """Reliable palm centres and a rough palm length, in resized frame pixels."""
    if hands is None:
        return None
    palms, lengths = [], []
    for hand in hands:
        good = hand[:, 2] > .25
        if good.sum() < 6:
            continue
        pos = np.median(hand[good, :2], axis=0)
        if (pos >= 0).all() and (pos < size).all():
            palms.append(pos)
            lengths.append(np.linalg.norm(hand[0, :2] - hand[9, :2]))
    if not palms:
        return None
    return np.array(palms), float(np.clip(max(lengths), .018 * max(size), .1 * max(size)))


def _candidate(kind, score, mask, hands):
    """Reject remote props and downweight short silhouettes confused with a rifle."""
    y, x = np.nonzero(mask)
    if len(x) < 24 or len(x) > mask.size * .26:
        return None
    span = np.hypot(np.ptp(x), np.ptp(y))
    if hands is not None:
        palms, length = hands
        distance = min(np.min((x-u)**2 + (y-v)**2) for u, v in palms)**.5 / length
        if distance > 3.:
            return None
        score *= np.clip(1.5 - distance * .5, .25, 1.)
        if kind == 'rifle' and span < 3.8 * length:
            score *= .32
        elif kind == 'pistol' and span > 5. * length:
            score *= .35
    if score >= .20:
        return kind, float(score), mask
    return None


def _best(candidates):
    """Retain at most two non-duplicate masks, including separate visible fragments."""
    selected = []
    for row in sorted(candidates, key=lambda x: -x[1]):
        mask = row[2]
        if any(np.count_nonzero(mask & other) > .65 * min(mask.sum(), other.sum())
               for _, _, other in selected):
            continue
        selected.append(row)
        if len(selected) == 2:
            break
    return selected


def _clean(kind, mask):
    """Keep the compact slide, discarding disconnected wrist accessories.

    Long objects may have valid separate pieces on both sides of a hand.
    """
    if kind == 'pistol':
        import cv2
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n > 2:
            largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            return (labels == largest).astype(np.uint8)
    return mask


def _regions(processor, image, prompts, hands, bounds=None):
    from PIL import Image
    height, width = image.shape[:2]
    x, y, w, h = bounds or (0, 0, width, height)
    state = processor.set_image(Image.fromarray(image[y:y+h, x:x+w]))
    for prompt in prompts:
        output = processor.set_text_prompt(prompt, state)
        scores = output['scores'].float().cpu().numpy()
        for i in np.argsort(-scores)[:3]:
            mask = output['masks'][int(i), 0].cpu().numpy().astype(np.uint8)
            if bounds:
                # This close-up cannot establish the extent of a clipped prop.
                if mask[[0, -1]].any() or mask[:, [0, -1]].any():
                    continue
                canvas = np.zeros((height, width), np.uint8)
                canvas[y:y+h, x:x+w] = mask
                mask = canvas
            kind = 'pistol' if prompt == 'handgun' else prompt
            item = _candidate(kind, scores[i], mask, hands)
            if item is not None:
                yield item


def _frame(processor, image, hands):
    candidates = list(_regions(processor, image, KINDS, hands))
    if hands is not None and not any(s >= .62 and k != 'pistol' for k, s, _ in candidates):
        palms, length = hands
        size = np.array(image.shape[1::-1])
        side = max(1, int(np.clip(8 * length, .2 * size.min(), .46 * size.min())))
        centers = palms
        if len(palms) == 2 and np.linalg.norm(palms[1] - palms[0]) < .5 * side:
            centers = [palms.mean(axis=0)]
        for center in centers:
            x, y = np.clip(np.rint(center - side / 2).astype(int), 0, size - side)
            candidates.extend(_regions(processor, image, ('pistol', 'handgun'), hands, (x, y, side, side)))
    return [(kind, score, _clean(kind, mask)) for kind, score, mask in _best(candidates)]


def _infer(project, indices, weights, work):
    import gc
    import cv2
    import torch
    from mocap import sam31_runtime, sam31_engine
    from mocap.compute_policy import configure_worker_cpu
    from mocap.model_session import set_memory_budget
    from mocap.models import BY_KEY, ready
    from mocap.prop_autogrip import landmarks
    from mocap.storage import sha256

    torch.set_num_threads(configure_worker_cpu('sam31_people'))
    cv2.setNumThreads(2)
    spec = BY_KEY['sam31_people']
    if weights != spec.path or not ready(spec):
        # A separate, preinstalled tracking runtime may lack a local receipt.
        if sha256(weights) != spec.expected_sha256:
            raise RuntimeError('The local SAM 3.1 checkpoint failed verification.')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('SAM 3.1 requires CUDA with native bfloat16 support.')
    set_memory_budget(*torch.cuda.mem_get_info())
    overlay = sam31_runtime.location(Path(sys.executable).resolve().parents[1])
    sam31_runtime.activate(overlay)
    cap = cv2.VideoCapture(str(project / 'input.mp4'))
    try:
        width, height, count = [round(cap.get(k)) for k in
                                (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_COUNT)]
        if min(width, height) < 1 or indices[-1] >= count:
            raise RuntimeError('The selected video frames are unavailable.')
        scale = min(1., MAX_EDGE / max(width, height))
        size = max(1, round(width * scale)), max(1, round(height * scale))
        _, hands = landmarks(project, size, count)
        detector = sam31_engine.predictor(weights, overlay).model.detector
        # Drop the video tracker and its buffers. Only a single image and its
        # visual features are needed for all text queries on a sampled frame.
        gc.collect()
        torch.cuda.empty_cache()
        from sam3.model.sam3_image_processor import Sam3Processor
        processor = Sam3Processor(detector, confidence_threshold=.20)
        rows = []
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            for done, index in enumerate(indices, 1):
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, bgr = cap.read()
                if not ok:
                    raise RuntimeError('Cannot decode selected frame.')
                if bgr.shape[1::-1] != size:
                    bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
                image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                palms = _hands_at(hands[index], size) if hands is not None else None
                for kind, score, mask in _frame(processor, image, palms):
                    rows.append((index, kind, score, np.packbits(mask)))
                (work/'done').write_text(str(done), encoding='ascii')
        np.savez(work/'result.npz', size=size, frames=[r[0] for r in rows], kinds=[r[1] for r in rows],
                 scores=[r[2] for r in rows], packed=[r[3] for r in rows])
    finally:
        cap.release()


def _load(path, indices):
    with np.load(path, allow_pickle=False) as data:
        w, h = map(int, data['size'])
        frames, kinds, scores = data['frames'], data['kinds'], data['scores']
        packed = data['packed']
    if (not 1 <= min(w, h) <= max(w, h) <= MAX_EDGE or not len(frames) == len(kinds) == len(scores) == len(packed)
            or len(frames) > 2 * len(indices) or (len(packed) and packed.shape != (len(frames), (w*h+7)//8))):
        raise RuntimeError('Invalid SAM mask output.')
    rows = []
    for i, kind, score, bits in zip(frames, kinds, scores, packed):
        if i not in indices or kind not in KINDS or not 0. <= score <= 1. or bits.dtype != np.uint8:
            raise RuntimeError('Invalid SAM observation.')
        rows.append((int(i), str(kind), float(score), np.unpackbits(bits, count=w*h).reshape(h, w)))
    return rows


def _launch(project, indices, progress, work):
    from .models import BY_KEY
    from .paths import ROOT
    from .processing_guard import ProcessingGuard
    from .sam31_runtime import location

    root = Path(os.environ.get('RGB_MOCAP_TRACK_RUNTIME', ROOT)).resolve()
    location(root)
    python = root/'runtime_exmr/python.exe'
    model = BY_KEY['sam31_people']
    weights = root/'models'/model.relative
    if not weights.is_file():
        weights = model.path
    if not python.is_file() or not weights.is_file():
        raise RuntimeError('The local SAM 3.1 model or runtime is unavailable.')
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
               HF_HOME=str(work), TORCH_HOME=str(work), MPLCONFIGDIR=str(work), CUDA_CACHE_DISABLE='1',
               TEMP=str(work), TMP=str(work), TMPDIR=str(work), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    command = [str(python), '-I', '-B', '-X', 'utf8', '-u', str(Path(__file__).resolve()),
               str(project), json.dumps(indices), str(weights)]
    proc = subprocess.Popen(command, cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    try:
        guard = ProcessingGuard(proc.pid)
        last, check = 0, 0.
        while proc.poll() is None:
            try:
                done = int((work/'done').read_text(encoding='ascii'))
                if done > last:
                    guard.output()
                    last = done
            except (OSError, ValueError):
                pass
            if progress is not None:
                progress(last, len(indices))
            if time.monotonic() >= check:
                message = guard.check()
                if message:
                    raise RuntimeError(message)
                check = time.monotonic() + 1.
            time.sleep(.1)
        if proc.returncode:
            error = work/'error'
            raise RuntimeError(error.read_text('utf8') if error.is_file() else 'SAM 3.1 could not start.')
        if progress is not None:
            progress(len(indices), len(indices))
        return _load(work/'result.npz', indices)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()


def detect(project, indices, progress=None):
    """Return sparse (frame, kind, score, binary mask) detections for one prepared take."""
    if not indices:
        return []
    if len(indices) > MAX_SAMPLES or any(type(i) is not int or i < 0 for i in indices):
        raise ValueError('Invalid prop detection frames.')
    indices = sorted(set(indices))
    if progress is not None:
        progress(0, len(indices))
    try:
        project = Path(project).resolve()
        if not (project/'input.mp4').is_file():
            raise RuntimeError('Missing prepared video.')
        with TemporaryDirectory(prefix='rgb_props_') as folder:
            return _launch(project, indices, progress, Path(folder))
    except (InterruptedError, RuntimeError):
        raise
    except Exception as error:
        raise RuntimeError('Local SAM 3.1 detection is unavailable.') from error


if __name__ == '__main__':
    try:
        _infer(Path(sys.argv[1]), json.loads(sys.argv[2]), Path(sys.argv[3]), Path.cwd())
    except Exception as exc:
        Path('error').write_text(str(exc)[:500] or type(exc).__name__, encoding='utf8')
        raise SystemExit(1)
