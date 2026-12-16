"""Quick-start camera probe. Any uncertainty leaves the full camera solve enabled."""
from math import ceil, floor
from pathlib import Path


def is_static_camera(video, first, end):
    """Check a local, short, constant-rate clip. Times are seconds, end exclusive."""
    try:
        if not (0 <= first < end and 0.8 <= end - first <= 15 and Path(video).is_file()):
            return False
        import cv2
        import numpy as np
        cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not (12 <= fps <= 120):
                return False
            start, stop = floor(first * fps + 1e-6), ceil(end * fps - 1e-6)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not (12 <= stop - start <= 900 and stop <= total and total <= fps * 15 + 1):
                return False
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if min(w, h) < 240 or w * h > 4096 * 2160 or max(w, h) > 3 * min(w, h):
                return False
            if start and not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
                return False
            size = tuple(round(v * 640 / max(w, h)) for v in (w, h))
            for i in range(start, stop):
                ok, image = cap.read()
                if not ok or image.shape[:2] != (h, w):
                    return False
                if not abs(cap.get(cv2.CAP_PROP_POS_MSEC) * fps / 1000 - i) < .51:
                    return False
                frame = cv2.cvtColor(cv2.resize(image, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                if i == start:
                    ref = frame
                    p = cv2.goodFeaturesToTrack(ref, 400, .004, 11, blockSize=5)
                    if p is None:
                        return False
                    uv = p[:, 0] / size
                    x, y = uv.T
                    edge = (abs(x - .5) > .2) | (y < .34) | (y > .8)
                    mask = edge & (uv.min(1) > .035) & (uv.max(1) < .965)
                    p, uv = p[mask], uv[mask]
                    if len(p) < 40:
                        return False
                    hits = np.zeros(len(p), dtype=int)
                    continue
                # Always compare with frame zero. Incremental flow misses a slow pan.
                q, valid, err = cv2.calcOpticalFlowPyrLK(ref, frame, p, None, winSize=(19, 19), maxLevel=0)
                drift = np.linalg.norm((q - p)[:, 0], axis=1)
                good = (valid[:, 0] > 0) & (err[:, 0] < 9) & (drift < 1.6)
                if good.mean() < .75 or not np.median(drift) <= 1.0:
                    return False
                hits += good
            # A stationary logo or a few corners on the subject are insufficient.
            fixed = uv[hits >= .95 * (stop - start - 1)]
            if len(fixed) < max(30, .65 * len(p)):
                return False
            cells = (fixed * (6, 4)).astype(int)
            return bool(np.all(np.ptp(fixed, axis=0) >= (.55, .4)) and
                        len(np.unique(cells, axis=0)) >= 8)
        finally:
            cap.release()
    except Exception:
        # The probe is advisory. Normal decoding and diagnostics run in the workflow.
        return False
