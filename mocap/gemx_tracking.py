"""Use one verified SAM 3.1 People track in GEM-X without running another detector.

This worker-only bridge is based on the detector-boundary integration in
toyxyz_RGBMocap commit 02d07f1 (MIT). It deliberately leaves discovery, the
multi-person routes, and default GEM-X reconstruction unchanged.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import math
from pathlib import Path
import re
import shutil
from types import SimpleNamespace
from zipfile import BadZipFile, ZipFile

from .gemx_result import FPS
from .people_store import load_people, safe_child
from .project_workspace import child
from .storage import sha256
import json

MAX_TRACK_BYTES = 256 * 1024
SAM_MODELS = ('exmr', 'flowhmr', 'gvhmr', 'gemx')


@dataclass(frozen=True)
class Selection:
    clip: Path
    track: Path
    frames: int
    width: int
    height: int
    origin: dict
    hashes: dict

    def verify(self):
        if any(sha256(path) != digest for path, digest in self.hashes.items()):
            raise ValueError('SAM 3.1 source, clip or track changed. Run Find person again.')

    def copy_clip(self, target):
        shutil.copyfile(self.clip, target)
        if sha256(target) != self.hashes[self.clip]:
            raise ValueError('SAM 3.1 working video changed during preparation.')

    def actor(self, media):
        if (media['frames'], media['width'], media['height']) != (self.frames, self.width, self.height):
            raise ValueError('SAM 3.1 working video dimensions changed.')
        if sha256(self.track) != self.hashes[self.track]:
            raise ValueError('SAM 3.1 tracking changed. Run Find person again.')
        track = actor_boxes(self.track, self.frames, self.width, self.height)
        if sha256(self.track) != self.hashes[self.track]:
            raise ValueError('SAM 3.1 tracking changed while reading.')
        return track


def compatible_clip(state, start, end, interpolation):
    """Use exactly this scene's normalized grid, allowing a one-frame trim rounding."""
    frames, width, height = (state[k] for k in ('frames', 'width', 'height'))
    if (type(frames) is not int or not 4 <= frames <= 1800
            or any(type(v) is not int or v < 2 for v in (width, height))):
        raise ValueError('SAM 3.1 track does not match the 30 fps working clip.')
    first, last = float(state['start']), float(state['end'])
    decoded_end = first + frames/FPS
    if (state.get('person_preview') or state.get('people_root')
            or state.get('fps') != FPS
            or not all(math.isfinite(x) for x in (first,last,start,end))
            or abs(first-start) > 1e-6
            or abs(last-decoded_end) > 1/FPS + 1e-6
            or min(abs(last-end), abs(decoded_end-end)) > 1e-6
            or abs(frames-round((end-start)*FPS)) > 1
            or state.get('interpolation', '') != interpolation):
        raise ValueError('Video, trim, FPS or interpolation changed. Run Find person again.')
    return frames, width, height


def resolve_track(root, ref, video, start, end, interpolation):
    """Pin an existing 30-fps People group inside this workspace and one actor.

    We copy its prepared pixels rather than recoding the source: track boxes
    must belong to exactly the decoded frame grid supplied to GEM-X. The group
    may come from any already-existing SAM 3.1-capable single-video pipeline.
    """
    if (not isinstance(ref, dict) or not isinstance(ref.get('project'), str)
            or type(ref.get('person')) is not int or ref['person'] < 1
            or not isinstance(ref.get('fingerprint'), str)
            or not re.fullmatch(r'[0-9a-f]{64}', ref['fingerprint'])):
        raise ValueError('Choose exactly one current SAM 3.1 person.')
    try:
        folder = child(root, ref['project'])
        project = safe_child(folder, 'project.json')
        manifest_hash = sha256(project)
        state = json.loads(project.read_text(encoding='utf-8'))
        model = state['pipeline']['model']
        if model not in SAM_MODELS or not folder.is_relative_to(Path(root).resolve() / model):
            raise ValueError('SAM 3.1 group belongs to another workspace or model.')
        frames, width, height = compatible_clip(state, start, end, interpolation)
        video = Path(video).resolve(strict=True)
        source_hash = sha256(video)
        if state.get('source_sha256') != source_hash:
            raise ValueError('Source video changed. Run Find person again.')
        clip = safe_child(folder, 'input.mp4')
        people = safe_child(folder, 'people.json')
        clip_hash, people_hash = sha256(clip), sha256(people)
        group = load_people(folder)
        if not group or group.get('method') != 'SAM 3.1' or group.get('fingerprint') != ref['fingerprint']:
            raise ValueError('SAM 3.1 tracking changed. Run Find person again.')
        choice = next((p for p in group['people'] if p['id'] == ref['person']), None)
        if choice is None:
            raise ValueError('The selected person no longer exists. Run Find person again.')
        track = safe_child(folder, choice['preview'] + '/tracking.npz')
        if track.stat().st_size > MAX_TRACK_BYTES:
            raise ValueError('Unexpected SAM 3.1 track size.')
        track_hash = sha256(track)
        actor_boxes(track, frames, width, height) # reject invalid/missing actor before model loading
        selection = Selection(clip, track, frames, width, height,
                    dict(method='SAM 3.1', person=choice['id'], fingerprint=ref['fingerprint'],
                         source_sha256=source_hash, discovery_track_sha256=track_hash, clip_sha256=clip_hash),
                    {video:source_hash, clip:clip_hash, track:track_hash,
                     project:manifest_hash, people:people_hash})
        selection.verify()
        return selection
    except (OSError, KeyError, TypeError) as error:
        raise ValueError('SAM 3.1 selection is incomplete. Run Find person again.') from error


def actor_boxes(path, length, width, height):
    import numpy as np
    path = Path(path)
    # Bound compressed size and NPY declared shape before allocations. The
    # archive may be corrupt even though it was originally written locally.
    try:
        if path.stat().st_size > MAX_TRACK_BYTES:
            raise ValueError('Unexpected SAM 3.1 track size.')
        keys = {'boxes.npy', 'observed.npy'}
        with ZipFile(path) as archive:
            entries = archive.infolist()
            names = [e.filename for e in entries]
            if (len(names) != len(set(names)) or not keys <= set(names)
                    or not set(names) <= keys | {'K.npy'}
                    or sum(e.file_size for e in entries) > MAX_TRACK_BYTES):
                raise ValueError('Invalid SAM 3.1 track archive.')
            arrays = []
            for name, shape in (('boxes.npy', (length,4)), ('observed.npy', (length,))):
                with archive.open(name) as source:
                    version = np.lib.format.read_magic(source)
                    read_header = {(1,0): np.lib.format.read_array_header_1_0,
                                   (2,0): np.lib.format.read_array_header_2_0}.get(version)
                    if read_header is None:
                        raise ValueError('Unsupported SAM 3.1 array version.')
                    actual, _, dtype = read_header(source)
                    valid_dtype = dtype in (np.dtype('float32'), np.dtype('float64')) if name == 'boxes.npy' else dtype == np.dtype(bool)
                    if actual != shape or not valid_dtype:
                        raise ValueError('SAM 3.1 track does not match the working video.')
                with archive.open(name) as source:
                    arrays.append(np.lib.format.read_array(source, allow_pickle=False))
        boxes, seen = arrays
    except (BadZipFile, OSError, EOFError) as error:
        raise ValueError('Invalid SAM 3.1 track. Run Find person again.') from error
    indices = np.flatnonzero(seen)
    valid = boxes[seen]
    if (len(indices) < 3 or not np.isfinite(valid).all() or (valid[:, :2] < 0).any()
            or (valid[:, 2:] > [width, height]).any() or (valid[:, 2:] <= valid[:, :2]).any()):
        raise ValueError('Invalid SAM 3.1 person boxes. Run Find person again.')
    if np.diff(np.r_[-1, indices, length]).max() > FPS // 2 + 1:
        raise ValueError('Selected person is missing for over 0.5 s. Trim to a continuous shot and run Find person again.')
    return boxes.astype(np.float32), seen


@contextmanager
def selected_actor(body_video, track):
    """Override only the pinned GEM-X detector boundary, within one worker job.

    A retry or failed model extraction must always restore the original
    detector. No other motion model consumes this adapter.
    """
    if track is None:
        yield
        return
    import numpy as np
    from gem.common.detectors.tracks import smooth_boxes, square_crops

    boxes, observed = track
    indices = np.flatnonzero(observed)
    # Interpolate this actor only. Never substitute a more prominent person.
    filled = np.column_stack([np.interp(np.arange(len(boxes)), indices, boxes[observed, i])
                              for i in range(4)]).astype(np.float32)

    def use_actor(frames, detector, *, bbox_enlarge=1.2, **kwargs):
        if len(frames) != len(filled):
            raise ValueError('Unexpected GEM-X frame count for SAM 3.1.')
        return SimpleNamespace(boxes_xyxy=filled.copy(), observed_primary=observed.copy(),
                               boxes_xys=square_crops(smooth_boxes(filled), bbox_enlarge))

    original = body_video.YOLOXONNX, body_video.detect_track
    try:
        body_video.YOLOXONNX = lambda *args, **kwargs: None
        body_video.detect_track = use_actor
        yield
    finally:
        body_video.YOLOXONNX, body_video.detect_track = original
