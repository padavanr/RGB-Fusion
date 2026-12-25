"""Per-person neutral-frame calibration; captured face arrays stay untouched."""
import json
import numpy as np
from .storage import atomic_json

FILE = 'face_neutral.json'


def settings(root):
    path = root / FILE
    if not path.is_file():
        return dict(version=1, identity=None, people={})
    value = json.loads(path.read_text(encoding='utf-8'))
    if (not isinstance(value, dict) or value.get('version') != 1 or
            not isinstance(value.get('people'), dict)):
        raise ValueError('Invalid neutral face settings.')
    return value


def neutral_frames(archive):
    value = settings(archive.root)
    if value.get('identity') != archive.identity:
        return {}
    result = {}
    for ident in archive.ids:
        row = value['people'].get(str(ident))
        frame = row.get('frame') if isinstance(row, dict) else None
        slot = archive.index[ident]
        if (type(frame) is int and 0 <= frame < archive.valid.shape[1]
                and bool(archive.valid[slot, frame])):
            result[ident] = frame
    return result


REGIONS = ('lids', 'mouth')

def regional_frames(archive):
    """Only explicit overrides on the current performer/capture; never infer a neutral."""
    value = settings(archive.root)
    if value.get('identity') != archive.identity:
        return {}
    result = {}
    for ident, slot in archive.index.items():
        row = value['people'].get(str(ident))
        refs = row.get('regions') if isinstance(row, dict) else None
        if not isinstance(refs, dict):
            continue
        good = {region: frame for region, frame in refs.items() if region in REGIONS
                and type(frame) is int and 0 <= frame < archive.valid.shape[1]
                and bool(archive.valid[slot, frame])}
        if good:
            result[ident] = good
    return result

def region_mask(channels, region):
    prefixes = ('eyeBlink', 'eyeWide', 'eyeSquint') if region == 'lids' else ('mouth', 'jaw', 'tongue')
    return np.array([name.startswith(prefixes) for name in channels], dtype=bool)

def apply_neutral(values, channels, frame, regions):
    result = relative_values(values, frame) if frame is not None else values
    if not regions:
        return result
    result = result.copy()
    for region, idx in regions.items():
        mask = region_mask(channels, region)
        result[:, mask] = relative_values(values[:, mask], idx)
    return result

def apply_offsets(offsets, frame, regions):
    if not regions:
        return offsets if frame is None else offsets - offsets[frame]
    from .face_data import POINTS, CONTOURS
    result = offsets.copy() if frame is None else offsets - offsets[frame]
    for region, idx in regions.items():
        # Canthi are fixed anchors; a lid calibration should not move them.
        ids = ((set(CONTOURS[0]) | set(CONTOURS[1])) - {33,133,362,263}
               if region == 'lids' else set(CONTOURS[4]) | set(CONTOURS[5]))
        mask = np.array([p in ids for p in POINTS])
        result[:, mask] = offsets[:, mask] - offsets[idx, mask]
    return result

def set_neutral(archive, ident, frame, *, region='all'):
    if region not in ('all', *REGIONS):
        raise ValueError('Unknown neutral region.')
    if (ident not in archive.index or type(frame) is not int or
            not 0 <= frame < archive.valid.shape[1] or
            not bool(archive.valid[archive.index[ident], frame])):
        raise ValueError('Choose a frame where this person’s face was tracked successfully.')
    value = settings(archive.root)
    if value.get('identity') != archive.identity:
        value = dict(version=1, identity=archive.identity, people={})
    if region == 'all':
        value['people'][str(ident)] = dict(frame=frame)
    else:
        row = value['people'].get(str(ident))
        row = dict(row) if isinstance(row, dict) else {}
        sources = row.get('regions')
        row['regions'] = dict(sources) if isinstance(sources, dict) else {}
        row['regions'][region] = frame
        value['people'][str(ident)] = row
    atomic_json(archive.root / FILE, value)


def reset_neutral(root, ident, *, region='all'):
    if region not in ('all', *REGIONS):
        raise ValueError('Unknown neutral region.')
    value = settings(root)
    if region != 'all':
        row = value['people'].get(str(ident))
        regions = row.get('regions') if isinstance(row, dict) else None
        if isinstance(regions, dict) and region in regions:
            del regions[region]
            if not regions:
                del row['regions']
            if not row:
                del value['people'][str(ident)]
            atomic_json(root / FILE, value)
        return
    if value['people'].pop(str(ident), None) is not None:
        atomic_json(root / FILE, value)


def relative_values(values, frame):
    baseline = values[frame]
    # Keep the usable [neutral, full expression] range. Near-saturated neutral
    # channels have little usable information; cap gain to avoid huge noise.
    return np.clip((values - baseline) / np.maximum(1. - baseline, .1), 0., 1.)


def expression_values(archive, slot, *, smooth, frames=None, regions=None):
    from .face_smoothing import smooth_face_values

    values = archive.values[slot]
    if smooth:
        values = smooth_face_values(values, archive.valid[slot], float(archive.info['fps']), archive.channels,
                                    steady_blinks=archive.options['steady_blinks'])
    frames = neutral_frames(archive) if frames is None else frames
    frame = frames.get(archive.ids[slot])
    regions = regional_frames(archive) if regions is None else regions
    return apply_neutral(values, archive.channels, frame, regions.get(archive.ids[slot], {}))
