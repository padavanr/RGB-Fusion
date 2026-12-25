"""Optional ARKit morph data for the character's existing GPU skinning pass."""
from pathlib import Path
from hashlib import sha256
import json
import os
from zipfile import BadZipFile, ZipFile

import numpy as np

from .blender_face import face_track
from .file_paths import io_path


FILE = 'preview-face.npz'
BINDING = 'preview-face.binding.json'
MAX_BYTES = 48 * 1024**2
MAX_MORPHS = 72


def coordinates(block, count):
    result = np.empty((count, 3), dtype=np.float32)
    block.data.foreach_get('co', result.ravel())
    return result


def group_weights(mesh, index):
    return np.fromiter(
        (next((g.weight for g in vertex.groups if g.group == index), 0.) for vertex in mesh.vertices),
        dtype=np.float32, count=len(mesh.vertices),
    )


def write_preview(path, objects, axes, weights_path, frames, *, pmx=False):
    names, weights, match_name = face_track(objects, weights_path, frames, pmx=pmx)
    if len(names) > MAX_MORPHS:
        raise ValueError('The character has too many mapped face morphs for the preview.')
    channels = {match_name(name): i for i, name in enumerate(names)}
    vertex_count = sum(len(obj.data.vertices) for obj in objects)
    budget = MAX_BYTES - weights.nbytes - (vertex_count + 1) * 4 - 4096
    indices, entries = [], []
    matched = set()
    start = 0
    for obj in objects:
        mesh = obj.data
        count = len(mesh.vertices)
        shapes = mesh.shape_keys
        if shapes is not None and shapes.use_relative:
            groups = {}
            to_world = np.asarray(obj.matrix_world, dtype=np.float32)[:3, :3].T @ axes
            for block in shapes.key_blocks[1:]:
                channel = channels.get(match_name(block.name))
                if channel is None:
                    continue
                delta = coordinates(block, count) - coordinates(block.relative_key, count)
                group = obj.vertex_groups.get(block.vertex_group) if block.vertex_group else None
                if group is not None:
                    if group.index not in groups:
                        groups[group.index] = group_weights(mesh, group.index)
                    delta *= groups[group.index][:, None]
                used = np.flatnonzero(np.any(np.abs(delta) > 1e-8, axis=1))
                if not len(used):
                    continue
                budget -= len(used) * 16
                if budget < 0:
                    raise ValueError('Face shape keys exceed the character preview size limit.')
                packed = np.empty((len(used), 4), dtype=np.float32)
                packed[:, :3] = delta[used] @ to_world
                packed[:, 3] = channel
                if not np.isfinite(packed).all():
                    raise ValueError('Face shape keys contain invalid vertex deltas.')
                indices.append(used + start)
                entries.append(packed)
                matched.add(channel)
        start += count
    if not entries:
        return 0
    # Store only nonzero deltas, grouped by vertex. The GPU traverses each row
    # before skinning with only the morph weights uploaded each frame.
    vertices = np.concatenate(indices)
    offsets = np.empty(vertex_count + 1, dtype=np.uint32)
    offsets[0] = 0
    np.cumsum(np.bincount(vertices, minlength=vertex_count), out=offsets[1:])
    deltas = np.concatenate(entries)[np.argsort(vertices, kind='stable')]
    # Keep the exact source channel for each stored morph column. Geometry
    # never needs rebuilding just because the capture or neutral face changed.
    # PMX has nonlinear combined blink/wink mappings; its existing baked weights
    # remain unchanged here rather than guessing a linear ARKit mapping.
    metadata = {}
    if not pmx:
        from ..face_rig import auto_profile, cc_profile_kind
        from .custom_face import rig_names
        from .blender_face import read_face_track
        source, _ = read_face_track(weights_path, frames)
        morphs = rig_names(objects)
        if cc_profile_kind(morphs):
            mapping = {b['target']: b['channel'] for b in auto_profile(morphs)['bindings']
                       if b['channel'] in source}
            if list(mapping) == list(names):
                metadata['face_source_channels'] = np.asarray(list(mapping.values()))
        if not metadata and list(names) == list(source):
            metadata['face_source_channels'] = np.asarray(source)
    np.savez(io_path(path), face_offsets=offsets, face_deltas=deltas,
             face_weights=np.clip(weights, 0., 1.), **metadata)
    return len(matched)


def _digest(path):
    digest = sha256()
    with Path(io_path(path)).open('rb') as stream:
        for chunk in iter(lambda: stream.read(256 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save_legacy_binding(folder, mapping):
    """Persist only an already verified legacy channel-to-column binding.

    The small sidecar is independent of geometry, body animation and rig data.
    It cannot be reused after the corresponding preview archive changes.
    """
    from ..face_data import CHANNELS
    from ..storage import atomic_json
    folder = Path(folder)
    mapping = list(mapping)
    p = folder / FILE
    if (not p.is_file() or p.stat().st_size > MAX_BYTES or not os.access(folder, os.W_OK)
            or not 1 <= len(mapping) <= MAX_MORPHS or not set(mapping).issubset(CHANNELS)):
        return False
    value = dict(schema=1, preview_sha256=_digest(p), source_channels=mapping)
    atomic_json(folder / BINDING, value)
    return True


def legacy_binding(folder, width):
    from ..face_data import CHANNELS
    folder = Path(folder)
    try:
        p = Path(io_path(folder / BINDING))
        if p.stat().st_size > 8192:
            return None
        value = json.loads(p.read_text(encoding='utf8'))
        rows = value.get('source_channels')
        if (value.get('schema') != 1 or not isinstance(rows, list) or len(rows) != width
                or not all(isinstance(n, str) and n in CHANNELS for n in rows)
                or value.get('preview_sha256') != _digest(folder / FILE)):
            return None
        return np.asarray(rows)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def read_preview(folder, vertices, frames):
    path = Path(io_path(folder / FILE))
    try:
        if path.stat().st_size > MAX_BYTES:
            return {}
        with ZipFile(path) as archive:
            if sum(item.file_size for item in archive.infolist()) > MAX_BYTES:
                return {}
        with np.load(path, allow_pickle=False) as archive:
            face = {name: archive[name] for name in ('face_offsets', 'face_deltas', 'face_weights')}
            if 'face_source_channels' in archive:
                face['face_source_channels'] = archive['face_source_channels']
    except (OSError, BadZipFile, ValueError, KeyError, EOFError):
        return {}
    # NumPy returns raw bytes for ZIP entries without an NPY header.
    if not all(isinstance(value, np.ndarray) for value in face.values()):
        return {}
    offsets, deltas, weights = face['face_offsets'], face['face_deltas'], face['face_weights']
    if (offsets.shape != (vertices + 1,) or offsets.dtype != np.uint32
            or deltas.ndim != 2 or deltas.shape[1] != 4 or deltas.dtype != np.float32
            or weights.ndim != 2 or weights.shape[0] != frames or not 1 <= weights.shape[1] <= MAX_MORPHS
            or weights.dtype != np.float32 or not np.isfinite(weights).all()
            or np.any((weights < 0.) | (weights > 1.))
            or not np.isfinite(deltas).all() or offsets[0] != 0 or offsets[-1] != len(deltas)
            or np.any(offsets[1:] < offsets[:-1])):
        return {}
    channels = deltas[:, 3]
    if np.any((channels < 0) | (channels >= weights.shape[1]) | (channels != np.floor(channels))):
        return {}
    mapping = face.get('face_source_channels')
    if mapping is not None:
        from ..face_data import CHANNELS
        if mapping.shape != (weights.shape[1],) or mapping.dtype.kind != 'U' or not set(mapping.tolist()).issubset(CHANNELS):
            # Preserve the original preview, but never trust invalid binding metadata.
            face.pop('face_source_channels', None)
    if 'face_source_channels' not in face:
        saved = legacy_binding(folder, weights.shape[1])
        if saved is not None:
            face['face_source_channels'] = saved
            face['face_binding_legacy'] = True
    return face

NATIVE_FILE = 'preview-native-face.npz'

def _native_quat_matrix(wxyz):
    q=np.asarray(wxyz,dtype=np.float64)
    if q.shape!=(4,) or not np.isfinite(q).all() or abs(float(q@q)-1.)>1e-8:
        raise ValueError('Invalid native quaternion')
    w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]],np.float64)


def native_palette_descriptor(palette, bind_world, face_names, ancestor, A):
    names=tuple(palette)
    f=tuple(face_names)
    if len(names)!=len(set(names)) or len(f)!=3 or len(set(f))!=3 or not set(f).issubset(names):
        raise ValueError('Invalid sparse native palette')
    B=np.asarray(bind_world,np.float64)
    if B.shape!=(len(f),4,4) or not np.isfinite(B).all():
        raise ValueError('Invalid native bind matrices')
    C=np.eye(4);C[:3,:3]=np.asarray(A,np.float64).T
    if not np.allclose(C@C.T,np.eye(4),atol=1e-8,rtol=0):
        raise ValueError('Invalid application coordinate basis')
    # Nearest controlled ancestor, not arbitrary parent; supports hierarchy
    # chains but will reject cycles or unknown parents.
    ordered=[]
    remaining=set(f)
    while remaining:
        ready=sorted(n for n in remaining if ancestor.get(n) is None or ancestor[n] in ordered)
        if not ready:raise ValueError('Invalid facial bone parent graph')
        ordered.extend(ready);remaining.difference_update(ready)
    return dict(palette=names,face=f,rows={n:names.index(n) for n in f},
                bind={n:B[i] for i,n in enumerate(f)},inverse={n:np.linalg.inv(B[i]) for i,n in enumerate(f)},
                ancestor=ancestor,ordered=ordered,C=C)


def patch_native_palette(base, desc, samples, enabled=True):
    """Update exactly the three facial skin matrices; bytes of other rows unchanged."""
    original=np.asarray(base)
    if original.shape!=(len(desc['palette'])+1,4,4) or original.dtype!=np.float32 or not np.isfinite(original).all():
        raise ValueError('Invalid base body preview palette')
    if not enabled:
        return original.copy()
    if set(samples)!=set(desc['face']):
        raise ValueError('Unexpected native bone set')
    if all(tuple(t['rotation'])==(1.,0.,0.,0.) and tuple(t['location'])==(0.,0.,0.)
           for t in samples.values()):
        return original.copy()
    C=desc['C'];out=original.copy();G={};native={}
    for n in desc['face']:
        idx=desc['rows'][n]
        # S_base in Fusion basis = C G_base B^-1 C^T.
        G[n]=C.T@original[idx].astype(np.float64)@C@desc['bind'][n]
    for n in desc['ordered']:
        s=samples[n];delta=np.eye(4);delta[:3,:3]=_native_quat_matrix(s['rotation'])
        loc=np.asarray(s['location'],np.float64)
        if loc.shape!=(3,) or not np.isfinite(loc).all():raise ValueError('Invalid native location')
        delta[:3,3]=loc
        parent=desc['ancestor'].get(n)
        if parent is None:
            current=G[n]
        else:
            current=native[parent]@np.linalg.inv(G[parent])@G[n]
        native[n]=current@delta
        out[desc['rows'][n]]=C@native[n]@desc['inverse'][n]@C.T
    return out



def _native_json(path):
    path = Path(io_path(path))
    try:
        if path.stat().st_size <= 8 * 1024**2:
            value = json.loads(path.read_text(encoding='utf8'))
            if isinstance(value, dict):
                return value
    except (OSError, ValueError, RecursionError):
        pass
    return {}


def read_native_preview(folder, frames, palette_size, face_asset):
    """Native cache is all-or-nothing. Ordinary shape-only rigs are unchanged.

    Verify the plan, geometry/frames receipts and exact ARKit-to-morph ordering
    once in the loader thread. Never infer a native plan from a baked legacy rig.
    """
    folder = Path(folder)
    path = Path(io_path(folder / NATIVE_FILE))
    rig = _native_json(folder / 'mixamo-rig.json')
    info = _native_json(folder / 'import.json')
    if not ('cc_native_face' in rig or 'cc_native_face' in info or path.exists()):
        return {}
    from .cc_native import validate_native_metadata, metadata_summary
    from ..face_data import CHANNELS
    from .mapping import A
    try:
        native = rig['cc_native_face']
        plan = validate_native_metadata(native)
        if info.get('kind') != 'mixamo' or info.get('cc_native_face') != metadata_summary(native):
            raise ValueError('Native CC rig/import receipt differs.')
        if path.stat().st_size > MAX_BYTES:
            raise ValueError('Native face preview exceeds the asset limit.')
        fields = {'schema', 'mode', 'rig_key', 'plan_sha256', 'palette_names',
                  'face_bones', 'face_ancestor', 'bind_world', 'face_native_values',
                  'face_native_channels', 'preview_sha256', 'face_sha256', 'frames_sha256'}
        with ZipFile(path) as archive:
            entries = archive.infolist()
            if (len(entries) != len(fields) or {e.filename for e in entries} != {f+'.npy' for f in fields}
                    or sum(e.file_size for e in entries) > MAX_BYTES):
                raise ValueError('Invalid native face preview archive.')
        with np.load(path, allow_pickle=False) as archive:
            payload = {name: archive[name] for name in fields}
        if not all(isinstance(v, np.ndarray) for v in payload.values()):
            raise ValueError('Invalid native face preview arrays.')
        def scalar(key, kind):
            a = payload[key]
            if a.shape != () or a.dtype.kind not in kind:
                raise ValueError('Invalid native face preview scalar: '+key)
            return a.item()
        def string_rows(key, count):
            a = payload[key]
            if a.shape != (count,) or a.dtype.kind != 'U':
                raise ValueError('Invalid native face preview names: '+key)
            rows = tuple(a.tolist())
            if any(len(n)>256 or any(ord(c)<32 for c in n) for n in rows):
                raise ValueError('Invalid native face preview name.')
            return rows
        if scalar('schema','iu') != 1 or scalar('mode','U') != native['mode']:
            raise ValueError('Invalid native face preview mode.')
        for key in ('rig_key','plan_sha256'):
            if scalar(key,'U') != native[key]:
                raise ValueError('Native face preview binding differs.')
        for key, name in (('preview_sha256','preview.npz'), ('face_sha256',FILE),
                          ('frames_sha256','preview-frames.npy')):
            if scalar(key,'U') != _digest(folder / name):
                raise ValueError('Native face preview file checksum differs: '+name)
        palette = string_rows('palette_names', palette_size-1)
        bones = string_rows('face_bones', 3)
        ancestors = string_rows('face_ancestor', 3)
        if (bones != tuple(plan['bones']) or any(not n for n in palette)
                or any(n and n not in bones for n in ancestors)):
            raise ValueError('Native face palette binding differs.')
        bind = payload['bind_world']
        if bind.dtype != np.float64 or bind.shape != (3,4,4) or not np.isfinite(bind).all():
            raise ValueError('Invalid native face bind matrices.')
        if not np.allclose(bind[:,3,:], np.asarray([0.,0.,0.,1.]), atol=1e-8, rtol=0):
            raise ValueError('Invalid native CC affine matrices.')
        desc = native_palette_descriptor(palette, bind, bones,
                  {n: p or None for n,p in zip(bones, ancestors)}, A)
        channels = string_rows('face_native_channels', len(CHANNELS))
        if channels != tuple(CHANNELS):
            raise ValueError('Native face source channel order differs.')
        values = payload['face_native_values']
        if (values.dtype!=np.float32 or values.shape!=(frames,len(channels))
                or not np.isfinite(values).all() or np.any((values<0)|(values>1))):
            raise ValueError('Invalid native canonical face weights.')
        mapping = [b['channel'] for b in plan['profile']['bindings']]
        if ('face_weights' not in face_asset or 'face_source_channels' not in face_asset
                or face_asset.get('face_binding_legacy')
                or tuple(face_asset['face_source_channels'].tolist()) != tuple(mapping)):
            raise ValueError('Native raw corrective binding is missing or differs.')
        ids = tuple(channels.index(n) for n in mapping)
        # Exact identity of stored source and shape rows, bounded temporary size.
        for first in range(0,frames,512):
            last = min(frames,first+512)
            if not np.array_equal(values[first:last,list(ids)],face_asset['face_weights'][first:last]):
                raise ValueError('Native bones and raw correctives use different tracks.')
        return dict(cc_native_preview=dict(plan=plan, descriptor=desc, morph_ids=ids),
                    face_native_values=values, face_native_channels=channels)
    except (OSError, BadZipFile, ValueError, KeyError, TypeError, EOFError,
            IndexError, np.linalg.LinAlgError, RecursionError) as error:
        raise ValueError('Native CC preview invalid; reimport the original FBX and JSON or retarget: '+str(error)) from error
