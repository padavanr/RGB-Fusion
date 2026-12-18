"""Use the same fitted shaft and timing for viewing, character bake and object FBX."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, BadZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from .retarget.rod_bake import FILE, SHAFT
from .retarget.file_paths import io_path


def keypoints(project, row, count, size):
    """Use only the current Fusion take with exactly matching image coordinates."""
    project = Path(project)
    if not (project/'rgb_fusion.json').is_file():
        return None
    try:
        timing = json.loads((project/'rgb_fusion.json').read_text(encoding='utf8'))['timing']
        if (timing['frames'] != count or (timing['width'], timing['height']) != tuple(size)
                or abs(timing['start']-row['start']) > 1e-5 or abs(timing['fps']-row['fps']) > 1e-5):
            return None
        path = project/'rgb_fusion.npz'
        with ZipFile(path) as z:
            if z.getinfo('hands.npy').file_size > count*2*21*3*8+4096:
                return None
        with np.load(path, allow_pickle=False) as data:
            hands = data['hands']
        if hands.shape == (count, 2, 21, 3) and hands.dtype.kind == 'f':
            return hands
    except (OSError, EOFError, ValueError, TypeError, KeyError, BadZipFile):
        pass
    return None


def diameter(row, track):
    """Rod Y is length. For nonuniform scaling use the area-equivalent diameter."""
    if row.get('diameters_mm'):
        return float(row['diameters_mm'][1])
    override = row.get('diameter_mm')
    if override is not None:
        return float(override)
    size = track['size'] * np.asarray(row['offset']['scale'])
    return round(float(1000 * np.sqrt(size[0] * size[2])), 2)


def sized(row, track):
    if not row.get('diameter_mm') and not row.get('diameters_mm'):
        return track
    size = np.array(track['size'], float)
    size[[0, 2]] = (diameter(row, track) * .001) / np.asarray(row['offset']['scale'])[[0, 2]]
    return dict(track, size=size)


def control(row, track, person, auto):
    d = diameter(row, track)
    ranges = row.get('contacts', {}).get(str(person), auto)
    if not 12 <= d <= 70 or not any(ranges):
        return None
    result = dict(id=row['id'], diameter_mm=d, ranges=ranges, start=row['start'],
                  fps=row['fps'], frames=len(track['valid']))
    if row.get('diameters_mm'):
        result['diameters_mm'] = list(row['diameters_mm'])
    # An offset moves the collision surface even when the diameter is unchanged.
    # Preserve the signature of older takes with an identity transform.
    from .object_tracks import identity_offset
    offset = {**identity_offset(), **row['offset']}
    if offset != identity_offset():
        result['offset'] = offset
    result['signature'] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    return result


def assign(owner, takes, *, capture=False):
    """Map by project identity. Never arbitrarily choose between actors or rods."""
    rods = [r for r in getattr(owner, '_object_rows', ()) if r['kind']=='Rod' and not r['_stale']
            and r.get('fit_rod_to_hand', True)]
    if not rods or not owner.object_root():
        return takes
    people = owner.object_people()
    result = []
    for take in takes:
        item = dict(take)
        project = Path(take['project']).resolve()
        if owner.people_root is None:
            person = 1 if project == owner.project.resolve() else None
        else:
            entry = owner.scene_data.by_project.get(project) if owner.scene_data else None
            person = entry.ident if entry is not None else None
        if person is not None and (project/'rgb_fusion.json').is_file():
            candidates = []
            for row in rods:
                if row.get('rod_contact_person', people[0][0] if len(people)==1 else None) != person:
                    continue
                track = owner._object_tracks[row['id']]
                record = owner.rod_contact(row, track, person)
                target = control(row, track, person, record['auto'])
                if target:
                    candidates.append((target, row, track, record))
            if len(candidates)==1:
                target, row, track, record = candidates[0]
                if capture:
                    fitted = owner.fitted_rod_track(row, track, person, record)
                    hands = owner.object_hands(row, fitted, person)
                    target['trajectory'] = snapshot(fitted, hands, owner.object_alignment())
                item['rod'] = target
            elif len(candidates)>1:
                owner.log.append('Multiple handles for one actor. Enable Fit Rod to Hand on just one rod.')
        result.append(item)
    return result


def snapshot(track, hands, alignment):
    """Freeze the fitted object before character anchoring in the worker request."""
    from .object_tracks import MAX_FRAMES
    if not 1 <= len(track['valid']) <= MAX_FRAMES:
        raise ValueError('Invalid handle frame count.')
    frozen = {key: np.asarray(track[key]).tolist() for key in ('valid','size','position','rotation')}
    valid = np.isfinite(hands).all(axis=2)
    if alignment is not None:
        hands = (hands-alignment[:3,3]) @ alignment[:3,:3]
        frozen['alignment'] = alignment.tolist()
    frozen['hands'] = np.where(valid[...,None], hands, 0.).tolist()
    frozen['observed'] = valid.tolist()
    return frozen


def _placement(take, alignment):
    """Return rigid take-to-object placement before the scene camera adjustment."""
    if take.get('transform') is not None:
        return np.asarray(take['transform'], float)
    if alignment is not None:
        return np.linalg.inv(alignment)
    return np.eye(4)


def _palms_on_track(take, samples, alignment):
    transform = _placement(take, alignment)
    samples[..., :3] = samples[..., :3] @ transform[:3,:3].T + transform[:3,3]
    samples[..., 3:6] = samples[..., 3:6] @ transform[:3,:3].T
    return samples


def _surface_widths(profile, hands, valid, centre, axis, length):
    """Widest section under each hand, allowing 55 mm either side of the palm centre."""
    widths = np.asarray(profile, float)
    if widths.shape != (3,) or not np.all((widths>=12.) & (widths<=70.)):
        raise ValueError('Invalid handle profile.')
    along = np.sum((hands-centre[:,None])*axis[:,None], axis=-1)
    length = np.maximum(.001, np.asarray(length).reshape(-1,1))
    low, high = (along-.055)/length, (along+.055)/length
    result = np.maximum(np.interp(low, [-.5,0,.5], widths), np.interp(high, [-.5,0,.5], widths))
    middle = (low<=0)&(high>=0)
    result[middle] = np.maximum(result[middle], widths[1])
    for i, mask in enumerate(valid.T):
        ids = np.flatnonzero(mask)
        result[:,i] = np.interp(np.arange(len(result)), ids, result[ids,i]) if len(ids) else widths[1]
    return result.T.round(3)


def _continuous_axis(quats, valid):
    """Keep labelled rod ends consistent when the fitted cylinder swaps poles."""
    rotations = Rotation.from_quat(quats)
    axes = rotations.apply([0.,1.,0.])
    flips = np.zeros(len(valid),bool)
    flips[1:] = (valid[1:] & valid[:-1]) & (np.sum(axes[1:]*axes[:-1],axis=1)<0.)
    if not flips.any():
        return quats
    phase = np.cumsum(flips)
    reverse = ((phase-phase[np.maximum.accumulate(np.where(valid,0,np.arange(len(valid))))])%2)==1
    result = np.array(quats, copy=True, dtype=float)
    result[reverse] = (rotations[reverse]*Rotation.from_quat([1.,0.,0.,0.])).as_quat()
    return result


def initial_widths(take, receipt):
    from .object_tracks import identity_offset
    control = take['rod']
    raw = control['trajectory']
    offset = {**identity_offset(), **control.get('offset', {})}
    rotation = Rotation.from_quat(_continuous_axis(raw['rotation'],np.asarray(raw['valid'],bool)))
    centre = np.asarray(raw['position']) + rotation.apply(offset['position'])
    axis = (rotation * Rotation.from_quat(offset['rotation'])).apply([0.,1.,0.])
    length = raw['size'][1] * offset['scale'][1]
    valid = np.asarray(raw['valid'],bool)[:,None] & np.asarray(raw['observed'],bool)
    values = _surface_widths(control['diameters_mm'], np.asarray(raw['hands']), valid, centre, axis, length)
    time = take['start'] + np.arange(receipt['frames'])/receipt['fps']
    idx = np.floor((time-control['start'])*control['fps']+1e-6).astype(int)
    return values[:,np.clip(idx,0,values.shape[1]-1)].tolist()


def refine_widths(folder, receipt):
    """One correction pass for changed arm spans or a slide across a tapered section."""
    from .storage import atomic_json
    if not receipt['rod'].get('diameters_mm') or not (folder/SHAFT).is_file():
        return False
    path = folder/'fusion-grasp.json'
    grasp = json.loads(path.read_text(encoding='utf8'))
    handle = grasp['handle_grip']
    palms = np.load(io_path(folder/FILE), allow_pickle=False)
    shaft = np.load(io_path(folder/SHAFT), allow_pickle=False)
    valid = (shaft[:,6:7]>0.) & (palms[:,:,6]>0.)
    widths = _surface_widths(handle['diameters_mm'], palms[:,:,:3], valid,
                             shaft[:,:3], shaft[:,3:6], shaft[:,6])
    if not np.any(valid.T & (abs(widths-handle['hand_diameters_mm'])>.5)):
        return False
    handle['hand_diameters_mm'] = widths.tolist()
    atomic_json(path, grasp)
    return True


def bake_shaft(folder, take, receipt):
    """Run the same object fit as playback, then sample the actual rod in take space."""
    from .object_tracks import identity_offset, MAX_FRAMES
    path = Path(io_path(folder/FILE))
    if not path.is_file():
        return
    control = take['rod']
    raw = control['trajectory']
    n = control['frames']
    if not 1 <= n <= MAX_FRAMES:
        raise ValueError('Invalid handle track duration.')
    track = {k:np.asarray(raw[k], dtype=bool if k=='valid' else float)
             for k in ('valid','size','position','rotation')}
    hands, observed = np.asarray(raw['hands'], float), np.asarray(raw['observed'], bool)
    if (hands.shape != (n,2,3) or observed.shape != (n,2) or track['valid'].shape != (n,)
            or track['size'].shape != (3,) or np.any(track['size']<=0.)
            or track['position'].shape != (n,3) or track['rotation'].shape != (n,4)
            or not all(np.isfinite(v).all() for v in [hands,*track.values()])):
        raise ValueError('Invalid handle track data.')
    hands[~observed] = np.nan
    fps, frames = receipt['fps'], receipt['frames']
    base = np.load(path, mmap_mode='r', allow_pickle=False)
    if base.shape != (frames,2,7):
        raise ValueError('Mismatched handle animation.')
    time = control['start'] + np.arange(n)/control['fps']
    idx = np.floor((time-take['start'])*fps+1e-6).astype(int)
    active = (idx >= 0) & (idx < frames)
    samples = base[idx[active]].astype(float)
    alignment = raw.get('alignment')
    palms = np.zeros((n,2,7))
    palms[active] = _palms_on_track(take, samples, alignment)
    fitted = anchor(track, hands, palms, control['fps'])
    offset = control.get('offset', identity_offset())
    rotation = Rotation.from_quat(fitted['rotation'])
    centre = fitted['position'] + rotation.apply(offset['position'])
    axis = (rotation * Rotation.from_quat(offset['rotation'])).apply([0.,1.,0.])
    m = _placement(take, alignment)
    centre = (centre-m[:3,3]) @ m[:3,:3]
    axis = axis @ m[:3,:3]
    time = take['start'] + np.arange(frames)/fps
    idx = np.floor((time-control['start'])*control['fps']+1e-6).astype(int)
    valid = (idx>=0) & (idx<n) & track['valid'][np.clip(idx,0,n-1)]
    shaft = np.zeros((frames,7), np.float32)
    shaft[valid,:3] = centre[idx[valid]]
    shaft[valid,3:6] = axis[idx[valid]]
    shaft[valid,6] = track['size'][1] * offset['scale'][1]
    np.save(io_path(folder/SHAFT), shaft, allow_pickle=False)


def _handoff(rotation, ids, weights, fps):
    """Bridge a discontinuous change of shaft axis around the second grip.

    The leading palm stays planted. Leave the measured swing and all frames
    with two closed hands intact, even on a fast turn.
    """
    axis = rotation.apply([0., 1., 0.])
    following = weights.min(1)
    edges = np.flatnonzero((np.diff(ids)==1) & (np.diff(following)!=0.)
                           & (abs((axis[:-1]*axis[1:]).sum(1)) < .94))
    if not len(edges):
        return rotation
    width = max(2, round(.085*fps))
    fixed = axis.copy()
    for i in edges:
        start, stop = i, i+1
        while (start>0 and i-start<width and ids[start]-ids[start-1]==1
               and following[start]<1. and max(weights[start-1])>=.99):
            start -= 1
        while (stop<len(ids)-1 and stop-i<width and ids[stop+1]-ids[stop]==1
               and following[stop]<1. and max(weights[stop+1])>=.99):
            stop += 1
        if stop-start < 2:
            continue
        a, b = axis[[start,stop]]
        if a @ b < 0.:
            b = -b
        normal = np.cross(a, b)
        sine = np.linalg.norm(normal)
        angle = np.arctan2(sine, a @ b)
        t = np.arange(1,stop-start)/(stop-start)
        turn = t*t*(3.-2.*t)*angle
        fixed[start+1:stop] = Rotation.from_rotvec(
            turn[:,None]*normal/max(1e-10,sine)).apply(a)
    fixed *= np.where(np.sum(fixed*axis, axis=1, keepdims=True)<0., -1., 1.)
    cross = np.cross(axis, fixed)
    sine = np.linalg.norm(cross, axis=1)
    angle = np.arctan2(sine, (axis*fixed).sum(1))
    return Rotation.from_rotvec(cross*(angle/np.maximum(sine,1e-10))[:,None]) * rotation


def _free_edges(position, valid, active, fps):
    """Blend abrupt changes of coordinate origin after release or just before pickup.

    Only touch continuously observed free frames. Never bridge a tracking gap
    or smooth a fast swing with a hand still attached.
    """
    steps = max(3, round(.18*fps))
    for a,b in np.flatnonzero(np.diff(np.r_[False, valid & ~active, False])).reshape(-1,2):
        for held, sign in ((a-1,1), (b,-1)):
            if not 0<=held<len(position) or not active[held]:
                continue
            jump = position[held+sign]-position[held]
            if np.linalg.norm(jump)<max(.14,12./fps):
                continue
            both_held = a>0 and b<len(position) and active[a-1] and active[b]
            count = min(steps, (b-a)//2 if both_held else b-a)
            if count<2:
                continue
            ids = held+sign*np.arange(1,count)
            t = (np.arange(1,count)/count)[:,None]
            # Delay the first movement so the opening hand has time to clear the shaft.
            weight = t**3*(10.-15.*t+6.*t**2)
            position[ids] = position[held]+weight*(position[ids]-position[held])


def anchor(track, source, palms, fps=30.):
    """Follow a different arm span while retaining the actor's slide and shaft roll."""
    weight = np.where(np.isfinite(source).all(axis=2), palms[:, :, 6], 0.)
    ids = np.flatnonzero(track['valid'] & (weight.max(1)>0.))
    if not len(ids):
        return track
    base = Rotation.from_quat(track['rotation'][ids])
    axis = base.apply([0., 1., 0.])
    target = palms[ids, :, :3]
    hand_axis = palms[ids, :, 3:6]
    w = weight[ids]
    # Keep one orientation across a swap of the leading hand.
    between = target[:, 1]-target[:, 0]
    span = np.linalg.norm(between, axis=1)
    length = track['size'][1]
    pair = w.min(1) * ((span > .05) & (span <= length))
    both = between / np.maximum(span[:, None], 1e-6)
    both *= np.where(np.sum(both*axis, axis=1, keepdims=True)<0, -1., 1.)
    # An ambiguous angle near 90 degrees must not flip the shaft.
    pair *= np.clip((np.sum(both*axis, axis=1)-.10)/.30, 0., 1.)
    main = w.argmax(1)
    palm = hand_axis[np.arange(len(ids)), main]
    dot = np.sum(axis*palm, axis=1, keepdims=True)
    aligned = np.where(dot<0, -palm, palm)
    # The tracked object remains authoritative for a single grasp. Correct
    # a small wrist yaw only when the palm and object agree on the axis.
    one = axis + np.clip((abs(dot)-.80)/.18, 0., 1.) * (aligned-axis)
    goal = one + pair[:, None]*(both-one)
    cross = np.cross(axis, goal)
    norm = np.linalg.norm(cross, axis=1)
    angle = np.arctan2(norm, (axis*goal).sum(1)) * w.max(1)
    new = Rotation.from_rotvec(cross*(angle/np.maximum(norm, 1e-8))[:, None])*base
    new = _handoff(new, ids, w, fps)
    direction = new.apply([0., 1., 0.])
    center = track['position'][ids]
    influence = (w/np.maximum(w.sum(1, keepdims=True), 1e-8))[:, :, None]
    src = (np.where(influence > 0., source[ids], 0.)*influence).sum(1)
    dst = (target*influence).sum(1)
    u = np.sum((src-center)*axis, axis=1)
    # Constrain the slide so neither grip can leave the finite rod.
    projected = np.sum((target-dst[:, None])*direction[:, None], axis=2)
    u = np.clip(u, -length*.5 - projected.min(1)*pair, length*.5 - projected.max(1)*pair)
    # During a handoff, blend the slide along the shaft, but pivot the turn
    # about the still-closed hand. A weighted midpoint alone pulls the shaft
    # sideways out of that palm until both hands are fully attached.
    lead = target[np.arange(len(ids)), main] - dst
    along = np.sum(lead*direction, axis=1)
    priority = (w.max(1)-w.min(1)) / np.maximum(1.-pair, 1e-8)
    dst += priority[:, None]*(lead - along[:, None]*direction)
    u += priority*(np.clip(u+along, -length*.5, length*.5) - (u+along))
    pos = np.asarray(track['position'], float).copy()
    rot = np.asarray(track['rotation'], float).copy()
    pos[ids] += w.max(1)[:, None]*(dst-u[:, None]*direction-center)
    rot[ids] = new.as_quat()
    _free_edges(pos, track['valid'], track['valid'] & (weight.max(1)>0.), fps)
    rot = _continuous_axis(rot, track['valid'])
    return dict(track, position=pos, rotation=rot)


def target_character(owner, descriptor):
    """Resolve the same rig for solo display, rod playback and export."""
    selected = owner.selected_character()
    if not selected and owner.solo_mannequin.isChecked():
        row = owner.selected_object()
        if not row or row['id'] != descriptor['id']:
            return None
    candidates = []
    for c in ([selected] if selected else owner.characters):
        if not c.get('visible', True) or c.get('needs_retarget') or c.get('result')!=owner.active_result:
            continue
        takes = [t for t in c.get('takes', ()) if t.get('rod', {}).get('signature') == descriptor['signature']]
        if takes:
            candidates.append((c, takes))
    if len(candidates) == 1:
        return candidates[0]
    focus = getattr(owner, '_handle_focus', None)
    if focus and owner.selected_object() and owner.selected_object()['id'] == descriptor['id']:
        return next((pair for pair in candidates if pair[0]['id'] == focus), None)
    return None


def _layer_source(owner, folder):
    # A save replaces the viewport tuple. Unloaded takes (including a direct
    # object export before playback) can still have layers on disk.
    asset = getattr(owner, 'character_assets', {}).get(str(folder), {}).get('asset', {})
    if 'layers' in asset:
        layers = asset['layers']
        return (id(layers), id(layers[1])) if layers else None, layers
    try:
        stat = Path(io_path(folder/'animation-layers.json')).stat()
    except FileNotFoundError:
        return None, None
    return (stat.st_mtime_ns, stat.st_size), None


def on_character(owner, row, track, person, cached, descriptor):
    """Bind the grip before applying object offsets and scene alignment."""
    target = target_character(owner, descriptor)
    if target is None:
        return track
    c, takes = target
    try:
        folders = [owner.character_path(c['animation']+'/'+take['folder']) for take in takes]
        layers = [_layer_source(owner, folder) for folder in folders]
        key = c['animation'], descriptor['signature'], id(track), tuple(stamp for stamp, _ in layers)
        if cached.get('target_key') == key:
            return cached['target']
        clocks = row['start'] + np.arange(len(track['valid'])) / row['fps']
        palms = np.zeros((len(clocks), 2, 7))
        alignment = owner.object_alignment()
        for take, folder, (stamp, edits) in zip(takes, folders, layers):
            path = folder/FILE
            if not 1 <= take['frames'] <= 54000 or path.stat().st_size > 4*1024**2:
                continue
            a = np.load(io_path(path), allow_pickle=False, mmap_mode='r')
            if a.shape != (take['frames'],2,7) or a.dtype!=np.float32:
                continue
            frame = np.floor((clocks-take['start'])*take['fps']+1e-6).astype(int)
            active = (frame>=0) & (frame<len(a))
            samples = a[frame[active]].astype(float)
            if stamp is not None and len(samples):
                from .retarget.animation_layers import wrist_samples
                from .retarget.layer_profile import preview_layers
                anchors, profile = edits or preview_layers(folder)
                if anchors['frames'] != len(a):
                    raise ValueError('Mismatched handle animation.')
                samples = wrist_samples(folder, frame[active], samples, anchors, profile)
            if not np.isfinite(samples).all() or (abs(samples[..., :3])>1e4).any() or (
                    (samples[...,6]<0) | (samples[...,6]>1)).any():
                continue
            palms[active] = _palms_on_track(take, samples, alignment)
        hands = owner.object_hands(row, track, person)
        if alignment is not None:
            hands = (hands-alignment[:3,3])@alignment[:3,:3]
        result = anchor(track, hands, palms, row['fps'])
    except (ValueError, KeyError, OSError, EOFError, TypeError, np.linalg.LinAlgError):
        return track
    cached.update(target_key=key, target=result)
    return result
