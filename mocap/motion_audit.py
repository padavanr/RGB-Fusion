"""Measure the actual Y-up preview, including the editor's contact and IK solve."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation

from .retarget import animation_layers as layers, contact_lock
from .retarget.file_paths import io_path
from .retarget.mapping import NAMES


SIDES = ('Left', 'Right')
ARMS = tuple(side+joint for side in SIDES for joint in ('Arm', 'ForeArm', 'Hand'))
INDEX = {name:i for i, name in enumerate(NAMES)}
HANDS = [INDEX[s+'Hand'] for s in SIDES]
ENDS = tuple(contact_lock.ENDS)


class Cancelled(Exception):
    """The worker stopped before publishing a result."""


@dataclass
class Sample:
    positions: np.ndarray  # Frame x canonical joint x XYZ in metres.
    axes: np.ndarray       # World-space orthonormal joint bases.
    errors: np.ndarray     # Residual distance to the blended IK goal in mm.
    targets: np.ndarray    # A missing goal is not a measured zero error.
    contact: np.ndarray    # Active contact for each end effector.
    protected: np.ndarray  # Extra grip protection on both sides of the handoff.


def _norm(v):
    return np.linalg.norm(v, axis=-1)


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges.reshape(-1, 2)


def _baked_contacts(folder, n):
    """Keep authored releases and handoffs safe even with the lock disabled."""
    protected = np.zeros((n, 2), bool)
    handle = Path(io_path(folder/'handle-preview.npy'))
    if handle.is_file():
        grip = np.load(handle, mmap_mode='r', allow_pickle=False)
        if grip.shape != (n, 2, 7):
            raise ValueError('Invalid handle track')
        protected |= grip[:,:,6] > 0.
    for file, fields in [('motion-source-contacts', ('active',)),
                         ('motion-mixamo-contact-plan', ('active', 'handoff_envelope')),
                         ('motion-mixamo-stance', ('weights', 'planned'))]:
        path = Path(io_path(folder/(file+'.npz')))
        if path.is_file():
            with np.load(path,allow_pickle=False) as data:
                for key in fields:
                    if key in data.files:
                        values = data[key]
                        if values.shape != (n, 2 if key=='handoff_envelope' else 4):
                            raise ValueError('Invalid hand contact track')
                        protected |= values[:,-2:] > 0.
    return protected


def _sample(frames, anchors, profile, tick, base=None, changed=None):
    n = len(frames)
    if base is None:
        contact = np.zeros((n,len(ENDS)), bool)
        tracks = contact_lock.plan(anchors, profile.get('contacts'))
        for j, role in enumerate(ENDS):
            if role in tracks:
                contact[:,j] = tracks[role][2] > 0.
        if profile.get('prop'):
            from .retarget.prop_motion import timing
            fps = profile.get('contacts',{}).get('fps',30.)
            weights = timing(anchors,profile['prop'],fps)
            for j, hand in enumerate(contact_lock.HANDS):
                contact[:,ENDS.index(hand)] = weights[:,j] > 0.
        protected = contact[:,[ENDS.index(s+'Hand') for s in SIDES]].copy()
        protected |= _baked_contacts(anchors['folder'],n)
        prop = profile.get('prop')
        # A generated stance owns the resting arm as well. Adding even
        # zero-valued arm keys would disable its counterpose for the whole clip.
        if prop and prop.get('stance') and prop['motion'] != 'follow':
            protected[:] = True
        sample = Sample(np.empty((n,len(NAMES),3)), np.empty((n,len(NAMES),3,3)),
                        np.zeros(contact.shape), np.zeros_like(contact), contact, protected)
        ids = range(n)
    else:
        sample = Sample(base.positions.copy(), base.axes.copy(), base.errors.copy(),
                        base.targets.copy(), base.contact, base.protected)
        ids = np.flatnonzero(changed)
    joints = [anchors['roles'][r] for r in NAMES]
    bind = anchors['bind'][joints]
    for j, frame in enumerate(ids):
        if j % 4 == 0:
            tick(j / len(ids))
        goals = {}
        pose = layers.preview_frame(frames[frame], int(frame), anchors, profile, goals)
        world = pose[joints] @ bind
        sample.positions[frame] = world[:,:3,3]
        sample.axes[frame] = world[:,:3,:3]
        sample.errors[frame] = 0.
        sample.targets[frame] = False
        for role, point in goals.items():
            sample.targets[frame,ENDS.index(role)] = True
            sample.errors[frame,ENDS.index(role)] = 1000*_norm(world[INDEX[role],:3,3]-point)
    # Remove scale (including FBX centimetre conversion) and small shears.
    for j in range(0,len(ids),512):
        batch = ids[j:j+512]
        u, _, vt = np.linalg.svd(sample.axes[batch])
        sample.axes[batch] = u @ vt
    if not all(np.isfinite(a).all() for a in (sample.positions, sample.axes, sample.errors)):
        raise ValueError('Non-finite pose during motion analysis')
    tick(1.)
    return sample


def quiet_phases(sample, fps):
    """Do not classify a motion reversal, strike or the first pause after it as still."""
    wrist = sample.positions[:,HANDS]
    elbow = sample.positions[:,[INDEX[s+'ForeArm'] for s in SIDES]]
    return _quiet(wrist, elbow, sample.axes[:,HANDS], sample.protected, fps)


def _quiet(wrist, elbow, axes, protected, fps):
    out = ~protected
    for points in (wrist, elbow):
        path = gaussian_filter1d(points, max(.6, fps*.035), axis=0, mode='nearest')
        velocity = np.gradient(path, axis=0)*fps
        accel = _norm(np.gradient(velocity, axis=0))*fps
        out &= (_norm(velocity) < .75) & (accel < 8.)
        out[1:] &= _norm(np.diff(points,axis=0))*fps < 1.4
    # Preserve fast wrist rolls even if the wrist origin stays in place.
    smoothed = gaussian_filter1d(axes, max(.65, fps*.04), axis=0, mode='nearest')
    angular = np.linalg.norm(np.gradient(smoothed, axis=0), axis=(-2,-1))*fps/np.sqrt(2.)
    out &= angular < np.deg2rad(200.)
    pad = max(2,round(fps*.075))
    out = ~maximum_filter1d(~out, size=pad*2+1, axis=0)
    for side in range(2):
        for start, stop in _runs(out[:,side]):
            if stop-start < max(7, round(.18*fps)):
                out[start:stop,side] = False
    return out


def _jitter(values):
    # A fourth difference is zero for smooth cubic travel. Divide by the
    # response at Nyquist so a +/- 1 mm alternating offset reads as 1 mm.
    noise = np.zeros(values.shape[:2])
    if len(values) >= 5:
        delta = np.diff(values, n=4, axis=0).reshape(len(values)-4,values.shape[1],-1)
        noise[2:-2] = _norm(delta)/16.
    return noise


def noise(sample, quiet):
    position = _jitter(sample.positions[:,HANDS])*1000
    turn = np.rad2deg(_jitter(sample.axes[:,HANDS])/np.sqrt(2.))
    return np.where(quiet, position, 0.), np.where(quiet, turn, 0.)


def _screen(anchors, fps):
    """Scan the baked wrists, elbows and torso before another full-body solve."""
    n = anchors['frames']
    if n < max(7, round(.18*fps)):
        return 'busy'
    protected = _baked_contacts(anchors['folder'],n)
    if protected.all():
        return 'busy'
    frames = contact_lock.frames_for(anchors)
    joints = [anchors['roles'][side+role] for role in ('Hand','ForeArm') for side in SIDES]
    joints += [anchors['roles'][role] for role in ('Hips','Neck','Head')]
    bind = anchors['bind'][joints]
    points = np.empty((n,len(joints),3))
    axes = np.empty((n,4,3,3))
    for i in range(0,n,2048):
        part = slice(i,i+2048)
        world = frames[part,joints] @ bind
        points[part] = world[:,:,:3,3]
        bases = world[:,[0,1,5,6],:3,:3]
        axes[part] = bases/np.maximum(np.linalg.norm(bases,axis=-2,keepdims=True),1.e-10)
    if n>=9 and fps>=18 and (_jitter(points[:,4:5]).max()>.00018 or
                            _jitter(axes[:,2:]).max()>.003):
        return None
    wrist = points[:,:2]
    axes = axes[:,:2]
    quiet = _quiet(wrist,points[:,2:4],axes,protected,fps)
    if not quiet.any():
        return 'busy'
    # This gate only rejects. Every proposed layer is measured again after IK.
    if (_jitter(wrist)[quiet].max()*1000. <= .125
            and np.rad2deg(_jitter(axes)[quiet].max()/np.sqrt(2.)) <= .08):
        return 'smooth'
    return None


def automatic(anchors, profile, fps, progress=None):
    """Return a removable layer on fresh bakes only. No writes or in-place edits."""
    if profile['layers'] or profile.get('prop') or profile.get('contacts',{}).get('edits'):
        return profile, dict(applied=False, reason='existing')
    reason = _screen(anchors, fps)
    if reason:
        return profile, dict(applied=False, reason=reason)
    result = analyse(anchors['folder'], profile, fps, smooth=True, progress=progress,
                     stabilise_body=True)
    layer = result['layer']
    if layer is None:
        return profile, dict(applied=False, reason=result['reason'])
    layer['name'] = layer['name'].replace('Pulse', 'Pulse Auto')
    info = dict(applied=True, layer=layer['name'], before=result['before']['metrics'],
                after=result['after']['metrics'])
    return dict(profile, layers=[layer]), info


def _reversal(steps):
    a,b = steps[:-1], steps[1:]
    # Require opposite components, not just a fast change of speed.
    return np.pad(np.sqrt(np.maximum(0., -np.sum(a*b, axis=-1))), ((1,1),(0,0)))


def report(sample, quiet, fps):
    """Return one dominant diagnostic per frame and ranked contiguous peaks."""
    n = len(sample.positions)
    peaks, metrics = [], {}
    risk = np.zeros(n)
    rows = []

    def add(key, roles, values, threshold, measured=True):
        metrics[key] = float(values.max(initial=0.)) if measured else None
        best = values.argmax(axis=1)
        raw = values[np.arange(n),best]
        score = raw/threshold
        rows.append((key, roles, raw, threshold, best, score))
        np.maximum(risk, score, out=risk)

    pos, angle = noise(sample, quiet)
    add('jitter', contact_lock.HANDS, pos, 1.5, quiet.any())
    add('wobble', contact_lock.HANDS, angle, .8, quiet.any())
    for key, values in [('noise_mm', pos), ('noise_deg', angle)]:
        metrics[key] = float(np.sqrt(np.mean(values[quiet]**2))) if quiet.any() else None
    if n > 2:
        add('reversal', NAMES, _reversal(np.diff(sample.positions,axis=0))*1000, 14.)
        delta = sample.axes[:-1].swapaxes(-2,-1) @ sample.axes[1:]
        spin = Rotation.from_matrix(delta.reshape(-1,3,3)).as_rotvec().reshape(n-1,len(NAMES),3)
        add('turn', NAMES, np.rad2deg(_reversal(spin)), 9.)
    else:
        metrics.update(turn=None, reversal=None)
    for name, roles in [('support',contact_lock.FEET), ('grip',contact_lock.HANDS)]:
        js = [ENDS.index(r) for r in roles]
        active = sample.targets[:,js] & sample.contact[:,js]
        add(name, roles, np.where(active,sample.errors[:,js],0.), 3., active.any())
    free = sample.targets & ~sample.contact
    add('reach', ENDS, np.where(free,sample.errors,0.), 3., free.any())
    winner = np.argmax([r[-1] for r in rows], axis=0)
    # Group by cause and joint so a sustained contact error has one jump target.
    for j,(key, roles, raw, limit, best, score) in enumerate(rows):
        for k,role in enumerate(roles):
            for first, stop in _runs((winner==j) & (best==k) & (score>1.)):
                frame = int(first+np.argmax(score[first:stop]))
                peaks.append(dict(frame=frame, start=int(first), end=int(stop-1), role=role,
                                  key=key, value=float(raw[frame]), limit=limit, risk=float(score[frame])))
    peaks.sort(key=lambda r:(-r['risk'],r['frame']))
    return dict(metrics=metrics, peaks=peaks, risk=risk, affected=int((risk>1.).sum()),
                quiet=int(quiet.any(axis=1).sum()), fps=fps)


def analyse(folder, profile, fps, *, smooth=False, progress=None, cancel=None,
            stabilise_body=False):
    """Read an immutable clip. Progress is 0..100. Cancel is a threading.Event."""
    from .motion_filter import candidates, evaluate

    def check(percent):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        if progress is not None:
            progress(int(percent))

    check(0)
    folder = Path(folder)
    anchors = layers.load_anchors(folder)
    frames = np.load(io_path(folder/'preview-frames.npy'), mmap_mode='r', allow_pickle=False)
    if (frames.shape != (anchors['frames'],len(anchors['bind'])+1,4,4) or len(frames) < 2
            or not np.isfinite(fps) or fps <= 0):
        raise ValueError('Invalid preview for motion analysis')
    layers.validate(profile,len(frames),anchors['roles'])
    first = 40 if smooth else 98
    base = _sample(frames,anchors,profile,lambda f:check(first*f))
    quiet = quiet_phases(base, fps)
    before = report(base, quiet, fps)
    result = dict(before=before, after=None, layer=None, trials=[], reason=None)
    if smooth:
        stabilise_body = (stabilise_body and not profile['layers'] and not profile.get('prop')
                          and not profile.get('contacts',{}).get('edits'))
        arm_budget = 33 if stabilise_body else 58
        selected = base
        options, reason = candidates(base,quiet,fps,profile)
        result['reason'] = reason
        best = 0.
        for i,(layer,changed) in enumerate(options):
            proposed = dict(profile, layers=profile['layers']+[layer])
            layers.validate(proposed, len(frames), anchors['roles'])
            trial = _sample(frames, anchors, proposed, lambda f:check(first+arm_budget*(i+f)/len(options)),
                            base, changed)
            after = report(trial,quiet,fps)
            gain, rejection = evaluate(base,trial,before,after,quiet,fps)
            result['trials'].append(dict(name=layer['name'], gain=gain, reason=rejection))
            if rejection is None and gain > best:
                result.update(layer=layer, after=after)
                selected = trial
                best = gain
        if options and result['layer'] is None:
            result['reason'] = result['trials'][0]['reason']
        if stabilise_body:
            from .motion_filter import body_candidate, body_gain
            extra = body_candidate(selected,fps,anchors,profile,result['layer'])
            if extra is not None:
                layer,changed = extra
                proposed = dict(profile,layers=[layer])
                layers.validate(proposed,len(frames),anchors['roles'])
                trial = _sample(frames,anchors,proposed,lambda f:check(73+25*f),selected,changed)
                after = report(trial,quiet,fps)
                prior = result['after'] or before
                gain,reason = body_gain(selected,trial,prior,after)
                result['trials'].append(dict(name=layer['name'],gain=gain,reason=reason))
                if reason is None:
                    before['metrics'].update(body_mm=prior['metrics']['body_mm'],
                                             head_deg=prior['metrics']['head_deg'])
                    result.update(layer=layer,after=after,reason=None)
                elif result['layer'] is None:
                    result['reason'] = reason
    check(100)
    return result
