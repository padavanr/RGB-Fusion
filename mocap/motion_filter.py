"""Zero-phase corrections on a removable layer. Never rewrite the take."""
import json

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter1d
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

from .motion_audit import ARMS, HANDS, INDEX, SIDES, _norm, noise
from .retarget.mapping import NAMES, PARENTS


def _mask(quiet, profile, side, fps):
    free = quiet[:,side].copy()
    free[:2] = free[-2:] = False
    # Respect sparse authored poses. Dense sampled curves and generated
    # in-betweens still have a baseline underneath the removable correction.
    for layer in profile['layers']:
        if layer['mute'] or not layer['weight'] or layer.get('follows_previous'):
            continue
        for role, track in layer['keys'].items():
            if role in ARMS[side*3:side*3+3]+(SIDES[side]+'HandIK',) and len(track) < len(free)/4:
                free[[k[0] for k in track]] = False
    ramp = np.clip(distance_transform_edt(free)/max(2, round(.08*fps)), 0., 1.)
    return ramp*ramp*(3.-2.*ramp)


def _curve(values):
    # Bracket each nonzero interval with explicit zeros to prevent a held
    # endpoint or interpolation from carrying a correction into a strike.
    live = np.any(values != 0., axis=1)
    if not live.any():
        return []
    frames = np.flatnonzero(maximum_filter1d(live,3))
    return [[int(i),*values[i].tolist()] for i in frames]


def candidates(base, quiet, fps, profile):
    if not quiet.any():
        return [], 'busy'
    n = len(quiet)
    width = min((n-1)//2, max(2,round(fps*.065)))*2+1
    position, turn = noise(base,quiet)
    deltas = {}
    for j,side in enumerate(SIDES):
        blend = _mask(quiet, profile, j, fps)
        # Leave smooth trajectories alone even if the other arm is noisy.
        activity = np.maximum(position[:,j]/.25, turn[:,j]/.16)
        activity = maximum_filter1d(activity, width)
        blend *= np.clip(activity-.5, 0., 1.)
        if not blend.any():
            continue
        # Fit an even, centred low-order curve to the relative bases.
        # Project back to SO(3) before measuring the small local correction.
        for role in ARMS[3*j:3*j+3]:
            i = INDEX[role]
            local = base.axes[:,PARENTS[i]].swapaxes(-2,-1) @ base.axes[:,i]
            fitted = savgol_filter(local, width, 2, axis=0, mode='nearest')
            delta = Rotation.from_matrix(local.swapaxes(-2,-1) @ fitted).as_rotvec()
            delta *= np.minimum(1.,np.deg2rad(2.)/np.maximum(_norm(delta),1.e-9))[:,None]
            deltas[role] = delta*blend[:,None]
        # A standalone animation may be driven entirely by wrist IK keys.
        # Offset only an existing positional channel, never enable new IK.
        channel = side+'HandIK'
        if any(not l['mute'] and l['weight'] and any(any(r[1:]) for r in l['keys'].get(channel,()))
               for l in profile['layers']):
            path = base.positions[:,HANDS[j]]
            correction = savgol_filter(path, width, 2, axis=0, mode='nearest')-path
            correction *= np.minimum(1.,.006/np.maximum(_norm(correction),1.e-9))[:,None]
            deltas[channel] = correction*100.*blend[:,None]
            # Wrist IK counter-rotates the local hand to keep its world
            # orientation. Filtering that counter-rotation adds new noise.
            for role in ARMS[3*j:3*j+3]:
                del deltas[role]

    options = []
    for strength in (.38, .78):
        layer = dict(name=f'Pulse · {round(strength*100)}%', mute=False, weight=1., keys={})
        changed = np.zeros(n,bool)
        for role, raw in deltas.items():
            values = raw*strength
            if not role.endswith('IK'):
                values = Rotation.from_rotvec(values).as_euler('xyz',degrees=True)
            values = np.round(values,4)
            rows = _curve(values)
            if rows:
                layer['keys'][role] = rows
                changed |= np.any(values!=0., axis=1)
        if layer['keys']:
            # Keep the same size envelope as .fusionkeys, including indentation.
            combined = dict(profile,layers=profile['layers']+[layer])
            if len(json.dumps(dict(profile=combined),ensure_ascii=False,indent=2).encode())+128 > 7*1024**2:
                return [], 'size'
            options.append((layer, changed))
    return options, None if options else 'smooth'


def evaluate(base, trial, before, after, quiet, fps):
    """Measure finished poses after IK, including any coupled change to the torso."""
    m, t = before['metrics'], after['metrics']
    relative = []
    for key, floor in [('noise_mm', .035), ('noise_deg', .02)]:
        if t[key] > m[key]+max(.1*m[key],floor):
            return 0., 'noise'
        if m[key] > floor:
            relative.append((m[key]-t[key])/m[key])
    gain = float(np.mean(relative)) if relative else 0.
    if gain < .04:
        return gain, 'smooth'
    if np.any(after['risk'] > np.maximum(1.,before['risk']+.12)):
        return gain, 'peak'
    if np.any(trial.errors > base.errors+.25):
        return gain,'contact'
    shift = _norm(trial.positions-base.positions)
    if shift.max() > .012:
        return gain, 'pose'
    feet = [i for i,role in enumerate(NAMES) if role.endswith(('Foot','ToeBase'))]
    if np.any(shift[:,feet] > .00025):
        return gain, 'contact'
    for j in range(len(SIDES)):
        i = HANDS[j]
        fixed = base.protected[:,j] | ~quiet[:,j]
        if (np.any(shift[fixed,i] > .00025)
                or np.any(np.abs(base.axes[fixed,i]-trial.axes[fixed,i]) > .0005)):
            return gain, 'contact' if base.protected[:,j].any() else 'accent'
        a = _norm(np.diff(base.positions[:,i],axis=0))*fps
        b = _norm(np.diff(trial.positions[:,i],axis=0))*fps
        fast = maximum_filter1d(a, max(3,round(fps*.14))) > 1.25
        if np.any(np.abs(a[fast]-b[fast]) > .025):
            return gain, 'accent'
    return gain, None


def _highpass(values):
    """Signed version of the audit's centred fourth difference, zero at clip edges."""
    result = np.zeros_like(values)
    result[2:-2] = np.diff(values,n=4,axis=0)/16.
    return result


def body_candidate(sample,fps,anchors,profile,arms):
    """Fresh bakes only. Remove coherent camera-like translation before contact IK."""
    from scipy.ndimage import gaussian_filter1d
    from .retarget import contact_lock

    n = len(sample.positions)
    if n<9 or fps<18:
        return None
    hip = sample.positions[:,INDEX['Hips']]
    # Keep punches, throws, sharp stops and handovers intact. Relative arm
    # speed distinguishes running with an item from a strike on the spot.
    ids = HANDS+[INDEX[side+'ForeArm'] for side in SIDES]
    relative = sample.positions[:,ids]-hip[:,None]
    path = gaussian_filter1d(relative,max(1.,.043*fps),axis=0,mode='nearest')
    velocity = np.gradient(path,axis=0)*fps
    fast = (_norm(velocity).max(1)>1.75) | (_norm(np.gradient(velocity,axis=0)).max(1)*fps>21.)
    fast[1:] |= _norm(np.diff(relative,axis=0)).max(1)*fps>2.5
    travel = gaussian_filter1d(hip,max(1.,.043*fps),axis=0,mode='nearest')
    fast |= _norm(np.gradient(np.gradient(travel,axis=0),axis=0))*fps**2>18.
    window = 2*max(2,round(.065*fps))+1
    hold = maximum_filter1d(fast|sample.protected.any(1),window)
    hold[:2] = hold[-2:] = True
    if hold.all():
        return None

    # A local bend is not evidence that the whole actor moved. Only the
    # high-frequency component shared by the pelvis and upper body qualifies.
    trunk = [INDEX[k] for k in ('Hips','Spine','Spine1','Spine2','Neck','Head','LeftArm','RightArm')]
    residual = _highpass(hip)
    actual = _highpass(sample.positions[:,trunk].mean(1))
    magnitude = _norm(residual)
    agreement = np.clip((magnitude+.0001-_norm(residual-actual)) /
                        np.maximum(.00001,.6*magnitude),0.,1.)
    activity = np.clip((maximum_filter1d(magnitude,window)-.0001)/.00022,0.,1.)
    strength = .83*agreement*activity*np.minimum(1.,.0025/np.maximum(magnitude,1.e-9))
    # During partial locks a fraction of the translation reaches the sole.
    # Limit that fraction before solving and check the actual result below.
    tracks = contact_lock.plan(anchors,profile.get('contacts'))
    for foot in contact_lock.FEET:
        if foot in tracks:
            weights = tracks[foot][2]
            free = np.where(weights>0.,1.-weights,0.)
            strength = np.minimum(strength,.0002/np.maximum(1.e-9,magnitude*free))
    shift = -residual*strength[:,None]
    shift[hold] = 0.
    # A swinging foot follows the root. When a shift would add tremor to
    # its original path, attenuate the samples with an adverse gradient.
    # The symmetric fourth difference is its own adjoint away from the ends.
    for role in contact_lock.FEET:
        weights = tracks[role][2] if role in tracks else np.zeros(n)
        free = 1.-weights
        feet = sample.positions[:,[INDEX[role],INDEX[role[:-4]+'ToeBase']]]
        original = _highpass(feet)
        predicted = original+_highpass(shift*free[:,None])[:,None]
        if np.sum(predicted**2)>np.sum(original**2):
            slope = _highpass(original).mean(1)
            benefit = np.sum(-slope*shift,axis=1)
            cost = .5*free*_norm(shift)**2
            keep = np.clip(benefit/np.maximum(cost,1.e-12),0.,1.)
            shift[free>.001] *= (.3+.7*keep[free>.001])[:,None]
    corrections = {'Root': 100.*shift}

    # Correct small isolated head/neck tremor in the joint's own basis.
    # This branch never turns a parent of the hands or legs.
    for role in ('Neck','Head'):
        i = INDEX[role]
        local = sample.axes[:,PARENTS[i]].swapaxes(-2,-1) @ sample.axes[:,i]
        fitted = local-.72*_highpass(local)
        turn = Rotation.from_matrix(local.swapaxes(-2,-1) @ fitted).as_rotvec()
        size = _norm(turn)
        if size.max()<np.deg2rad(.12):
            continue
        spin = np.linalg.norm(np.gradient(gaussian_filter1d(local,max(1.,.04*fps),axis=0),
                                          axis=0),axis=(-2,-1))*fps/np.sqrt(2.)
        blend = np.clip((np.rad2deg(maximum_filter1d(size,window))-.08)/.22,0.,1.)
        blend[maximum_filter1d(spin,window)>np.deg2rad(120.)] = 0.
        turn *= (blend*np.minimum(1.,np.deg2rad(.65)/np.maximum(size,1.e-9)))[:,None]
        corrections[role] = Rotation.from_rotvec(turn).as_euler('xyz',degrees=True)

    keys = {} if arms is None else dict(arms['keys'])
    changed = np.zeros(n,bool)
    for role,values in corrections.items():
        values[hold] = 0.
        values = np.round(values,4)
        track = _curve(values)
        if track:
            keys[role] = track
            changed |= (values!=0.).any(1)
    if not changed.any():
        return None
    layer = dict(name='Pulse',mute=False,weight=1.,keys=keys)
    proposed = dict(profile,layers=[layer])
    if len(json.dumps(dict(profile=proposed),ensure_ascii=False,indent=2).encode())+128>7*1024**2:
        return None
    return layer,changed


def body_gain(base,trial,before,after):
    """Accept only a measurable net improvement in the fully solved animation."""
    from .motion_audit import _jitter

    def rms(values):
        return float(np.sqrt(np.mean(values**2)))

    trunk = [INDEX[k] for k in ('Hips','Spine','Spine1','Spine2','Neck','Head')]
    head = [INDEX['Neck'],INDEX['Head']]
    before_mm,after_mm = [_jitter(s.positions)*1000. for s in (base,trial)]
    a,b = rms(before_mm[:,trunk]),rms(after_mm[:,trunk])
    u,v = [rms(np.rad2deg(_jitter(s.axes[:,head])/np.sqrt(2.))) for s in (base,trial)]
    before['metrics'].update(body_mm=a,head_deg=u)
    after['metrics'].update(body_mm=b,head_deg=v)
    gain = max((a-b)/max(.2,a),(u-v)/max(.12,u))
    if (gain<.05 or b>a+.005 or v>u+.005 or rms(after_mm)>rms(before_mm)+.002
            or np.any(after['risk']>np.maximum(1.,before['risk']+.12))):
        return gain,'smooth'
    if np.any(trial.errors>base.errors+.25) or np.any(base.targets!=trial.targets):
        return gain,'contact'
    shift = _norm(trial.positions-base.positions)
    if shift.max()>.003 or shift[base.protected.any(1)].max(initial=0.)>.00001:
        return gain,'pose'
    for j,side in enumerate(SIDES):
        feet = [INDEX[side+'Foot'],INDEX[side+'ToeBase']]
        if np.any(shift[base.contact[:,j]][:,feet]>.00025):
            return gain,'contact'
        if rms(after_mm[:,feet])>rms(before_mm[:,feet])+.003:
            return gain,'contact'
        if rms(after_mm[:,HANDS[j]])>rms(before_mm[:,HANDS[j]])+.01:
            return gain,'noise'
    return gain,None

