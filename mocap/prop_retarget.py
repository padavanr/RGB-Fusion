"""Optional recognition during a fresh RGB Fusion character bake.

The editor remains free to analyse any take on demand. Automatic insertion
requires independent visual confirmation of the class and the actor's grip.
"""
import json
from pathlib import Path
import time


class _Skip(InterruptedError):
    """Stop only optional recognition, including a running detector child."""


def _strong(rows, frames):
    # candidates() already checked hand proximity, arm direction, both
    # edges and temporal support. Require several distinct, clear views.
    strong = [row for row in rows if row[2]>=.78]
    if len(strong)<3 or max(row[2] for row in strong)<.85:
        return []
    ids = {row[0] for row in strong}
    if (len(ids)<3 or max(ids)-min(ids)<.10*frames or
            len({row[1] for row in strong})!=1):
        return []
    return strong


def _confirmed(prop, rows):
    """A matching label on another actor or a distant object is insufficient."""
    import numpy as np
    if not prop or prop['kind']!=rows[0][1] or prop['motion']!='video':
        return False
    track = prop['track']
    if (len(track['marks'])<2 or track.get('automatic')!=[m[0] for m in track['marks']]):
        return False
    samples = track['samples']
    if sum(s[4]>.18 for s in samples)<.25*len(samples):
        return False
    matches = 0
    for i,_,_,axis in rows:
        s = samples[i]
        if s[4]<=.18:
            continue
        a,b = np.asarray(axis).reshape(2,2)*track['size']
        x,y = np.asarray(s[:4]).reshape(2,2)*track['size']
        u,v = b-a,y-x
        first,second = np.linalg.norm(u),np.linalg.norm(v)
        if min(first,second)<6. or not .42<first/second<2.1:
            continue
        # The silhouette may include a grip or stock omitted by the stripe.
        # Allow more error along the item than perpendicular to it.
        scale = max(first,second)
        across = abs((x-a) @ [-u[1],u[0]])/first
        if (u@v>.92*first*second and np.linalg.norm(x-a)<.45*scale and
                across<max(7.,.16*scale)):
            matches += 1
    return matches>=max(2,.5*len(rows))


def automatic(project, take, receipt, anchors, profile, report, *, cancel=None):
    """Return a new profile only on success. Never modify inputs or old layers."""
    started = time.monotonic()
    stage = previous = None
    changed = started

    def result(reason, value=profile, **info):
        return value,dict(applied=value is not profile,reason=reason,
                          seconds=round(time.monotonic()-started,4),**info)

    def update(key, done, total):
        nonlocal stage, previous, changed
        if cancel is not None and cancel():
            raise InterruptedError('Character processing cancelled.')
        now = time.monotonic()
        # The ordinary manual analysis can continue with an OpenCV-only
        # result. For unattended use this is neither sufficient nor needed.
        if key=='shape':
            raise _Skip('unconfirmed')
        if (key=='screen' and now-started>5.) or now-started>120. or now-changed>50.:
            raise _Skip('timeout')
        step = 10*done//total if total else 0
        if key!=stage or step!=previous:
            stage,previous,changed = key,step,now
            if key!='screen':
                label = {'detect':'Verifying prop','track':'Tracking prop','grip':'Fitting grip'}[key]
                report(label+(f' {step*10}%' if total else ''))

    if (take.get('layers') is not None or take.get('prior_take') or take.get('rod')
            or receipt.get('rod') or profile.get('prop') or profile.get('prop_removed')
            or profile.get('contacts',{}).get('edits')
            or any(not l['name'].startswith('Pulse Auto') for l in profile['layers'])):
        return result('existing')
    project = Path(project)
    n,fps = receipt['frames'],receipt['fps']
    if n<12 or not all((project/name).is_file() for name in ('input.mp4','rgb_fusion.npz')):
        return result('unavailable')
    try:
        from .prop_candidates import candidates
        update('screen',0,0)
        rows = _strong(candidates(project,n,lambda d,t:update('screen',d,t),quick=True),n)
        if not rows:
            from .prop_probe import probe,sustained,confirmed
            cues = probe(project,n,lambda d,t:update('screen',d,t))
            if not sustained(cues,n):
                return result('no_evidence')
        from .prop_auto import analyse
        prop,method = analyse(project,n,fps,update)
        if method!='SAM 3.1' or not (_confirmed(prop,rows) if rows else confirmed(prop,cues)):
            return result('unconfirmed')
        from .retarget import animation_layers as layers
        proposed = dict(profile,prop=prop)
        layers.validate(proposed,n,anchors['roles'])
        if len(json.dumps(proposed,ensure_ascii=False,indent=2).encode())>7*1024**2:
            return result('size')
        return result('confirmed',proposed,kind=prop['kind'],method=method)
    except _Skip as stop:
        return result(str(stop))
    except InterruptedError:
        raise
    except Exception as error:
        # The character and its contacts are already complete. An optional
        # device, bad mask or missing codec must not discard that bake.
        report(f'Prop check unavailable ({type(error).__name__})')
        return result('unavailable')
