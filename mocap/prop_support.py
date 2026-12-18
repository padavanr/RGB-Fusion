"""Refine a sustained automatic two-hand grip using observed hand departures."""

import numpy as np

from .prop_autogrip import _norm, _palms, _scale, landmarks


def support_keys(project, prop, fps):
    """Return a fresh hand timeline only for a confirmed support-hand release."""
    keys = prop['keys']
    if (project is None or prop.get('kind')!='rifle' or prop.get('motion')!='video' or not prop.get('track')
            or keys not in ([[0,'both_left']], [[0,'both_right']]) or not 1.<=fps<=240.):
        return keys
    track = prop['track']
    size = track['size']
    rows = np.asarray(track['samples'],dtype=float)
    n = len(rows)
    dwell = max(3,round(.13*fps))
    if n<2*dwell:
        return keys
    body,hands = landmarks(project,size,n)
    scale = _scale(body,hands,n)
    if scale is None:
        return keys

    pair = keys[0][1]
    lead = int(pair=='both_right')
    support = 1-lead
    palms,score,opened = _palms(body,hands,scale,size)
    ends = rows[:,:4].reshape(-1,2,2)*size
    axis = ends[:,1]-ends[:,0]
    span = _norm(axis)
    forward = axis/np.maximum(span,1.)[:,None]
    offset = (palms-ends[:,:1])/scale[:,None,None]
    along = np.sum(offset*forward[:,None],axis=2)
    across = np.sum(offset*forward[:,None,::-1]*[1.,-1.],axis=2)
    length = span/scale
    # Foreshortening, occlusion or the whole item moving away from the lead
    # cannot establish that the other hand has released its grip.
    valid = ((rows[:,4]>.18) & (score.min(1)>.25) & (length>.40)
             & (along[:,lead]>-.06) & (along[:,lead]<.55*length)
             & (np.abs(across[:,lead])<.17))
    gap = along[:,support]-along[:,lead]
    side = np.abs(across[:,support])
    relative = np.abs(across[:,support]-across[:,lead])
    # A hand reaching in near the main grip is not yet back on the fore-end.
    spacing = .01*prop['spacing_cm']
    seated = (valid & (side<.15) & (relative<.13)
              & (gap>max(.14,.70*spacing)) & (gap<spacing+.18))
    away = valid & (side>.19) & (relative>.10)

    result = [[0,pair]]
    last_pair = None
    flags = seated.astype(int)-away.astype(int)
    start = 0
    for end in np.r_[np.flatnonzero(np.diff(flags))+1,n]:
        if end-start>=dwell:
            if flags[start]>0 and (~opened[start:end,support]).sum()>=max(2,dwell//2):
                last_pair = end
                if result[-1][1]!=pair:
                    result.append([int(start),pair])
            elif (flags[start]<0 and last_pair is not None
                  and start-last_pair<=round(.30*fps) and result[-1][1]==pair):
                # The palm can open slightly before it visibly clears the item.
                # Opening alone is never sufficient evidence of release.
                lo = max(result[-1][0]+1,start-round(.10*fps))
                early = np.flatnonzero(valid[lo:start] & opened[lo:start,support])
                when = int(lo+early[0]) if len(early) else int(start)
                result.append([when,pair.removeprefix('both_')])
        start = end
    return result if len(result)>1 else keys
