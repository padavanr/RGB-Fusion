"""Optional world-Y heights for existing Multi Level contacts (metres)."""
import math

KEY = 'support_heights'
LIMIT = 20.


def normalize(tracks, frames):
    if not isinstance(tracks, (list, tuple)) or len(tracks) != 2:
        raise ValueError('Expected left and right support height tracks.')
    result = []
    for track in tracks:
        if not isinstance(track, (list, tuple)) or len(track)>frames:
            raise ValueError('Invalid support height track.')
        rows = []
        for row in track:
            if not isinstance(row,(list,tuple)) or len(row)!=3:
                raise ValueError('Expected a support range and its world height.')
            a,b,y = row
            if (type(a) is not int or type(b) is not int or not 0<=a<b<=frames
                    or type(y) not in (int,float) or abs(y)>LIMIT or not math.isfinite(y)):
                raise ValueError('Support height requires a valid frame range and a value between -20 and 20 m.')
            rows.append((a,b,float(y)))
        rows.sort()
        merged = []
        for a,b,y in rows:
            if merged and a<merged[-1][1]:
                raise ValueError('Support height ranges overlap on one foot.')
            if merged and a==merged[-1][1] and y==merged[-1][2]:
                a,_,_=merged.pop()
            merged.append((a,b,y))
        result.append(merged)
    return result


def edit(tracks, frames, sides, first, end, height):
    tracks = normalize(tracks,frames)
    if not sides or not set(sides)<= {0,1} or type(first) is not int or type(end) is not int or not 0<=first<end<=frames:
        raise ValueError('Choose a valid support-height range.')
    for side in sides:
        rows=[]
        for a,b,y in tracks[side]:
            if a<first:rows.append((a,min(first,b),y))
            if b>end:rows.append((max(a,end),b,y))
        if height is not None:rows.append((first,end,height))
        tracks[side]=rows
    return normalize(tracks,frames)


def override_plan(plan, tracks):
    """Replace only the Y of existing anchors; do not activate any contact."""
    import numpy as np
    active, source_anchors, points, base_shift, floor, segments = plan
    tracks = normalize(tracks,len(active))
    mask = np.zeros_like(active)
    anchors = source_anchors.copy()
    out=[]
    from bisect import bisect_right
    starts = [[b for _,b,_ in t] for t in tracks]
    for segment in segments:
        foot,a,b=segment['foot'],segment['start'],segment['end']
        hits=[]
        for i in range(bisect_right(starts[foot],a),len(tracks[foot])):
            x,z,y=tracks[foot][i]
            if x>=b:break
            hits.append((max(a,x),min(b,z),y))
        if not hits:
            out.append(segment)
            continue
        def piece(s,e):
            out.append(dict({k:v for k,v in segment.items() if k!='handoff'},
                            start=s,end=e,anchor=anchors[s,foot].tolist(),
                            anchor_end=anchors[e-1,foot].tolist()))
        cursor=a
        for first,end,height in hits:
            if first>cursor:piece(cursor,first)
            mask[first:end,foot]=active[first:end,foot]
            anchors[first:end,foot,1]=np.where(active[first:end,foot],height,anchors[first:end,foot,1])
            piece(first,end)
            cursor=end
        if cursor<b:piece(cursor,b)
    # Vertical change is in world space. Keep the original root/leg geometry as
    # much as possible and let the existing IK keep the two exact support goals.
    # Average with the other planted foot, even if it stays on its old level.
    count = active.sum(1)
    lift = ((anchors[...,1]-source_anchors[...,1])*mask).sum(1)/np.maximum(count,1)
    shift=base_shift.copy()
    shift[:,1]+=lift
    return (active,anchors,points,shift,floor,out),mask,lift


def ease_root(shift, lift, active, fps):
    """Blend the manual lift over a short approach/release, without extra IK."""
    import numpy as np
    from .correction import intervals
    if not np.any(lift):return
    width=max(2,round(.23*fps))
    for a,b in intervals(~active.any(1)):
        left=lift[a-1] if a else 0.
        right=lift[b] if b<len(lift) else 0.
        n=b-a
        if n<=2*width:
            t=np.arange(1,n+1)/(n+1)
            shift[a:b,1]+=left+(right-left)*t*t*(3.-2.*t)
        else:
            t=np.arange(1,width+1)/(width+1)
            t=t*t*(3.-2.*t)
            shift[a:a+width,1]+=left*(1-t)
            shift[b-width:b,1]+=right*t
