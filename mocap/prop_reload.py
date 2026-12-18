"""Confirm the exchange of a detachable part in a side view of a tracked prop."""
from pathlib import Path

import numpy as np

from .prop_autogrip import _norm, _palms, _scale, landmarks


# Stabilise a small crop in projected prop lengths. Its X axis goes from rear
# to front, including in a mirrored shot, and Y always points down the image.
_U = 280


def events(project,prop,fps):
    """Infer a discard, an exchange and the final set-down independently."""
    from .prop_setdown import setdown
    from .prop_eject import detect as discard
    from .retarget import magazine
    if 'drop_frame' not in prop:
        descent = {}
        last = setdown(project,prop,fps,descent=descent)
        if last is not None:
            prop = dict(prop,drop_frame=int(last),resting=True)
            if descent:
                prop['settle'] = descent
            prop.pop('edge_hold',None)
    if not magazine.available(prop):
        return prop
    event = detect(project,prop,fps) if len(prop['keys'])>=3 else None
    if not event:
        last = discard(project,prop,fps)
        if last is None:
            return prop
        event = dict(drop=int(last))
    proposal = dict(prop,reload=event)
    try:
        magazine.validate(proposal,len(prop['track']['samples']))
    except ValueError:
        # A manually chosen grip can occupy the hand needed for reloading.
        return prop
    return proposal


def _window(cap, size, lines, palms, first, last):
    import cv2
    span = lines[:,1]-lines[:,0]
    normal = span[:,::-1]*[-1.,1.]*np.sign(span[:,:1])
    length = _norm(span)
    if (not np.isfinite(lines).all() or length.min()<110. or np.any(abs(span[:,0])<.6*length)
            or np.min(np.sum(span[1:]*span[:-1],axis=1)/(length[1:]*length[:-1]))<.93):
        return None
    local = np.stack((span,normal),axis=2)/_U
    origin = lines[:,0]+.10*span
    xy = np.linalg.solve(local,(palms-origin[:,None]).transpose(0,2,1)).transpose(0,2,1)
    if not cap.set(cv2.CAP_PROP_POS_FRAMES,first):
        return None
    tiles = []
    for i in range(last-first):
        ok,bgr = cap.read()
        if not ok or tuple(bgr.shape[:2])!=tuple(size[::-1]):
            return None
        image = cv2.warpAffine(bgr,np.column_stack((local[i],origin[i])),
                               (round(.8*_U),round(.88*_U)),flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR)
        tiles.append(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY))
    return np.asarray(tiles),xy


def _loose(mask, leave, back, fps):
    """Find a detached narrow shape below the held prop, after clearing the hands."""
    import cv2
    for frame in range(max(0,leave-round(.10*fps)),min(leave+round(.45*fps),back)):
        fg = cv2.morphologyEx(mask[frame],cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        for contour in cv2.findContours(fg,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]:
            (x,y),dims,_ = cv2.minAreaRect(contour)
            w,h = sorted(dims)
            if (.22*_U<x<.62*_U and .36*_U<y<.74*_U and .04*_U<w<.155*_U
                    and .13*_U<h<.40*_U and 1.65*w<h<5.*w
                    and cv2.contourArea(contour)>.70*w*h
                    and np.ptp(contour[:,0,1])>.72*h
                    and contour[:,0,1].max()<mask.shape[1]-1):
                yield frame,round(x),y,w


def _edges(mask,x,w):
    """Near and far edges along a narrow strip through the detached piece."""
    r = max(3,round(w*.2))
    filled = mask[:,:,x-r:x+r+1].mean(axis=2)>.5
    edges = np.full((len(mask),2),np.nan)
    for i,line in enumerate(filled):
        runs = np.flatnonzero(np.diff(np.r_[False,line,False])).reshape(-1,2)
        runs = runs[((runs[:,1]-runs[:,0])>.05*_U)&(runs[:,0]<.56*_U)]
        if len(runs):
            edges[i] = runs[np.argmax(runs[:,1]-runs[:,0])]
    return edges


def _events(mask, leave, back, fps, palms, scores, opened, hand):
    gap = back-leave
    dwell = max(2,round(.1*fps))
    xy = palms[:,hand]
    valid = scores[:,hand]>.3
    for loose,x,y,w in _loose(mask,leave,back,fps):
        if np.min(scores[loose])<.3 or _norm(palms[loose]-[x,y]).min()<.17*_U:
            continue
        edges = _edges(mask,x,w)
        top,bottom = edges.T
        before = np.median(edges[:dwell],axis=0)
        after = np.median(edges[back:back+dwell],axis=0)
        if (not np.isfinite([before,after]).all() or abs(before-after).max()>.055*_U
                or min(before[1]-before[0],after[1]-after[0])<.08*_U
                or np.max(abs(bottom[:dwell]-before[1]))>.02*_U):
            continue
        moved = np.flatnonzero(bottom[:loose+1]>before[1]+.009*_U)
        if not len(moved):
            continue
        drop = int(moved[0])-1
        fall = bottom[drop:loose+1]
        if (drop<dwell-1 or not np.isfinite(fall).all() or fall[-1]-fall[0]<.16*_U
                or np.count_nonzero(np.diff(fall)>.008*_U)<3
                or np.min(np.diff(fall))<-.025*_U or np.max(np.diff(fall))>.20*_U
                or top[loose]<before[1]+.025*_U):
            continue

        # The old part must clear the seat. A fresh piece approaches from
        # below in the off hand, then stops at the original silhouette.
        lower = leave+round(.4*gap)
        empty = ~np.isfinite(bottom[loose+1:lower])
        if empty.sum()<dwell:
            continue
        contact = np.flatnonzero(top[lower:back]<=after[0]+.015*_U)+lower
        if not len(contact):
            continue
        insert = int(contact[0])-1
        approach = top[max(lower,insert-round(.35*fps)):insert+2]
        approach = approach[np.isfinite(approach)]
        if len(approach)<3 or approach[0]-approach[-1]<.075*_U:
            continue
        seat = next((i for i in range(insert+2,back)
                     if np.max(abs(bottom[i:i+dwell]-after[1]))<.025*_U
                     and np.ptp(bottom[i:i+dwell])<.014*_U),None)
        if (seat is None or seat-insert>.45*fps
                or not np.isfinite(bottom[insert:seat]).all()
                or np.max(bottom[insert:seat])-after[1]<.025*_U):
            continue
        close = valid & (abs(xy[:,0]-x)<.13*_U)
        if not close[insert:seat+1].all() or not (xy[insert,1]-xy[seat,1]>.08*_U):
            continue
        if np.count_nonzero(close[seat:back]&~opened[seat:back])<dwell:
            continue
        away = valid[seat:]&(opened[seat:]|(xy[seat:,0]>x+.1*_U))
        away = np.flatnonzero(np.convolve(away.astype(int),np.ones(dwell),'valid')==dwell)
        if (not len(away) or not valid[back:back+dwell].all()
                or np.median(xy[back:back+dwell,0])-x<.12*_U):
            continue
        release = seat+int(away[0])-1
        if release<seat or release>=back or release-seat>.75*fps:
            continue
        # Initially the palm is often hidden behind the body. Allow a short
        # lead-in from first visible movement for the concealed pickup.
        zone = mask[:,round(.30*_U):round(.65*_U),max(0,x-round(.25*_U)):x+round(.09*_U)]
        area = zone.sum((1,2))
        arrival = np.flatnonzero(area[lower:insert]>.004*_U**2)+lower
        if not len(arrival):
            continue
        first = int(arrival[0])
        carry = xy[first:insert]
        observed = valid[first:insert] & (carry[:,1]>.28*_U)
        if (len(carry)<dwell or observed.sum()<dwell or
                np.max(carry[observed,1])-xy[insert,1]<.09*_U):
            continue
        pickup = first-max(1,round(.06*fps))
        if not drop<loose<pickup<insert<seat<=release:
            continue
        return drop,pickup,insert,seat,release
    return None


def detect(project,prop,fps):
    """Zero-based animation events, or None without a complete visible exchange.

    Drop and release denote the last attached frame. Pickup is an estimate
    when the moving hand first emerges from behind the actor.
    """
    if (project is None or prop.get('kind')!='rifle' or prop.get('motion')!='video'
            or not prop.get('track') or not prop.get('keys') or not 12.<=fps<=120.):
        return None
    from .prop_support import support_keys
    keys = support_keys(project,prop,fps)
    if len(keys)<3:
        return None
    track = prop['track']
    size = track['size']
    rows = np.asarray(track['samples'],float)
    body,hands = landmarks(project,size,len(rows))
    scale = _scale(body,hands,len(rows))
    if scale is None:
        return None
    palms,score,opened = _palms(body,hands,scale,size)
    lines = rows[:,:4].reshape(-1,2,2)*size
    import cv2
    cap = cv2.VideoCapture(str(Path(project)/'input.mp4'))
    try:
        if (not cap.isOpened() or round(cap.get(cv2.CAP_PROP_FRAME_COUNT))!=len(rows)
                or abs(cap.get(cv2.CAP_PROP_FPS)-fps)>.05):
            return None
        for (start,pair),(leave,lead),(back,again) in zip(keys,keys[1:],keys[2:]):
            if (pair!='both_'+lead or again!=pair or not .55*fps<=back-leave<=3.*fps
                    or leave-start<.25*fps or back>=prop.get('drop_frame',len(rows))):
                continue
            hand = int(lead=='left')
            first = max(start,leave-round(.50*fps))
            last = min(len(rows),back+round(.25*fps))
            sl = slice(first,last)
            if (last-back<.10*fps or np.min(rows[sl,4])<.3
                    or np.mean(score[sl,1-hand]>.3)<.8):
                continue
            window = _window(cap,size,lines[sl],palms[sl],first,last)
            if window is None:
                continue
            tiles,xy = window
            a = leave-first
            gap = back-leave
            empty = tiles[a+round(.27*gap):a+round(.44*gap)]
            reference = np.median(empty[::max(1,len(empty)//5)],axis=0).astype(np.uint8)
            mask = np.asarray([cv2.absdiff(im,reference)>42 for im in tiles],np.uint8)
            event = _events(mask,a,back-first,fps,xy,score[sl],opened[sl,hand],hand)
            if event is not None:
                return dict(hand=hand,**dict(zip(('drop','pickup','insert','seat','release'),
                                                 (int(first+i) for i in event))))
    except cv2.error:
        return None
    finally:
        cap.release()
    return None
