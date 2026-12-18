"""Fit a palm socket to the local cross sections of an imported prop."""
from functools import lru_cache

import numpy as np

from . import prop_mesh
from .full_body_ik import _swing, _turn


def _split(segments, dim):
    lo, hi = segments[:, :, dim].min(1), segments[:, :, dim].max(1)
    order = np.argsort(lo)
    gaps = lo[order[1:]] > np.maximum.accumulate(hi[order])[:-1]+.0015
    for group in np.split(order, np.flatnonzero(gaps)+1):
        if len(group) >= 3:
            yield segments[group]


def _sections(triangles, height):
    """Split a horizontal slice at air gaps, even on disconnected FBX parts."""
    starts = triangles.reshape(-1, 3)
    ends = np.roll(triangles, -1, axis=1).reshape(-1, 3)
    hit = (starts[:, 1] < height) != (ends[:, 1] < height)
    a, b = starts[hit], ends[hit]
    if not len(a):
        return
    points = a + (b-a)*((height-a[:, 1])/(b[:, 1]-a[:, 1]))[:, None]
    segments = points[:, (0, 2)].reshape(-1, 2, 2)
    for layer in _split(segments, 1):
        for component in _split(layer, 0):
            p = component.reshape(-1, 2)
            lower, upper = p.min(0), p.max(0)
            span = upper-lower
            if span.min() < .009 or span.max() > .084 or span.max() > 2.25*span.min():
                continue
            yield (upper+lower)*.5, span, p


def _tracks(triangles, bounds=None):
    """Follow compact sections along a shaft, independent of vertex density."""
    y = triangles[:, :, 1]
    lo, hi = y.min(1), y.max(1)
    start, stop = bounds if bounds is not None else (lo.min(), hi.max())
    step = max(.005, (stop-start)/160)
    active = []
    for height in np.arange(start+step*.5, stop, step):
        following = []
        section = triangles[(lo < height) & (hi >= height)]
        for center, span, points in _sections(section, height):
            # Unrelated fittings may share a plane but not a centreline.
            best, distance = None, step*1.35+.002
            for i, track in enumerate(active):
                last = track[-1]
                error = np.linalg.norm(last[1]-center)
                if error < distance and np.max(np.abs(span-last[2])) < .019:
                    best, distance = i, error
            track = active.pop(best) if best is not None else []
            track.append((height, center, span, points))
            following.append(track)
        for track in active:
            if len(track) >= 3 and track[-1][0]-track[0][0]+step >= .042:
                yield track
        active = following
    for track in active:
        if len(track) >= 3 and track[-1][0]-track[0][0]+step >= .042:
            yield track


def _measure(track, swap):
    h = np.array([s[0] for s in track])
    coords = np.array([s[1] for s in track])
    offset = h-h.mean()
    slope = (offset @ coords)/(offset @ offset)
    x, z = np.median(coords-offset[:, None]*slope, axis=0)
    center = np.array([x, h.mean(), z])
    axis = np.array([slope[0], 1., slope[1]])
    norm = np.linalg.norm(axis)
    axis /= norm
    # Cauchy's mean width gives perimeter / pi. Project the outlines onto
    # the normal plane first so a tilted handle does not inflate the grip.
    angle = np.arange(24)*(np.pi/24.)
    directions = _swing(np.eye(3)[1], axis)[[0, 2], :][:, [0, 2]]
    directions = directions @ np.stack((np.cos(angle), np.sin(angle)))
    widths = np.array([np.ptp(s[3] @ directions, axis=0) for s in track])
    return center[swap], axis[swap], offset*norm, widths


@lru_cache(maxsize=4)
def _handles(kind, length, spacing, diameter, custom):
    # Analyse once in the static model frame. Moving the prop or twisting
    # either hand must not rebuild sections or mutate the saved profile.
    model = dict(kind=kind, length_cm=length, spacing_cm=spacing, diameter_mm=diameter)
    if custom:
        model['custom'] = dict(zip(('version','vertices','triangles','data'), custom))
    from . import magazine
    # A sloped floor plate can look like a short horizontal handhold in
    # cross-section. It must not be a support target, even before a reload
    # is requested or when that magazine has already left the object.
    vertices, faces, _ = prop_mesh.geometry(model)
    triangles = vertices.astype(float)[faces]
    limits = front_edge = None
    if kind == 'rifle' and custom:
        split = magazine._split(vertices, faces, False)
        if split is not None:
            # Retain the original sampling grid for unchanged grip axes.
            limits = (triangles.min((0, 1)), triangles.max((0, 1)))
            removed = triangles[split[0]].reshape(-1,3)
            # Only the upper part of a curved magazine can obstruct the
            # palm on the forward rail. The foot may extend far beyond it.
            neck = removed[:,1]>=removed[:,1].max()-.045
            front_edge = removed[neck,2].max()
            triangles = triangles[~split[0]]
    result = []
    for swap in ([[0, 1, 2], [0, 2, 1]] if kind == 'rifle' else [[0, 1, 2]]):
        bounds = None if limits is None else (limits[0][swap[1]], limits[1][swap[1]])
        for track in _tracks(triangles[:, :, swap], bounds):
            result.append(_measure(track, swap))
    return result, front_edge


def snap(prop, j, lead, nominal, *, manual=False):
    """Fit a prop-local socket (including placement). Return matrix and diameter in mm.

    Start hand edits at the automatic result. In manual mode use only nearby
    geometry, preserving movement along the handle and roll around its axis.
    """
    kind = prop['kind']
    diameter = prop['diameter_mm']
    if kind == 'pistol' and j != lead:
        return np.array(nominal, dtype=float, copy=True), min(70., diameter+35.)
    custom = prop.get('custom')
    key = tuple(custom[k] for k in ('version','vertices','triangles','data')) if custom else None
    model = kind, prop['length_cm'], prop['spacing_cm'], diameter, key
    placement = prop_mesh.placement_key(prop['placement']) if 'placement' in prop else None
    m, size = _fit(model, placement, j, lead, tuple(np.asarray(nominal).ravel()), manual)
    return m.copy(), size


@lru_cache(maxsize=24)
def _fit(model, placement, j, lead, nominal, manual):
    kind, _, _, diameter, _ = model
    front = j != lead and kind == 'rifle'
    m = np.array(nominal, dtype=float).reshape(4, 4)
    scale, rotation, shift = 1., np.eye(3), np.zeros(3)
    if placement:
        from .prop_motion import _rotation
        scale, angles, translation = placement
        rotation, shift = _rotation(angles), np.array(translation)*.01
    local = rotation.T @ (m[:3, 3]-shift)/scale
    best, choice = np.inf, None
    handles, front_edge = _handles(*model)
    if front and not manual and front_edge is not None:
        # A guessed spacing may be shorter than the magazine well.
        local[2] = max(local[2], front_edge+.050/scale)
    for center, axis, distance, widths in handles:
        vertical = abs(axis[1]) > .72
        if not front and not vertical:
            continue
        length = np.ptp(distance)
        if manual:
            lower = upper = 0.
        elif vertical and kind in ('pistol', 'rifle'):
            # Leave room for the thumb and index finger under the receiver.
            lower = min(.024/scale, .22*length)
            upper = min(.050/scale, .75*length)
        else:
            lower = upper = min(.036/scale, length*.40)
        t = np.clip((local-center) @ axis, distance[0]+lower, distance[-1]-upper)
        point = center + t*axis
        error = np.linalg.norm(point-local)
        if error > (.042/scale if manual else .133 if front else .09):
            continue
        section = np.median(widths[np.abs(distance-t) <= .021], axis=0)
        size = section.mean()
        if not .010 <= size <= .076 or section.min() < .008:
            continue
        ratio = section.max()/section.min()
        # A long, slab-like magazine does not provide a wrap-around handle.
        if ratio > 2.25 or (vertical and front and size > .050 and ratio > 1.55):
            continue
        score = error+.03*(ratio-1.)+.5*abs(size-.036)
        if front and not vertical and not manual:
            score += .115
        if manual:
            score += .035*(1.-abs(m[:3, 1] @ (rotation @ axis)))
        if score < best:
            best, choice = score, (point, axis, size, vertical, error)
    if choice is not None:
        point, axis, size, vertical, error = choice
        axis = rotation @ axis
        if m[:3, 1] @ axis < -.5:
            axis = -axis
        if front and vertical and not manual:
            # The stock horizontal grip places the palm under the barrel.
            # A vertical handle needs the knuckles facing forward instead.
            horizontal = 1.-np.clip((abs(m[:3, 1] @ axis)-.1)/.7, 0., 1.)
            m[:3, :3] = m[:3, :3] @ _turn(np.array([0., (.5-j)*np.pi*horizontal, 0.]))
        weight = 1.
        if manual:
            t = np.clip((.042-error*scale)/.022, 0., 1.)
            weight = t*t*(3.-2.*t)
        aim = (1.-weight)*m[:3, 1]+weight*axis
        m[:3, :3] = _swing(m[:3, 1], aim) @ m[:3, :3]
        m[:3, 3] += weight*(shift+scale*(rotation @ point)-m[:3, 3])
        diameter = float(diameter+weight*(np.clip(size*scale*1000., 12., 70.)-diameter))
    return m, diameter
