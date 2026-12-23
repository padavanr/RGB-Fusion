"""Anatomical finger directions for Easy rigs with arbitrary FBX bone axes."""

import numpy as np


_DIGITS = ("Thumb", "Index", "Middle", "Ring", "Pinky")


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)


def _basis(direction, pole):
    forward = _unit(direction)
    second = _unit(np.cross(forward, pole))
    return np.stack((forward, second, np.cross(forward, second)), axis=-1)


def _palm(wrist, chains, sign):
    # A missing digit must not disable the entire hand. Prefer the actual
    # knuckles, then use a more distal point on a partially mapped digit.
    roots = [(i, chain[0][2]) for i, chain in enumerate(chains[1:], 1) if chain]
    if not roots:
        return None
    centre = [p for i, p in roots if i in (2, 3)]
    if len(centre) < 2:
        centre = [p for _, p in roots]
    fwd = _unit(np.mean(centre, axis=0) - wrist)
    if len(roots) >= 2:
        across = roots[0][1] - roots[-1][1]
    elif chains[0]:
        across = chains[0][0][2] - wrist
    else:
        return None
    inward = sign * _unit(np.cross(fwd, across))
    if np.linalg.norm(inward) < .99:
        return None
    radial = sign * _unit(np.cross(inward, fwd))
    return fwd, radial, inward


def _segment(chain, k, tails, tips, indices, A):
    _, name, p = chain[k]
    if k + 1 < len(chain):
        return chain[k + 1][2] - p
    previous = p - chain[k - 1][2] if k else None
    # The last phalanx has no next joint. A skinned tip survives rotated
    # local axes, whereas an exported FBX tail can point across the finger.
    if tips is not None and name in tips:
        delta = np.asarray(tips[name]) @ A - p
        if np.linalg.norm(delta) > 1e-7 and (previous is None or (
                .32 <= np.linalg.norm(delta) / max(np.linalg.norm(previous), 1e-8) <= 2.5
                and delta @ previous > 0)):
            return delta
    if tails is not None:
        delta = tails[indices[name]] @ A - p
        if previous is None or _unit(delta) @ _unit(previous) > .85:
            return delta
    return previous


def _thumb(curl, spread, axes, chain, index):
    fwd, radial, inward = axes
    sweep = np.zeros(len(curl)) if spread is None else np.broadcast_to(spread, len(curl))
    t = np.clip((curl[:, 0] - 18.) / 24., 0., 1.)
    offset = np.maximum(sweep, 28. * t * t * (3. - 2. * t))
    base = 28. + 10. * (1. - curl[:, 0] / 55.)
    # On a two-link thumb the first mapped joint may already be outside
    # the index knuckle. Do not spread an already abducted thumb farther.
    curved = curl[:, 0]
    folds = np.cumsum(curl, axis=1) - curl[:, :1]
    if index and len(chain) > 1:
        outside = (chain[0][2] - index[0][2]) @ radial
        length = np.linalg.norm(chain[1][2] - chain[0][2])
        excess = np.clip(outside / max(length, 1e-8), 0., 1.)
        amount = min(1., 2. * excess)
        # Undo the early spread from refine_grasp for the final inward sweep.
        # The thumb first lifts clear, then crosses the curling index finger.
        close = np.clip(sweep / 40., 0., 1.)
        closed = amount * close
        phase = 1. - np.cbrt(1. - close)
        base -= 22. * excess * close + 19. * amount * phase**1.5
        offset = offset * (1. - amount)
        curved = curved + 32. * closed
        folds = folds * (1. - .56 * closed[:, None])
    opposition = np.radians(curved[:, None])
    down = fwd * np.cos(opposition) + inward * np.sin(opposition)
    abduction = np.radians((base + offset)[:, None] - folds)
    return down[:, None, :] * np.cos(abduction[..., None]) + radial * np.sin(abduction[..., None])


def _cc_index_relief(chains, side, curl, spread):
    """Keep the folded index tip clear of the thumb pad on short CC hands."""
    thumb, index = chains[:2]
    if spread is None or len(index) != 3 or len(thumb) != 3:
        return None
    from .easy import clean
    prefix = 'ccbase' + side[0].lower()
    for digit, chain in (('index', index), ('thumb', thumb)):
        if any(clean(name) != prefix + digit + str(j + 1) for j, name, _ in chain):
            return None

    def short_link(chain, start, full):
        first, second = np.linalg.norm(np.diff([p for _, _, p in chain], axis=0), axis=1)
        if min(first, second) < 1e-8:
            return 0.
        return np.clip((start - first / second) / (start - full), 0., 1.)

    # A short thumb metacarpal puts the pad in the path of a short proximal
    # index phalanx. Normal CC proportions and manual grasps stay untouched.
    amount = short_link(index, 1.35, 1.20) * short_link(thumb, 1., .80)
    if not amount:
        return None
    # Ramp over the final part of a confirmed grasp (full index curl 222°).
    close = np.clip((curl.sum(1) - 180.) / 42., 0., 1.)
    return 20. * amount * close**2 * (3. - 2. * close) * np.clip(np.asarray(spread) / 40., 0., 1.)


def _fingers(curl, digit, axes, narrow, index_relief=None):
    fwd, radial, inward = axes
    # At full flexion the knuckles still have thickness. Keep the four
    # fingers in adjacent bending planes instead of converging at the tips.
    flex = np.clip((curl.sum(1) - 160.) / 65., 0., 1.)
    relief = [0., 14., 22., 28., 30.][digit]
    bend = np.radians(np.cumsum(curl - (flex * relief)[:, None] * [.50, .25, .25], axis=1))
    if index_relief is not None:
        # Reduce only PIP flexion. Keep the knuckle, fan and distal joint angle.
        bend[:, 1:] -= np.radians(index_relief)[:, None]
    azimuth = np.radians([0., 8., 3., -3., -10.][digit])
    fan = azimuth * (1. - .75 * narrow * flex[:, None])
    fan = fan * (1. - np.clip(curl[:, :1] / 75., 0., 1.) * [0., .75, .9])
    planar = fwd * np.cos(bend[..., None]) + inward * np.sin(bend[..., None])
    return planar * np.cos(fan[..., None]) + radial * np.sin(fan[..., None])


def _rigid_surfaces(objects, mapping, A):
    """Read disconnected, singly weighted first phalanges. Leave soft skin alone."""
    names = {bone: {mapping.get(role[:-1] + str(j)) for j in (2, 3)}
             for role, bone in mapping.items() if role.endswith("1") and "Thumb" not in role}
    surfaces = {}
    rejected = set()
    for obj in objects:
        groups = {g.index: g.name for g in obj.vertex_groups
                  if g.name in names and g.name not in rejected}
        if not groups:
            continue
        distal = {g.index: {h.index for h in obj.vertex_groups if h.name in names[g.name]}
                  for g in obj.vertex_groups if g.index in groups}
        mesh = obj.data
        own = np.full(len(mesh.vertices), -1, dtype=int)
        for v in mesh.vertices:
            for g in v.groups:
                if g.group not in groups or g.weight <= 0.:
                    continue
                # Some FBX files include tiny residual weights on the two
                # distal links. Ignore those only within the same digit.
                if g.weight < .005 and sum(h.weight for h in v.groups
                                           if h.group in distal[g.group]) > .99:
                    continue
                if g.weight != 1. or any(h.group != g.group and h.weight > 0. for h in v.groups):
                    rejected.add(groups.pop(g.group))
                else:
                    own[v.index] = g.group
            if not groups:
                break
        if not groups or not np.any(own >= 0):
            continue
        mesh.calc_loop_triangles()
        faces = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", faces.ravel())
        matrix = np.asarray(obj.matrix_world)
        for group, name in groups.items():
            ids = np.flatnonzero(own == group)
            if not len(ids):
                continue
            mask = own[faces] == group
            # A triangle crossing the joint indicates a connected skin even
            # if the individual vertex weights are all exactly one.
            if name in surfaces or np.any(mask.any(1) != mask.all(1)):
                rejected.add(name)
                continue
            triangles = np.searchsorted(ids, faces[mask.all(1)])
            if not len(triangles):
                continue
            xyz = np.asarray([mesh.vertices[int(i)].co[:] for i in ids])
            points = (xyz @ matrix[:3, :3].T + matrix[:3, 3]) @ A
            if np.isfinite(points).all():
                surfaces[name] = points, triangles.tolist()
    return {k: v for k, v in surfaces.items() if k not in rejected}


def _roll_matrix(degrees):
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])


def _minimum_roll(angles, allowed):
    """Least squared constant roll along a chain of adjacent rigid fingers."""
    cost = angles**2
    parents = []
    for edge in allowed:
        through = np.where(edge, cost[:, None], np.inf)
        parents.append(through.argmin(0))
        cost = through.min(0) + angles**2
    if not np.isfinite(cost).any():
        return None
    path = [int(cost.argmin())]
    for pred in reversed(parents):
        path.append(pred[path[-1]])
    return angles[path[::-1]]


def _crossing(a, b, pairs):
    """Distinguish a cut from touching coplanar faces or a shared seam."""
    if not pairs:
        return False
    i, j = np.asarray(pairs).T
    left = a[0][np.asarray(a[1])[i]]
    right = b[0][np.asarray(b[1])[j]]

    def cuts(x, y):
        normal = _unit(np.cross(y[:, 1] - y[:, 0], y[:, 2] - y[:, 0]))
        distance = ((x - y[:, :1]) * normal[:, None]).sum(-1)
        return (distance.min(1) < -1e-7) & (distance.max(1) > 1e-7)

    return bool((cuts(left, right) & cuts(right, left)).any())


def _rigid_rolls(chains, axes, narrow, surfaces, bones):
    """Find one bind-space correction per solid shell, independent of the clip."""
    fingers = chains[1:]
    # The narrow-hand solver also changes lateral spacing as the hand
    # closes, so a calibration sampled only over flexion is unsafe there.
    if narrow > 0. or not surfaces:
        return {}
    if any(len(c) < 2 or c[0][0] != 0 or c[1][0] != 1 or c[0][1] not in surfaces
           for c in fingers):
        return {}
    # Do not rotate unrelated children or hidden helpers.
    for chain in fingers:
        if [b["name"] for b in bones if b["parent"] == chain[0][1]] != [chain[1][1]]:
            return {}
    from mathutils.bvhtree import BVHTree

    def tree(x, triangles):
        return BVHTree.FromPolygons(x.tolist(), triangles, all_triangles=True)

    links = [surfaces[c[0][1]] for c in fingers]
    rest = [tree(*link) for link in links]
    if not any(_crossing(links[i], links[i+1], rest[i].overlap(rest[i+1]))
               for i in range(len(links) - 1)):
        return {}

    # Sample the anatomical range, including neighbours slightly ahead
    # or behind each other. No changes are made for a single bad frame.
    bend = np.tile(np.linspace(0., 70., 8), 3)
    offset = np.repeat([0., 11., -11.], 8)
    radial = axes[1]
    shapes, source, goals, faces = [], [], [], []
    for i, chain in enumerate(fingers, 1):
        p, triangles = surfaces[chain[0][1]]
        origin = chain[0][2]
        basis = _basis(chain[1][2] - origin, radial)
        if abs(np.linalg.det(basis)) < .99:
            return {}
        source.append(basis)
        faces.append(triangles)
        shapes.append((p - origin) @ basis)
        q = np.zeros((len(bend), 3))
        q[:, 0] = np.clip(bend + (-1)**i * offset, 0., 70.)
        goals.append(_basis(_fingers(q, i, axes, narrow)[:, 0], radial))

    # A roll around the line between joint centres cannot move either
    # endpoint. Work in wrist space to avoid losing precision far from zero.
    angles = np.linspace(-30., 30., 25)
    rotations = np.array([_roll_matrix(a) for a in angles])
    allowed = np.ones((3, len(angles), len(angles)), dtype=bool)
    zero = len(angles) // 2
    for t in range(len(bend)):
        trees = []
        for i, c in enumerate(fingers):
            pts = shapes[i] @ (goals[i][t] @ rotations).transpose(0, 2, 1)
            pts += c[0][2] - fingers[0][0][2]
            trees.append([tree(p, faces[i]) for p in pts])
        for i, edge in enumerate(allowed):
            for a, b in zip(*np.nonzero(edge)):
                if trees[i][a].overlap(trees[i+1][b]):
                    edge[a, b] = False
            if not edge.any():
                return {}
    if allowed[:, zero, zero].all():
        return {}
    angles = _minimum_roll(angles, allowed)
    if angles is None:
        return {}
    return {c[0][1]: basis @ _roll_matrix(angle) @ basis.T
            for c, basis, angle in zip(fingers, source, angles) if angle != 0.}


def apply(rig, rest, indices, A, data, hand_angles, extra, thumb_spread=None,
          tails=None, tips=None, skin_objects=None, handle_grip=None, *, cc_relief=True):
    """Fill world-space rest deltas for mapped bones without touching wrists."""
    mapping = rig["semantic"]["easy_fingers"]
    surfaces = _rigid_surfaces(skin_objects, mapping, A) if skin_objects is not None else {}
    pads = None
    for side, hand, sign in (("Left", 20, 1), ("Right", 21, -1)):
        wrist = rest[indices[data["names"][hand]]] @ A
        chains = []
        for digit in _DIGITS:
            chain = []
            for joint in range(3):
                name = mapping.get(f"{side}Hand{digit}{joint+1}")
                if name in indices:
                    chain.append((joint, name, rest[indices[name]] @ A))
            chains.append(chain)
        axes = _palm(wrist, chains, sign)
        if axes is None:
            continue
        _, radial, inward = axes
        narrow = 0.
        if all(chains[1:]):
            width = (chains[1][0][2] - chains[4][0][2]) @ radial
            lengths = [np.linalg.norm(c[1][2] - c[0][2]) for c in chains[1:] if len(c) > 1]
            if lengths:
                narrow = float(np.clip((np.median(lengths) / max(1e-8, width) - .70) * 5., 0., 1.))
        rolls = _rigid_rolls(chains, axes, narrow, surfaces, rig.get("bones", ()))
        spread = None if thumb_spread is None else thumb_spread[hand - 20]
        grip = None
        if handle_grip is not None:
            from .fusion_handle import fit_handle, grip_for_hand
            grip = grip_for_hand(handle_grip, wrist, chains, sign, len(hand_angles))
            if grip is not None and pads is None:
                from .finger_fit import samples
                pads = samples(skin_objects or (), A, mapping, indices)
        for fi, chain in enumerate(chains):
            if not chain:
                continue
            curl = hand_angles[:, hand - 20, fi]
            if fi:
                relief = _cc_index_relief(chains, side, curl, spread) if cc_relief and fi == 1 else None
                goal = _fingers(curl, fi, axes, narrow, relief)
            else:
                goal = _thumb(curl, spread, axes, chain, chains[1])
            segments = [_segment(chain, k, tails, tips, indices, A) for k in range(len(chain))]
            if grip is not None:
                fit_handle(goal, fi, chain, segments, axes, grip, pads.get(side+"Hand"+_DIGITS[fi]),
                           rolls, handle_grip.get('fps'))
            pole = radial if fi else inward
            for k, (joint, name, _) in enumerate(chain):
                vec = segments[k]
                if vec is None or not np.isfinite(vec).all() or np.linalg.norm(vec) < 1e-8:
                    continue
                source = _basis(vec, pole)
                if abs(np.linalg.det(source)) < .99:
                    continue
                delta = _basis(goal[:, joint], pole) @ source.T
                if name in rolls:
                    delta = delta @ rolls[name]
                extra[name] = data["world"][:, hand] @ delta
