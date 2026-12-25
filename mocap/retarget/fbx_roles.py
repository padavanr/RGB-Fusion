"""Conservative Unreal FBX role recognition at import time, not during solving."""
import re

from .easy import FINGERS, clean, suggest, validate
from .mapping import body_mapping


_SPINE = ('Spine', 'Spine1', 'Spine2')
_UE_LIMBS = {'UpLeg':'thigh', 'Leg':'calf', 'Foot':'foot', 'ToeBase':'ball',
             'Shoulder':'clavicle', 'Arm':'upperarm', 'ForeArm':'lowerarm', 'Hand':'hand'}
_UE_SIGNATURE = {'pelvis','claviclel','clavicler','thighl','thighr','upperarml','upperarmr'}
# Strong stock CC Base spine/limb signature. Actual role completeness and
# ancestry still must pass the same validator used by Easy mode.
_CC_SIGNATURE = {'ccbasehip','ccbasewaist','ccbasespine01','ccbasespine02',
                 'ccbasenecktwist01','ccbasehead','ccbaselthigh','ccbaserthigh',
                 'ccbaselclavicle','ccbaserclavicle'}



def _index(parents):
    groups = {}
    for name in parents:
        groups.setdefault(clean(name), []).append(name)
    return groups


def _ue_roles(parents, groups, profile):
    # Use the established interactive suggestions for nonstandard roles. When an
    # Epic name is present, accept exactly one candidate, never a lookalike or
    # a duplicate from another namespace. Original names remain the FBX keys.
    roles = suggest(parents, profile)

    def bind(role, key):
        names = groups.get(key, ())
        if names:
            roles.pop(role, None)
            if len(names) == 1:
                roles[role] = names[0]

    bind('Hips', 'pelvis')
    bind('Head', 'head')
    bind('Neck', 'neck01' if 'neck01' in groups else 'neck1')
    for side, lr in (('Left','l'),('Right','r')):
        for role, stem in _UE_LIMBS.items():
            bind(side + role, stem + lr)
        for digit in ('Thumb','Index','Middle','Ring','Pinky'):
            segments = [side + 'Hand' + digit + str(i) for i in (1,2,3)]
            keys = [digit.lower() + f'{i:02}' + lr for i in range(4)]
            if any(k in groups for k in keys):
                # 00 (when present) and named metacarpals are NOT phalanx 1.
                for role in segments:
                    roles.pop(role, None)
                if all(len(groups.get(k, ())) <= 1 for k in keys[1:]):
                    for role, key in zip(segments, keys[1:]):
                        bind(role, key)

    for role in FINGERS:
        if role in roles and "metacarp" in clean(roles[role]):
            roles.pop(role)

    for role in _SPINE:
        roles.pop(role, None)
    pelvis = roles.get('Hips')

    def path(anchor):
        bone = roles.get(anchor)
        seen, vertebrae = set(), []
        while bone and bone != pelvis:
            if bone in seen or bone not in parents:
                return ()
            seen.add(bone)
            if re.fullmatch(r'spine[0-9]+', clean(bone)):
                vertebrae.append(bone)
            bone = parents[bone]
        return tuple(reversed(vertebrae)) if pelvis and bone == pelvis else ()

    left = path('LeftShoulder')
    if (len(left) >= 3 and left == path('RightShoulder') == path('Neck')
            and len({clean(n) for n in left}) == len(left)):
        for role, bone in zip(_SPINE, (left[0], left[(len(left)-1)//2], left[-1])):
            roles[role] = bone
    return roles


def suggest_fbx(parents, profile='auto'):
    """Only called by the import dialog. Existing takes and their solve are unchanged."""
    groups = _index(parents)
    if (profile in ('auto', 'ue4', 'ue5') and _UE_SIGNATURE <= groups.keys()
            and not (profile == 'auto' and ('ccbasehip' in groups or 'hips' in groups))):
        return _ue_roles(parents, groups, profile)
    return suggest(parents, profile)


def direct_fbx_mapping(parents, semantic):
    """Honor direct Mixamo first, then an exact stock CC or Epic hierarchy."""
    try:
        return body_mapping('mixamo', parents, semantic, parents=parents)
    except ValueError as legacy_error:
        groups = _index(parents)
        if _CC_SIGNATURE <= groups.keys():
            # Reuse actual CC Base file roles; no sidecar or fuzzy name
            # guesses for body mapping. Duplicate/missing required roles or
            # wrong ancestry are a hard error, not a fallback to an unrelated rig.
            roles = suggest(parents, 'cc')
            body = validate(parents, roles)
            semantic['easy_fingers'] = {role: roles[role] for role in FINGERS if role in roles}
            return body
        if not _UE_SIGNATURE <= groups.keys():
            raise ValueError(f'{legacy_error} For custom Unreal/FBX rigs use File > Easy Mode '
                             '(Файл > Сопоставить кости персонажа FBX).') from None
    roles = _ue_roles(parents, groups, 'auto')
    if not all(s in roles for s in _SPINE):
        raise ValueError('Unreal FBX needs three distinct spine bones on the shared '
                         'pelvis-to-clavicles and neck chain. Check duplicate names '
                         'or use manual FBX bone mapping. Для автораспознавания нужны '
                         'три разные кости позвоночника на общей цепи от таза к обеим '
                         'ключицам и шее. Проверьте иерархию и дубликаты имён.')
    body = validate(parents, roles)
    semantic['easy_fingers'] = {role: roles[role] for role in FINGERS if role in roles}
    return body
