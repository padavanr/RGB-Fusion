"""Humanoid FBX roles. Never rename imported bones or guess between duplicate matches."""
import re
from .mapping import NAMES, PARENTS, VRM, body_trajectory_root

FINGERS = [side+'Hand'+digit+str(n) for side in ('Left','Right')
           for digit in ('Thumb','Index','Middle','Ring','Pinky') for n in (1,2,3)]
ROLES = NAMES + FINGERS
PROP_ROLES = ('PropRoot','PropGripLeft','PropGripRight')


def validate_prop_mapping(parents, chosen):
    result = {key:chosen[key] for key in PROP_ROLES if key in chosen}
    if not result:
        return result
    root = result.get('PropRoot')
    if not root or len(result)<2 or any(b not in parents for b in result.values()):
        raise ValueError('Assign the prop root and at least one grip bone.')
    def below(bone):
        seen = set()
        while bone and bone not in seen:
            if bone==root:
                return True
            seen.add(bone)
            bone = parents[bone]
        return False
    if not all(below(b) for b in result.values()) or any(
            below(b) for key,b in chosen.items() if key not in PROP_ROLES):
        raise ValueError('Grip bones must be under the prop root, outside the body mapping.')
    return result
LIMBS = {'UpLeg': ('thigh','upperleg','upleg','hip'), 'Leg': ('calf','shin','lowerleg','leg','knee'),
         'Foot': ('foot','ankle'), 'ToeBase': ('ball','toe','toebase','toes'),
         'Shoulder': ('clavicle','shoulder','collar'), 'Arm': ('upperarm','arm'),
         'ForeArm': ('lowerarm','forearm','elbow'), 'Hand': ('hand','wrist')}


def clean(name):
    name = name.split(':')[-1].lower()
    return re.sub('[^a-z0-9]', '', re.sub(r'^(mixamorig[0-9]*|def[_.-]|bip[0-9]+[ _.-]*|jnt[_.-])','',name))


def _digit_aliases(keys, role):
    """Match complete names only, leaving twist, tip and end bones alone."""
    side, digit = role.lower().split('hand')
    names = [digit[:-1]]
    if names[0] == 'pinky':
        names.append('little')
    for name in names:
        for lr in (side, side[0]):
            for template in (lr+'hand'+name+'{}', lr+name+'{}', name+'{}'+lr,
                             'hand'+name+'{}'+lr, 'f'+name+'{}'+lr):
                for width in (1, 2):
                    chain = [template.format(str(i).zfill(width)) for i in range(4)]
                    # If 1..3 exist, 0 can be a metacarpal. Shift only a
                    # consistent 0..2 series, never just an isolated base.
                    zero = all(key in keys for key in chain[:3]) and chain[3] not in keys
                    yield chain[int(digit[-1]) - int(zero)]


def suggest(bones, profile='auto'):
    by_name = {}
    for bone in bones:
        by_name.setdefault(clean(bone), []).append(bone)
    ue5 = profile == 'ue5' or (profile == 'auto' and 'spine05' in by_name)
    spine = ('spine01','spine03','spine05') if ue5 else ('spine01','spine02','spine03')
    aliases = {'Hips':['hips','pelvis'], 'Neck':['neck','neck01','neck1'], 'Head':['head']}
    if 'spine01' in by_name or profile in ('ue4','ue5'):
        aliases.update(zip(['Spine','Spine1','Spine2'], [[s] for s in spine]))
    elif {'spine', 'spine2', 'chest'} <= by_name.keys() and 'spine1' not in by_name:
        aliases.update(Spine=['spine'], Spine1=['spine2'], Spine2=['chest'])
    elif 'spine' not in by_name and 'spine3' in by_name:
        aliases.update(Spine=['spine1'], Spine1=['spine2'], Spine2=['spine3'])
    else:
        aliases.update(Spine=['spine'], Spine1=['spine1','chest'], Spine2=['spine2','upperchest'])
    for side in ('Left','Right'):
        for part, words in LIMBS.items():
            aliases[side+part] = [v for word in words for lr in (side.lower(),side[0].lower())
                                  for v in (lr+word,word+lr)]
    for role in FINGERS:
        aliases[role] = list(dict.fromkeys(_digit_aliases(by_name, role)))
    if profile == 'cc' or (profile == 'auto' and 'ccbasehip' in by_name):
        aliases = {
            'Hips': ['ccbasehip'], 'Spine': ['ccbasewaist'], 'Spine1': ['ccbasespine01'],
            'Spine2': ['ccbasespine02'], 'Neck': ['ccbasenecktwist01'], 'Head': ['ccbasehead']
        }
        for side in ('Left', 'Right'):
            prefix = 'ccbase' + side[0].lower()
            for part, word in zip(('UpLeg', 'Leg', 'Foot', 'ToeBase', 'Shoulder', 'Arm', 'ForeArm', 'Hand'),
                                  ('thigh', 'calf', 'foot', 'toebase', 'clavicle', 'upperarm', 'forearm', 'hand')):
                aliases[side+part] = [prefix + word]
            for role in FINGERS:
                if role.startswith(side):
                    digit = role.split('Hand')[1].lower()
                    aliases[role] = [prefix + digit]
                    if digit.startswith('middle'):
                        # Reallusion uses CC_Base_L_Mid1, distinct from CC_Base_L_MidToe1.
                        aliases[role].append(prefix + 'mid' + digit[-1])
    elif profile in ('auto', 'humanoid'):
        if profile == 'humanoid':
            aliases.update({role: [semantic.lower()] for role, semantic in zip(NAMES, VRM)})
        # VRM 1.0 / Godot start at the thumb metacarpal, Unity at proximal.
        for role in FINGERS:
            side, digit = role.lower().split('hand')
            finger = digit[:-1].replace('pinky', 'little')
            segments = ('proximal', 'intermediate', 'distal')
            if finger == 'thumb' and (side + 'thumbmetacarpal' in by_name
                                      or side + 'thumbintermediate' not in by_name):
                segments = ('metacarpal', 'proximal', 'distal')
                if side + 'thumbmetacarpal' not in by_name and digit[-1] != '3':
                    # An isolated proximal could represent either of the first two segments.
                    continue
            semantic = side + finger + segments[int(digit[-1]) - 1]
            if profile == 'humanoid':
                aliases[role] = [semantic]
            else:
                aliases[role].append(semantic)
    result = {}
    for role in ROLES:
        if profile in ('auto', 'cc') and role in FINGERS:
            # Distinct candidate bones for one phalanx require manual selection.
            matches = {b for key in aliases[role] for b in by_name.get(key, ())}
            if len(matches) == 1:
                result[role] = matches.pop()
            continue
        for key in ([role.lower()] if profile=='mixamo' else aliases[role]):
            matches = by_name.get(key, [])
            if matches:
                if len(matches)==1:
                    result[role] = matches[0]
                break
    return result


def validate(parents, chosen):
    missing = [role for role in NAMES if not chosen.get(role)]
    if missing:
        raise ValueError('Missing / Не назначены: '+', '.join(missing))
    used = {}
    for role, bone in chosen.items():
        if role not in (*ROLES,*PROP_ROLES) or bone not in parents:
            raise ValueError('Unknown bone: '+str(bone))
        if bone in used:
            raise ValueError(f'{bone} → {used[bone]} + {role}')
        used[bone] = role
    body = [chosen[r] for r in NAMES]
    validate_prop_mapping(parents, chosen)
    body_trajectory_root(parents, [b for role,b in chosen.items() if role in ROLES])
    for i, role in enumerate(ROLES):
        if not i or role not in chosen:
            continue
        if i < len(NAMES):
            expected = NAMES[PARENTS[i]]
        else:
            expected = role.split('Hand')[0]+'Hand'
            for n in range(int(role[-1])-1,0,-1):
                if role[:-1]+str(n) in chosen:
                    expected = role[:-1]+str(n)
                    break
        bone = parents[chosen[role]]
        while bone and bone not in used:
            bone = parents[bone]
        if bone != chosen[expected]:
            raise ValueError(f'{chosen[role]} → {chosen[expected]}? Check parents / Проверьте иерархию')
    return body
