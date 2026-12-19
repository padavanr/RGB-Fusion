"""Data-only mapping of ARKit coefficients to character morphs or local bone deltas.

The profile stores literal target names. A coefficient of 1 applies the signed
amount in morph weight units, degrees of rotation, or metres of translation.
Multiple bindings can share a channel or target. They are additive at bake time.
"""
import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import unicodedata


VERSION = 1
AMOUNT_LIMITS = {"morph": 10.0, "rotation": 180.0, "location": 1.0}
_MAX_BINDINGS = 4096
_MAX_BYTES = 4 * 1024 * 1024


def _pair(stem, en, ru):
    return ((stem + "Left", en + " · left", ru + " · слева"),
            (stem + "Right", en + " · right", ru + " · справа"))


_REGIONS = (
    ("Brows", "Брови", (
        *_pair("browDown", "Brow down", "Опускание брови"),
        ("browInnerUp", "Inner brows up", "Подъём внутренних краёв бровей"),
        *_pair("browOuterUp", "Outer brow up", "Подъём внешнего края брови"),
    )),
    ("Eyes", "Глаза", (
        *_pair("eyeBlink", "Blink", "Моргание"),
        *_pair("eyeSquint", "Squint", "Прищур"),
        *_pair("eyeWide", "Eye wide", "Раскрытие глаза"),
        *_pair("eyeLookUp", "Look up", "Взгляд вверх"),
        *_pair("eyeLookDown", "Look down", "Взгляд вниз"),
        *_pair("eyeLookIn", "Look inward", "Взгляд к носу"),
        *_pair("eyeLookOut", "Look outward", "Взгляд к виску"),
    )),
    ("Cheeks and nose", "Щёки и нос", (
        ("cheekPuff", "Puff cheeks", "Надувание щёк"),
        *_pair("cheekSquint", "Raise cheek", "Подъём щеки"),
        *_pair("noseSneer", "Wrinkle nose", "Сморщивание носа"),
    )),
    ("Jaw", "Челюсть", (
        ("jawOpen", "Open jaw", "Открытие челюсти"),
        ("jawForward", "Jaw forward", "Челюсть вперёд"),
        ("jawLeft", "Jaw left", "Челюсть влево"),
        ("jawRight", "Jaw right", "Челюсть вправо"),
    )),
    ("Mouth", "Губы", (
        ("mouthClose", "Close lips", "Смыкание губ"),
        ("mouthFunnel", "Lips in an O", "Губы буквой «О»"),
        ("mouthPucker", "Pucker lips", "Губы трубочкой"),
        ("mouthLeft", "Mouth left", "Губы влево"),
        ("mouthRight", "Mouth right", "Губы вправо"),
        *_pair("mouthSmile", "Smile", "Улыбка"),
        *_pair("mouthFrown", "Lower mouth corner", "Опускание уголка губ"),
        *_pair("mouthDimple", "Dimple", "Ямочка на щеке"),
        *_pair("mouthStretch", "Stretch lips", "Растяжение губ"),
        *_pair("mouthPress", "Press lips", "Сжатие губ"),
        *_pair("mouthLowerDown", "Lower bottom lip", "Опускание нижней губы"),
        *_pair("mouthUpperUp", "Raise top lip", "Подъём верхней губы"),
        ("mouthRollLower", "Roll bottom lip in", "Подворот нижней губы"),
        ("mouthRollUpper", "Roll top lip in", "Подворот верхней губы"),
        ("mouthShrugLower", "Push bottom lip up", "Подъём нижней губы"),
        ("mouthShrugUpper", "Push top lip up", "Выпячивание верхней губы"),
    )),
    ("Tongue", "Язык", (
        ("tongueOut", "Tongue out", "Высовывание языка"),
    )),
)
GROUPS = tuple((en, ru, tuple(name for name, _, _ in rows)) for en, ru, rows in _REGIONS)
_LABELS = {name: (en, ru) for _, _, rows in _REGIONS for name, en, ru in rows}
# Same order as FaceArchive. Keep this module importable in bare Python.
CHANNELS = tuple(sorted(_LABELS))


def channel_label(channel, russian=False):
    """Human-readable channel name, with sides relative to the performer."""
    return _LABELS[channel][1 if russian else 0]


# Match complete names only. Do not infer channels from a partial substring,
# a rig's bone names or non-lateralised smile/blink controls.
_SHORT_NAMES = {
    "eyeBlink": ("blink", "eyeClose", "eyesClosed"),
    "eyeSquint": ("squint",),
    "mouthSmile": ("smile",),
    "mouthFrown": ("frown",),
    "mouthDimple": ("dimple",),
    "browDown": ("eyebrowDown",),
    "browOuterUp": ("eyebrowOuterUp",),
}
_PREFIX = re.compile(r"^(?:(?:face|arkit|morph|bs|blendshapes?)\d*[_ -]+|a?\d{1,2}[_ -]+)+", re.I)
_SEPARATORS = re.compile(r"[ _.\-]+")


def _spelling_table():
    names = {}
    for channel in CHANNELS:
        side = next((s for s in ("Left", "Right") if channel.endswith(s)), "")
        stem = channel[:-len(side)] if side else channel
        for base in (stem, *_SHORT_NAMES.get(stem, ())):
            variants = {base}
            if side:
                variants = {part for mark in (side, side[0])
                            for part in (base + mark, mark + base)}
            for alias in variants:
                score = 0 if alias == channel else 1 if base == stem else 2
                names[alias.casefold()] = (score, channel)
    return names


_SPELLINGS = _spelling_table()


def _match(name):
    # Handle object namespaces and Maya blendShape1.<channel>. The whole
    # spelling is tried first so Blender's .L/.R suffixes remain meaningful.
    leaf = re.split(r"[:|]", unicodedata.normalize("NFKC", name).strip())[-1]
    labels = [leaf]
    if "." in leaf:
        labels.append(leaf.split(".", 1)[1])
    for label in labels:
        clean = _PREFIX.sub("", label)
        result = _SPELLINGS.get(_SEPARATORS.sub("", clean).casefold())
        if result:
            score, channel = result
            return (0 if name == channel else 1 + score), channel
    return None


def _candidates(morphs):
    choices = {}
    for name in sorted(morphs):
        match = _match(name)
        if match:
            score, channel = match
            choices.setdefault(channel, {}).setdefault(score, []).append(name)
    return {c: choices[c][min(choices[c])] for c in CHANNELS if c in choices}


def auto_map(morphs):
    """Return channel -> original morph. Leave ties for manual selection."""
    return {c: names[0] for c, names in _candidates(_names(morphs)).items() if len(names) == 1}


_CC_AUX = re.compile(r"(?:^|[:|.])(?:EO|TL)[ _.\-:|]", re.I)


def _cc_index(morphs):
    # Keep the literal exported names. Duplicate candidates across namespaces
    # are ambiguous, including when just one corner of a split morph conflicts.
    index = {}
    for name in morphs:
        if _CC_AUX.search(name):
            continue
        leaf = re.split(r"[:|.]", unicodedata.normalize("NFKC", name).strip())[-1]
        key = _SEPARATORS.sub("_", _PREFIX.sub("", leaf)).lower()
        index[key] = None if key in index else name
    return index


def _cc_kind(index):
    def pair(stem, sides=("l", "r")):
        return all(stem + "_" + side in index for side in sides)

    if any(pair(k) for k in ("mouth_funnel_up", "mouth_pucker_up", "mouth_roll_in_upper",
                             "mouth_roll_in_lower", "brow_compress", "mouth_smile_sharp")):
        return "extended"
    if (pair("brow_raise_inner", ("left", "right")) or pair("brow_drop", ("left", "right"))
            or pair("cheek_blow") or pair("mouth_snarl_upper")):
        return "ic7"
    if (any(pair(k) for k in ("brow_raise_inner", "brow_drop", "mouth_up_upper", "mouth_down_lower"))
            or {"mouth_roll_in_upper", "mouth_roll_in_lower"} <= index.keys()
            or {"eye_l_look_l", "eye_r_look_r"} <= index.keys()):
        return "standard"
    return None


def cc_profile_kind(morphs):
    """Recognize Reallusion's extended, standard or ic7 naming, else return None."""
    return _cc_kind(_cc_index(_names(morphs)))


def _cc_groups(kind):
    """Additional aliases from Reallusion's Standard & Extended Expression Morph Index and iC7."""
    legacy = kind == "ic7"
    brows = ("left", "right") if legacy else ("l", "r")
    groups = {
        "browInnerUp": ["brow_raise_inner_" + side for side in brows],
        "cheekPuff": [("cheek_blow_" if legacy else "cheek_puff_") + s for s in ("l", "r")],
    }
    for side, mark, other, brow in (("Left", "l", "r", brows[0]), ("Right", "r", "l", brows[1])):
        groups["browDown" + side] = ["brow_drop_" + brow]
        groups["browOuterUp" + side] = ["brow_raise_outer_" + brow]
        groups["cheekSquint" + side] = ["cheek_raise_" + mark]
        if legacy:
            groups["noseSneer" + side] = ["nose_flank_raise_" + mark]
            groups["mouthUpperUp" + side] = ["mouth_snarl_upper_" + mark]
            groups["mouthLowerDown" + side] = ["mouth_snarl_lower_" + mark]
        else:
            groups["mouthUpperUp" + side] = ["mouth_up_upper_" + mark]
            groups["mouthLowerDown" + side] = ["mouth_down_lower_" + mark]
            # Eye names and horizontal direction are both relative to the performer.
            for direction, aim in (("Up", "up"), ("Down", "down"), ("In", other), ("Out", mark)):
                groups["eyeLook" + direction + side] = [f"eye_{mark}_look_{aim}"]
    if legacy:
        groups.update(jawOpen=["mouth_open"], mouthFunnel=["mouth_pucker_open"],
                      mouthRollUpper=["mouth_top_lip_under"], mouthRollLower=["mouth_bottom_lip_under"])
    else:
        for lip in ("Upper", "Lower"):
            stem = "mouth_roll_in_" + lip.lower()
            groups["mouthRoll" + lip] = [stem + "_l", stem + "_r"] if kind == "extended" else [stem]
        if kind == "extended":
            for shape in ("Funnel", "Pucker"):
                groups["mouth" + shape] = [f"mouth_{shape.lower()}_{lip}_{side}"
                                           for lip in ("up", "down") for side in ("l", "r")]
    return groups


def auto_profile(morphs, existing=None):
    """Fill unused channels. Manual rows and unambiguous ARKit matches take precedence."""
    names = _names(morphs)
    bindings = [] if existing is None else validate_profile(existing, morphs=names)["bindings"]
    mapped = {row["channel"] for row in bindings}
    used = {row["target"] for row in bindings if row["kind"] == "morph"}
    index = _cc_index(names)
    kind = _cc_kind(index)
    groups = _cc_groups(kind) if kind else {}
    candidates = _candidates(n for n in names if not _CC_AUX.search(n))
    for channel in CHANNELS:
        if channel in mapped:
            continue
        combined_jaw = index.get("merged_open_mouth") if kind and channel=="jawOpen" else None
        if combined_jaw and "jawOpen" not in names:
            # Reallusion's optional baked shape includes the jaw-bone contribution.
            targets = [combined_jaw]
        elif channel in candidates:
            targets = candidates[channel]
            if len(targets) != 1:
                continue
        else:
            targets = [index.get(key) for key in groups.get(channel, ())]
        # A partial set would pull just one side of the face. Keep it manual.
        if not targets or None in targets or used.intersection(targets):
            continue
        bindings.extend(dict(channel=channel, kind="morph", target=t, amount=1.0) for t in targets)
        used.update(targets)
    return {"version": VERSION, "bindings": bindings}


def _target(name):
    if (not isinstance(name, str) or not name.strip() or len(name) > 512
            or any(unicodedata.category(c) in ("Cc", "Cs") for c in name)):
        raise ValueError("Invalid face rig target name.")
    return name


def _names(values):
    if isinstance(values, (str, bytes)):
        raise ValueError("Expected a collection of face rig names.")
    try:
        return {_target(name) for name in values}
    except TypeError as error:
        raise ValueError("Expected a collection of face rig names.") from error


def validate_profile(profile, morphs=None, bones=None):
    """Return a validated copy, optionally checking exact names against a rig."""
    if (not isinstance(profile, dict) or set(profile) != {"version", "bindings"}
            or type(profile["version"]) is not int or profile["version"] != VERSION):
        raise ValueError("Unsupported face rig profile or version.")
    bindings = profile["bindings"]
    if not isinstance(bindings, list) or len(bindings) > _MAX_BINDINGS:
        raise ValueError("Invalid face rig binding list.")
    available = {"morph": None if morphs is None else _names(morphs),
                 "bone": None if bones is None else _names(bones)}
    seen = set()
    rows = []
    for i, row in enumerate(bindings, 1):
        if not isinstance(row, dict) or row.get("kind") not in ("morph", "bone"):
            raise ValueError(f"Binding {i}: expected a morph or bone.")
        kind = row["kind"]
        fields = {"channel", "kind", "target", "amount"}
        if kind == "bone":
            fields.update(("transform", "axis"))
        if set(row) != fields or row["channel"] not in CHANNELS:
            raise ValueError(f"Binding {i}: invalid fields or ARKit channel.")
        target = _target(row["target"])
        if available[kind] is not None and target not in available[kind]:
            raise ValueError(f"Binding {i}: missing {kind} {target!r}.")
        transform = row.get("transform", "morph")
        axis = row.get("axis")
        if kind == "bone" and (transform not in ("rotation", "location") or axis not in ("X", "Y", "Z")):
            raise ValueError(f"Binding {i}: invalid bone transform or local axis.")
        limit = AMOUNT_LIMITS[transform]
        amount = row["amount"]
        if (type(amount) not in (int, float) or not -limit <= amount <= limit
                or not math.isfinite(amount)):
            raise ValueError(f"Binding {i}: amount must be between {-limit:g} and {limit:g}.")
        key = (row["channel"], kind, target, transform, axis)
        if key in seen:
            raise ValueError(f"Binding {i}: duplicate channel and target.")
        seen.add(key)
        rows.append(dict(row, amount=float(amount)))
    return {"version": VERSION, "bindings": rows}


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate field in face rig profile.")
        result[key] = value
    return result


def load_profile(path, morphs=None, bones=None):
    """Read an inert JSON profile and reject unknown fields or invalid targets."""
    with Path(path).open("rb") as f:
        data = f.read(_MAX_BYTES + 1)
    if len(data) > _MAX_BYTES:
        raise ValueError("Face rig profile is too large.")
    try:
        obj = json.loads(data.decode("utf-8-sig"), object_pairs_hook=_unique_fields)
    except RecursionError as error:
        raise ValueError("Face rig profile nesting is too deep.") from error
    return validate_profile(obj, morphs, bones)


def save_profile(path, profile):
    """Atomically replace a profile only after full schema and range checks."""
    path = Path(path)
    data = (json.dumps(validate_profile(profile), ensure_ascii=False, allow_nan=False, indent=2)
            + "\n").encode("utf-8")
    if len(data) > _MAX_BYTES:
        raise ValueError("Face rig profile is too large.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=".face-", delete=False) as f:
            temporary = Path(f.name)
            f.write(data)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
