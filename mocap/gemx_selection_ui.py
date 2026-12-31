"""List reusable SAM 3.1 actor tracks from this GEM-X workspace.

Only the user's current workspace is inspected, and only on an explicit
selection action. There is no model download, new scan, or GUI-thread inference.
"""
from pathlib import Path
import json

from .gemx_options import track_reference
from .gemx_tracking import SAM_MODELS, actor_boxes, compatible_clip
from .people_store import load_people, root_for, safe_child
from .project_workspace import child, read
from .storage import sha256


def candidate_groups(root):
    root = Path(root).resolve()
    seen = set()
    try:
        active = read(root).get('models', {})
    except (OSError, ValueError):
        active = {}
    for model in SAM_MODELS:
        base = root / model
        if not base.is_dir():
            continue
        locations = [base]
        for kind in ('clips', 'original', 'discovery'):
            folder = base / kind
            if folder.is_dir() and folder.resolve().is_relative_to(base):
                locations.extend(p for p in folder.iterdir() if p.is_dir())
        for field in ('active','original_active'):
            ref = active.get(model, {}).get(field)
            if isinstance(ref,str):
                try:
                    location = child(root,ref,model)
                    locations.append(root_for(location))
                except (OSError,ValueError,TypeError):
                    continue
        for location in locations:
            location = location.resolve()
            if location in seen or not location.is_relative_to(base):
                continue
            seen.add(location)
            if (location/'people.json').is_file():
                yield model, location


def saved_choices(root, video, start, end, interpolation):
    """Match this source and current 30fps trim; return explicit actor references."""
    root = Path(root).resolve()
    if not root.is_dir():
        return []
    source_hash = sha256(Path(video))
    choices = []
    for model, folder in candidate_groups(root):
        try:
            state = json.loads(safe_child(folder,'project.json').read_text(encoding='utf-8'))
            if state['pipeline']['model'] != model or state.get('source_sha256') != source_hash:
                continue
            frames, width, height = compatible_clip(state,start,end,interpolation)
            if not (safe_child(folder,'input.mp4')).is_file():
                continue
            group = load_people(folder)
            if not group or group.get('method') != 'SAM 3.1':
                continue
        except (OSError,ValueError,TypeError,KeyError):
            continue
        for person in group['people']:
            try:
                ref = track_reference(dict(project=folder.relative_to(root).as_posix(),
                    person=person['id'], fingerprint=group['fingerprint']))
                path = safe_child(folder,person['preview']+'/tracking.npz')
                actor_boxes(path,frames,width,height)
                label = f"{str(person.get('name') or person['id'])[:70]} [#{person['id']}] | {ref['project']}"
                choices.append((label,ref))
            except (OSError,ValueError,TypeError,KeyError):
                continue
    return sorted(choices, key=lambda row: row[0].lower())
