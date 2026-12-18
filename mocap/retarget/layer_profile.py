"""Layer data is independent of the source take and never contains file paths."""
from pathlib import Path
import json

from . import animation_layers as layers
from .file_paths import io_path


def read_data(path):
    with open(io_path(path), 'rb') as stream:
        raw = stream.read(8 * 1024**2 + 1)
    if len(raw) > 8 * 1024**2:
        raise ValueError('Keyframe project exceeds 8 MiB.')
    return json.loads(raw.decode('utf-8-sig'))


def read_profile(folder, anchors):
    profile = read_data(Path(folder)/'animation-layers.json')
    return layers.validate(profile, anchors['frames'], anchors['roles'])


def preview_layers(folder):
    if not Path(io_path(folder/'animation-layers.json')).is_file():
        return None
    anchors = layers.load_anchors(folder)
    profile = read_profile(folder, anchors)
    if profile.get('contacts'):
        # Prepare tracks on the loader thread, outside the paint path.
        from .contact_lock import plan
        plan(anchors, profile['contacts'])
    return anchors, profile


def keep_layers(owner, character_id, takes):
    """Keep edits on the same actor/take through a correction or a grip rebake."""
    old = next((c for c in owner.characters if c['id']==character_id), None)
    if not old or not old.get('takes'):
        return takes
    previous = {Path(t['source']).resolve():t for t in old['takes'] if t.get('source')}
    updated = []
    for take in takes:
        match = previous.get(Path(take['project']).resolve())
        if match and match['start']==take['start']:
            folder = owner.character_path(old['animation']+'/'+match['folder'])
            if (folder/'animation-layers.json').is_file():
                take = dict(take, layers=read_data(folder/'animation-layers.json'))
            else:
                # Legacy bakes predate layer profiles. They are still an
                # existing take, not a request for automatic prop insertion.
                take = dict(take, prior_take=True)
        updated.append(take)
    return updated
