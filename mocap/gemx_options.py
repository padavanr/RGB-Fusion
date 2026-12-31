"""Lightweight GEM-X settings; safe to import in the editor process."""

from pathlib import PurePosixPath, PureWindowsPath
import re


DEFAULTS = {'smoothing': 'off'}
SMOOTHING = {'off': 'Off', 'weak': 'Weak', 'normal': 'Normal', 'strong': 'Strong'}
SMOOTHING_HELP = ('Reduce frame-to-frame jitter in GEM-X body motion, mainly shaking legs and feet. Legs, pelvis and '
                  'horizontal root travel follow slow motion closely and fast motion lightly; arms and spine get a light '
                  'filter. Root height is kept. Off keeps the unsmoothed result. Applies next time you run Reconstruct 3D.')


def options(value=None):
    if value is None:
        return dict(DEFAULTS)
    if not isinstance(value, dict):
        raise ValueError('Invalid GEM-X settings')
    smoothing = value.get('smoothing', DEFAULTS['smoothing'])
    if not isinstance(smoothing, str) or smoothing not in SMOOTHING:
        raise ValueError('Invalid GEM-X settings')
    result = {'smoothing': smoothing}
    if value.get('sam31') is not None:
        result['sam31'] = track_reference(value['sam31'])
    return result


def track_reference(value):
    """Workspace-relative selection; never a global machine-specific path."""
    if (not isinstance(value, dict) or not isinstance(value.get('project'), str)
            or type(value.get('person')) is not int or value['person'] < 1
            or not isinstance(value.get('fingerprint'), str)
            or re.fullmatch(r'[0-9a-f]{64}', value['fingerprint']) is None):
        raise ValueError('Invalid saved SAM 3.1 actor selection.')
    raw = value['project']
    path = PurePosixPath(raw.replace('\\', '/'))
    if (PureWindowsPath(raw).drive or path.is_absolute() or not path.parts or '..' in path.parts
            or path.parts[0] not in ('exmr', 'flowhmr', 'gvhmr', 'gemx')):
        raise ValueError('Invalid SAM 3.1 actor workspace path.')
    return dict(project=path.as_posix(), person=value['person'], fingerprint=value['fingerprint'])
