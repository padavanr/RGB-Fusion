"""On-demand review of two edit boundaries against committed foot targets.
Never solves motion, interprets video, changes a contact, or writes to a project.
"""
from pathlib import Path
import math
import io
import zipfile
import zlib
from .support_height import LIMIT

import numpy as np


def inspect_edges(indices, targets, segments, frames, fps, sides, first, end, height):
    """Report one-based adjacent UI frames, signed changes in *anchor* Y (metres)."""
    if type(frames) is not int or frames < 1:
        raise ValueError('invalid frame count')
    if not (type(first) is int and type(end) is int and 0 <= first < end <= frames):
        raise ValueError('invalid range')
    if not sides or any(type(side) is not int or side not in (0, 1) for side in sides):
        raise ValueError('invalid sides')
    if (type(height) not in (int,float) or not math.isfinite(height) or abs(height) > LIMIT
            or type(fps) not in (int,float) or not math.isfinite(fps) or fps <= 0):
        raise ValueError('no measured candidate')
    indices, targets, segments = map(np.asarray, (indices, targets, segments))
    if (indices.ndim != 1 or not 1 <= len(indices) <= 4096 or indices.dtype.kind not in 'iu'
            or np.any(indices[1:] <= indices[:-1]) or indices[0] < 0 or indices[-1] >= frames
            or targets.shape != (len(indices), 2, 3) or targets.dtype.kind not in 'fiu'
            or segments.ndim != 2 or segments.shape[1] != 6 or segments.dtype.kind not in 'fiu'
            or not np.isfinite(targets).all() or not np.isfinite(segments).all()):
        raise ValueError('invalid archive')
    rows = segments[:, :3]
    if (not np.isfinite(rows).all() or np.any(rows != np.floor(rows))
            or np.any((rows[:, 0] != 0) & (rows[:, 0] != 1)) or np.any(rows[:, 1] < 0)
            or np.any(rows[:, 2] > frames) or np.any(rows[:, 1] >= rows[:, 2])):
        raise ValueError('invalid lock')
    for side in (0,1):
        intervals = rows[rows[:,0]==side, 1:3]
        intervals = intervals[np.argsort(intervals[:,0])]
        if np.any(intervals[1:,0]<intervals[:-1,1]):
            raise ValueError('overlapping locks')
    found, missing = [], []
    for edge in (first, end):
        if not 0 < edge < frames:
            continue
        i = int(np.searchsorted(indices, edge-1))
        exact = i+1 < len(indices) and indices[i] == edge-1 and indices[i+1] == edge
        for side in sorted(set(sides)):
            foot = rows[rows[:, 0] == side]
            # Both adjacent frames must have a target on the same foot.
            # Neighbouring solver segments may be a planned transfer; compare
            # old vs new, never assume that the old goal was stationary.
            if not all(np.any((foot[:, 1] <= t) & (t < foot[:, 2])) for t in (edge-1, edge)):
                continue
            if not exact:
                missing.append((side, edge, edge+1))
                continue
            a, b = map(float, targets[i:i+2, side, 1])
            if not (math.isfinite(a) and math.isfinite(b)):
                raise ValueError('invalid anchor')
            old = b-a
            new = height-a if edge == first else b-height
            if not (math.isfinite(old*100) and math.isfinite(new*100) and math.isfinite(new-old)):
                raise ValueError('invalid anchor delta')
            # Heuristic for the notice only; never clamps or changes animation.
            if abs(new) < .05 or abs(new)*fps < 1:
                continue
            if (old*new >= 0 and abs(new)-abs(old) < .05) or abs(new-old) < .05:
                continue
            found.append((side, edge, edge+1, old, new))
    return found, missing


def _read_array(package, name):
    """Bound allocation by the actual unpacked payload, not a possibly corrupt NPY header."""
    raw = package.read(name+'.npy')
    with io.BytesIO(raw) as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1,0):
            shape, order, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2,0):
            shape, order, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError('unsupported anchor format')
        offset = stream.tell()
    if dtype.kind not in 'fiu' or dtype.hasobject or any(n<0 for n in shape):
        raise ValueError('invalid array type')
    if math.prod(shape)*dtype.itemsize != len(raw)-offset:
        raise ValueError('invalid array length')
    return np.frombuffer(raw,dtype=dtype,offset=offset).reshape(shape,order='F' if order else 'C')


def review(project, base, info, sides, first, end, height, L):
    def stale():
        return L('No current Multi Level contact result. Apply Correction, then check again.',
                 'Нет актуального результата Multi Level. Примените коррекцию и повторите проверку.')
    if type(first) is not int or type(end) is not int or first >= end:
        return L('The last frame must not precede the first.', 'Последний кадр не может быть раньше первого.')
    if height is None:
        return L('Clearing restores automatic targets. The original targets are not stored separately in this result; their change cannot be predicted here.',
                 'Сброс возвращает автоматические цели. Исходные цели не хранятся отдельно в этом результате; их перепад заранее неизвестен.')
    from .motion_tools import result_is_current
    from .result_artifacts import file_stat
    from .foot_contacts import contact_revision
    import json
    project = Path(project)
    if base != 'initial':
        return L('Boundary check supports only Initial results.',
                 'Проверка границ доступна только для результата Initial.')
    if (not isinstance(info,dict) or info.get('mode') != 'multi_level' or info.get('unsaved') or info.get('warning')
            or not {'revision','applied_revision','context'} <= set(info) or not isinstance(info['context'],dict)):
        return stale()
    prefix = 'corrected_' + base
    archive = project / (prefix + '_contacts.npz')
    receipt = project / (prefix + '_correction.json')
    sources_path = project / (prefix + '_sources.json')
    try:
        # Never compare old timeline information with a new project generation.
        a0, r0, s0 = file_stat(archive), file_stat(receipt), file_stat(sources_path)
        report = json.loads(receipt.read_text(encoding='utf-8'))
        sources = json.loads(sources_path.read_text(encoding='utf-8'))
        if (not isinstance(report,dict) or not isinstance(sources,dict) or not isinstance(report.get('options'),dict)
                or 'contact_revision' not in report):
            raise ValueError('invalid receipt')
        if type(report.get('frames')) is not int or info['context'] != {'frames':report['frames'],'fps':report['fps'],'sources':sources}:
            return stale()
        def current():
            return (info.get('revision') == info.get('applied_revision') == report.get('contact_revision') == contact_revision(project, base)
                    and report.get('contacts_stat') == a0 and file_stat(archive) == a0
                    and file_stat(receipt) == r0 and file_stat(sources_path) == s0
                    and result_is_current(project, prefix))
        if not current() or report.get('mode') != 'multi_level' or not report.get('options', {}).get('foot_lock'):
            return stale()
        with zipfile.ZipFile(archive) as package:
            names = package.namelist()
            entries = package.infolist()
            if (len(set(names)) != len(names) or sum(item.file_size for item in entries) > 8 * 1024**2
                    or any(item.compress_type not in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED) for item in entries)):
                return stale()
            indices, targets, segments = (_read_array(package,k) for k in ('anchor_frames','anchor_trajectory','segments'))
        found, missing = inspect_edges(indices, targets, segments,
            report['frames'], report['fps'], sides, first, end, height)
        levels = [[[int(s),int(e),float(y)] for f,s,e,x,y,z in segments if int(f)==foot] for foot in range(2)]
        if info.get('levels') != levels:
            return stale()
        if not current():
            return stale()
    except (OSError, EOFError, KeyError, TypeError, ValueError, AttributeError, OverflowError, RuntimeError, zipfile.BadZipFile, zlib.error):
        return L('Exact applied targets unavailable. Nothing was changed.',
                 'Нет точных данных применённой опоры. Ничего не изменено.')
    foot = [L('Left', 'Левая'), L('Right', 'Правая')]
    lines = []
    for side, a, b, old, new in found:
        lines.append(L('{}: {}→{}, target Y {:+.1f} → {:+.1f} cm per frame.',
                       '{}: {}→{}, перепад цели Y {:+.1f} → {:+.1f} см за кадр.').format(
            foot[side], a, b, old*100, new*100))
    if found:
        lines.append(L('The foot is marked locked on both sides. Check against the video; keep the range if intended.',
                       'Стопа отмечена как зафиксированная на обоих кадрах. Сверьте с видео; если так задумано, оставьте диапазон.'))
    for side, a, b in missing:
        lines.append(L('{}: {}→{}, archive missing an exact sample; not checked.',
                       '{}: {}→{}, в архиве нет точного отсчёта; граница не проверена.').format(foot[side], a, b))
    if not lines:
        lines.append(L('No new large target step at a locked boundary on this edit.',
                       'На границах этой правки не найден новый резкий перепад цели зафиксированной стопы.'))
    lines.append(L('Based on the last applied targets, not a prediction of pelvis motion or proof of ground contact. Nothing saved.',
                   'По последним применённым целям. Это не прогноз движения таза и не доказательство контакта с полом. Ничего не сохранено.'))
    return '\n'.join(lines)
