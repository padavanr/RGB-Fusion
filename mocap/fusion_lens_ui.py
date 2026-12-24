"""RGB Fusion lens calibration, local to the selected source and capture."""
from pathlib import Path
import math
import subprocess

from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFormLayout, QLabel, QMessageBox, QPushButton)
from .language import localized as L
from .manual_lens import KEY, calibrated


def saved_lens(project, video):
    if not project:
        return None
    from .project_storage import manifest, source_video
    try:
        project = Path(project)
        state = manifest(project)
        value = state.get(KEY)
        if value is None:
            return None
        source = Path(video)
        if not source_video(project, state).samefile(source):
            return None
        stat = source.stat()
        if (stat.st_size != state['source']['bytes'] or
                stat.st_mtime_ns > (project/'project.json').stat().st_mtime_ns):
            return None
        calibrated(state)
        return value
    except (AttributeError, OSError, TypeError, ValueError, KeyError):
        return None


def displayed_size(video):
    """FFmpeg autorotates before producing the capture. Use oriented source pixels, not preview pixels."""
    from .video import _probe_header
    stream, _ = _probe_header(Path(video), 4.)
    w, h = int(stream['width']), int(stream['height'])
    rotation = float(next((d['rotation'] for d in stream.get('side_data_list', []) if 'rotation' in d),
                          stream.get('tags', {}).get('rotate', 0)))
    if (w < 1 or h < 1 or not math.isfinite(rotation) or
            abs(rotation/90 - round(rotation/90)) > 1e-4 or
            stream.get('sample_aspect_ratio') not in ('1:1','0:1','N/A',None)):
        raise ValueError('Unsupported image aspect ratio or orientation')
    return (h, w) if round(rotation/90) % 2 else (w, h)


def controls(form, video, saved):
    button = QPushButton()
    button.setAutoDefault(False)
    button.setObjectName('fusionLensButton')
    form.addRow(L('Lens', 'Объектив'), button)
    def refresh():
        button.setText(L('Manual · {0:g} px','Вручную · {0:g} пикс.').format(saved['f'])
                       if saved else L('Auto','Авто'))
    def edit():
        nonlocal saved
        dlg = QDialog(form.parentWidget())
        dlg.setWindowTitle(L('Lens calibration','Калибровка объектива'))
        layout = QFormLayout(dlg)
        enabled = QCheckBox(L('Use measured lens parameters','Задать измеренные параметры объектива'))
        enabled.setObjectName('lensManual')
        layout.addRow(enabled)
        geometry_ok = True
        try:
            w, h = displayed_size(video)
        except (OSError, RuntimeError, ValueError, StopIteration, KeyError, TypeError, subprocess.SubprocessError):
            geometry_ok = False
            QMessageBox.warning(dlg, dlg.windowTitle(), L(
                'Cannot read square-pixel video geometry. Use Auto.',
                'Не удалось определить геометрию видео с квадратным пикселем. Используйте «Авто».'))
            # A saved override can still be explicitly reset if a decoder is unavailable.
            if not saved:
                dlg.deleteLater()
                return
            w, h = saved['width'], saved['height']
        hint = QLabel(L('Use focal length in pixels, not millimetres. Measure from the top left of the oriented {0} × {1} source. Use Auto for unknown or changing zoom.',
            'Укажите фокусное расстояние в пикселях, не в миллиметрах. Центр отсчитывается от левого верхнего угла исходного кадра {0} × {1} после поворота. При неизвестном объективе или зуме оставьте «Авто».').format(w,h))
        hint.setWordWrap(True)
        layout.addRow(hint)
        reference = saved if saved and (saved['width'], saved['height']) == (w,h) else {}
        spins = {}
        for key,label,value,maximum in (
                ('f',L('Focal length, px','Фокусное расстояние, пикс.'),0,1e7),
                ('cx',L('Optical centre X, px','Оптический центр X, пикс.'),w/2,w),
                ('cy',L('Optical centre Y, px','Оптический центр Y, пикс.'),h/2,h)):
            spin = QDoubleSpinBox()
            spin.setObjectName('lens_'+key)
            spin.setRange(0,maximum)
            spin.setDecimals(4)
            spin.setValue(reference.get(key,value))
            layout.addRow(label,spin)
            spins[key] = spin
        buttons = QDialogButtonBox(QDialogButtonBox.Ok|QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addRow(buttons)
        def sync(*unused):
            manual = enabled.isChecked()
            for spin in spins.values():
                spin.setEnabled(manual)
            buttons.button(QDialogButtonBox.Ok).setEnabled(not manual or (geometry_ok and spins['f'].value()>0))
        enabled.toggled.connect(sync)
        spins['f'].valueChanged.connect(sync)
        enabled.setChecked(bool(reference))
        sync()
        if dlg.exec():
            saved = dict(width=w, height=h, **{k:s.value() for k,s in spins.items()}) if enabled.isChecked() else None
            refresh()
        dlg.deleteLater()
    refresh()
    button.clicked.connect(edit)
    return lambda: saved
