"""Launch a standalone take or open corrections on a selected character take."""
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QLabel, QMenu, QMessageBox, QSpinBox)

from .language import localized as L
from .fusion_experimental import enabled
from .retarget import animation_layers as layers
from .retarget.layer_profile import read_data, read_profile
from .storage import atomic_json
from .retarget.file_paths import io_path

FILTER = 'Fusion Keyframes (*.fusionkeys)'


def _duration(owner):
    d = QDialog(owner)
    d.setWindowTitle(L('New animation', 'Новая анимация'))
    form = QFormLayout(d)
    count = QSpinBox()
    count.setRange(2, 7200)
    count.setValue(90)
    rate = QDoubleSpinBox()
    rate.setRange(1, 120)
    rate.setDecimals(3)
    rate.setValue(30)
    info = QLabel()

    def update():
        info.setText(f'{count.value()/rate.value():.2f} s')

    count.valueChanged.connect(update)
    rate.valueChanged.connect(update)
    update()
    form.addRow(L('Frames', 'Кадры'), count)
    form.addRow('FPS', rate)
    form.addRow(L('Duration', 'Длительность'), info)
    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    buttons.accepted.connect(d.accept)
    buttons.rejected.connect(d.reject)
    form.addRow(buttons)
    try:
        if d.exec():
            return count.value(), rate.value()
    finally:
        d.deleteLater()


def portable(path):
    item = read_data(path)
    if (not isinstance(item, dict) or type(item.get('version')) is not int or item['version'] != 1
            or type(item.get('frames')) is not int or not 2 <= item['frames'] <= 7200
            or type(item.get('fps')) not in (int, float) or not 1 <= item['fps'] <= 120):
        raise ValueError(L('Invalid keyframe clip.', 'Неверный формат анимации.'))
    return item['frames'], item['fps'], layers.validate(item.get('profile'), item['frames'])


def _new(w, c, existing=False, path=None):
    data = {}
    if existing:
        if path is None:
            path, _ = QFileDialog.getOpenFileName(w, L('Open animation', 'Открыть анимацию'), '', FILTER)
        if not path:
            return
        frames, fps, profile = portable(path)
        data = dict(profile=profile, title=Path(path).stem)
    else:
        clip = _duration(w)
        if clip is None:
            return
        frames, fps = clip
    relative = c['id']+'/keys-'+uuid4().hex
    w.start_character_job(dict(mode='keyframe_base', id=c['id'], asset=str(w.character_path(c['asset'])),
                               output=str(w.character_path(relative)), relative=relative, frames=frames,
                               fps=fps, **data))


def editable_capture(c):
    return bool(c and c.get('kind')=='mixamo' and c.get('animation')
                and c.get('takes') and not c.get('needs_retarget'))


def capture_options(w):
    if not enabled(w):
        return []
    c=w.selected_character()
    candidates=[c] if c is not None else w.characters
    return [(owner,i,take) for owner in candidates if editable_capture(owner)
            for i,take in enumerate(owner['takes'])]


def _capture(w, c, take):
    folder = w.character_path(c['animation']+'/'+take['folder'])
    if Path(io_path(folder/'animation-anchors.json')).is_file():
        _edit(w, c, folder, take['fps'])
    else:
        w.start_character_job(dict(mode='layer_anchors', editor='keyframes', id=c['id'],
                                   folder=str(folder), fps=take['fps'],
                                   output=str(w.character_path('anchors-'+uuid4().hex))))


def open_capture(w):
    if w.busy or w.contact_saving or w.mamma_pending:
        return
    options=capture_options(w)
    if not options:
        return
    w.stop_playback()
    if len(options)==1:
        c,_,take=options[0]
        _safe(w,_capture,w,c,take)
        return
    workspace=w.character_root
    menu=QMenu(w)
    try:
        by_action={}
        for c,i,take in options:
            label=f"{c['name']}  ·  "+L('Take','Дубль')+f" {i+1}  ·  {take['start']:.2f} s"
            action=menu.addAction(label.replace('&','&&'))
            by_action[action]=(c['id'],take['folder'])
            elapsed=w.motion_view.scene_time-take['start']
            if 0.<=elapsed<take['frames']/take['fps']:
                action.setCheckable(True)
                action.setChecked(True)
        button=w.fusion_keyframes
        target=by_action.get(menu.exec(button.mapToGlobal(button.rect().bottomLeft())))
    finally:
        menu.deleteLater()
    if target and w.character_root==workspace and not (w.busy or w.contact_saving or w.mamma_pending):
        # Resolve again: the menu may have been open while the scene changed.
        for c,_,take in capture_options(w):
            if (c['id'],take['folder'])==target:
                _safe(w,_capture,w,c,take)
                return


def _safe(w, fn, *args):
    try:
        fn(*args)
    except Exception as e:
        _warn(w, e)


def _resume(w, c, clip):
    _edit(w, c, w.character_path(clip['relative']), clip['fps'], clip)


def _library(w, c):
    """Portable copies for app sessions which have no persistent video project."""
    from hashlib import sha256
    from .paths import HOME
    rig = w.character_path(c['asset'])/'mixamo-canonical.npz'
    if not rig.is_file():
        return None
    import numpy as np
    with np.load(rig, allow_pickle=False) as data:
        identity = sha256(data['names'].tobytes()).hexdigest()[:20]
    return HOME/'character_scenes'/'Keyframes'/identity


def _options(menu, w, c):
    menu.addSection(c['name'].replace('&', '&&'))
    if c.get('takes') and not c.get('needs_retarget'):
        for i, t in enumerate(c['takes']):
            label = L('Edit capture', 'Править захват')
            if len(c['takes']) > 1:
                label += f"  {i+1}   ·   {t['start']:.2f} s"
            menu.addAction(label, lambda checked=False, t=t: _safe(w, _capture, w, c, t))
        menu.addSeparator()
    menu.addAction(L('New without video…', 'Создать без видео…'), lambda: _safe(w, _new, w, c))
    menu.addAction(L('Open animation…', 'Открыть анимацию…'), lambda: _safe(w, _new, w, c, True))
    library = _library(w, c)
    if library and library.is_dir():
        recent = sorted(library.glob('*.fusionkeys'), key=lambda p:p.stat().st_mtime, reverse=True)
        if recent:
            entries = menu.addMenu(L('Recent animations', 'Недавние анимации'))
            for path in recent[:15]:
                entries.addAction(path.stem, lambda checked=False, file=path: _safe(w, _new, w, c, True, file))
    if c.get('clips'):
        menu.addSection(L('In this scene', 'В этой сцене'))
        for item in reversed(c['clips']):
            menu.addAction(item['title'].replace('&', '&&'), lambda checked=False, clip=item:
                           _safe(w, _resume, w, c, clip))


def _warn(w, e):
    QMessageBox.warning(w, 'Keyframe Mode', str(e))


def open_keyframes(w, character=None):
    if not enabled(w) or w.busy or w.contact_saving:
        return
    w.stop_playback()
    c = character or w.selected_character()
    choices = [item for item in w.characters if item['kind'] == 'mixamo']
    menu = QMenu(w)
    try:
        if c and c['kind'] == 'mixamo':
            _options(menu, w, c)
        elif len(choices) == 1:
            _options(menu, w, choices[0])
        else:
            for item in choices:
                _options(menu.addMenu(item['name'].replace('&', '&&')), w, item)
        menu.addSeparator()
        menu.addAction(L('Choose a mannequin or FBX…', 'Выбрать манекен или FBX…'),
                       lambda: QTimer.singleShot(0, w.fusion_character.showMenu))
        button = w.fusion_keyframes
        menu.exec(button.mapToGlobal(button.rect().bottomLeft()))
    except (OSError, ValueError, KeyError, TypeError) as error:
        _warn(w, error)
    finally:
        menu.deleteLater()


def ready(w, job):
    def show():
        if not enabled(w):
            return
        c = next((row for row in w.characters if row['id'] == job['id']), None)
        if not c or w.busy:
            return
        if job['mode'] == 'layer_anchors':
            folder=Path(job['folder']).resolve()
            if editable_capture(c):
                for take in c['takes']:
                    if w.character_path(c['animation']+'/'+take['folder'])==folder:
                        _edit(w,c,folder,take['fps'])
                        return
        else:
            title = job.get('title') or L('Animation ', 'Анимация ')+str(len(c.get('clips', []))+1)
            clip = dict(relative=job['relative'], title=title, fps=job['fps'])
            _edit(w, c, Path(job['output']), job['fps'], clip, job.get('profile'))
    QTimer.singleShot(0, show)


def _edit(w, c, folder, fps, clip=None, initial=None):
    from .keyframe_editor import KeyframeEditor
    try:
        anchors = layers.load_anchors(folder)
        n = anchors['frames']
        path = folder/'animation-layers.json'
        profile = initial if initial is not None else (read_profile(folder, anchors) if path.is_file() else None)
        if profile is not None:
            layers.validate(profile, n, anchors['roles'])
        title = c['name']+'   /   '+(clip['title'] if clip else L('Capture', 'Захват'))

        def save(data):
            atomic_json(path, data)
            if clip:
                if w.character_root == w.character_session:
                    library = _library(w, c)
                    if library:
                        from datetime import datetime
                        name = datetime.fromtimestamp(folder.stat().st_ctime).strftime('%Y-%m-%d  %H-%M-%S')
                        name += '  '+folder.name[-8:]+'.fusionkeys'
                        atomic_json(library/name, dict(version=1, frames=n, fps=fps, profile=data))
                entries = c.get('clips', [])
                if clip not in entries:
                    updated = dict(c, clips=[*entries, clip])
                    if not w.save_characters([updated if item['id']==c['id'] else item for item in w.characters]):
                        raise OSError(w.status.text())
                    c.update(updated)
            else:
                cached = w.character_assets.get(str(folder))
                if cached is not None:
                    cached['asset']['layers'] = (anchors, data)
                for renderer in w.motion_view.character_renderers.values():
                    renderer.frame_key = None
                w.motion_view.update()

        d = KeyframeEditor(w, title, folder, w.character_path(c['asset']), anchors, fps, profile, save,
                           standalone=bool(clip), fresh=bool(clip and clip not in c.get('clips', [])))
        try:
            if not clip:
                # The selected take owns the prepared video, including trims,
                # resampling and any interpolation. Never use another actor's tab.
                for take in c.get('takes',[]):
                    if take.get('source') and take['folder']==folder.name:
                        source = Path(take['source']).resolve()
                        if hasattr(w,'character_sources'):
                            # Stored takes can outlive the original project.
                            # Keep their baked track, but never offer an old
                            # file with the same frame count for new marks.
                            try:
                                owners = [p for p in w.character_sources()
                                          if any(Path(t['project']).resolve()==source
                                                 for t in p['takes'])]
                            except (OSError,ValueError,TypeError,KeyError):
                                break
                            if not owners:
                                break
                            d.prop_actor = owners[0]['name']
                            d.prop_multi = bool(getattr(w,'people_state',None))
                        d.prop_source = source
                        break
            if clip:
                d.motion_directory = _library(w, c)
                d.motion_clips = [(item['title'],w.character_path(item['relative']),item['fps'])
                                  for item in c.get('clips',[]) if item['relative'] != clip['relative']]
                if not c.get('needs_retarget'):
                    for i,take in enumerate(c.get('takes',[])):
                        source = w.character_path(c['animation']+'/'+take['folder'])
                        d.motion_clips.append((L('Capture ', 'Захват ')+str(i+1), source, take['fps']))
            d.exec()
            export = d.export_path
        finally:
            d.release()
            d.deleteLater()
        if export and not clip:
            w.export_character(c)
        elif export:
            w.start_character_job(dict(mode='export', output=str(w.character_path('export-'+uuid4().hex)),
                animation=str(folder.parent), takes=[dict(folder=folder.name, start=0., frames=n,
                fps=fps, transform=None)], files=[export], source_name=c['name'], format='fbx', include_mesh=True))
    except Exception as e:
        _warn(w, e)
