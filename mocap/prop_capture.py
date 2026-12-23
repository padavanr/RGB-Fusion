"""Edit the prop on a captured character without opening an animation editor."""
from copy import deepcopy
import json
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMenu, QMessageBox, QWidget

from .language import localized as L
from .fusion_experimental import enabled
from .retarget import animation_layers as layers, contact_lock
from .retarget.file_paths import io_path
from .retarget.layer_profile import read_profile
from .storage import atomic_json


def _source(w, take):
    """Only offer detection on a prepared source owned by the current scene."""
    if take.get('source'):
        try:
            path = Path(take['source']).resolve()
            if (path/'input.mp4').is_file():
                for actor in w.character_sources():
                    if any(Path(t['project']).resolve()==path for t in actor['takes']):
                        return path,actor['name'],bool(getattr(w,'people_state',None))
        except (OSError,ValueError,TypeError,KeyError):
            pass
    return None,'',False


class Capture(QWidget):
    """Non-visible parent for prop dialogs, with one atomic edit per Apply."""
    standalone = False

    def __init__(self, owner, character, take, folder):
        super().__init__(owner)
        self.hide()
        self.folder = folder
        self.asset = owner.character_path(character['asset'])
        self.path = Path(io_path(folder/'animation-layers.json'))
        self.anchors = layers.load_anchors(folder)
        self.n,self.fps = self.anchors['frames'],take['fps']
        if self.n!=take['frames']:
            raise ValueError(L('The capture has changed. Retarget this character again.',
                               'Захват изменился. Повторите перенос на персонажа.'))
        frame = int((owner.motion_view.scene_time-take['start'])*self.fps+1.e-6)
        self.frame = max(0,min(self.n-1,frame))
        self.has_handle = Path(io_path(folder/'handle-preview.npy')).is_file()
        self.prop_source,self.prop_actor,self.prop_multi = _source(owner,take)
        fresh = not self.path.is_file()
        self.profile = dict(version=1,layers=[]) if fresh else read_profile(folder,self.anchors)
        if 'contacts' not in self.profile:
            self.profile['contacts'] = contact_lock.settings(self.fps,feet=fresh,grip=fresh)
        self.locks = self.profile['contacts']
        self.before = None

    def record(self):
        self.before = deepcopy(self.profile)

    def sync(self):
        try:
            data = layers.validate(self.profile,self.n,self.anchors['roles'])
            if len(json.dumps(data,ensure_ascii=False,indent=2).encode('utf8')) > 7*1024**2:
                raise ValueError(L('The animation is too large to save. Shorten this take.',
                                   'Анимация слишком большая для сохранения. Укоротите дубль.'))
            atomic_json(self.path,data)
        except (OSError,ValueError,TypeError,KeyError):
            if self.before is not None:
                self.profile = self.before
                self.locks = self.profile['contacts']
            raise
        self.before = None
        w = self.parentWidget()
        cached = w.character_assets.get(str(self.folder))
        if cached is not None:
            cached['asset']['layers'] = (self.anchors,data)
        for renderer in w.motion_view.character_renderers.values():
            renderer.frame_key = None
        w.motion_view.update()


def _edit(w, character, take, folder):
    from .prop_ui import edit
    capture = Capture(w,character,take,folder)
    try:
        edit(capture)
    finally:
        capture.deleteLater()


def _folder(w, c, take):
    return w.character_path(c['animation']+'/'+take['folder'])


def _warn(w, e):
    QMessageBox.warning(w,L('Props','Реквизит'),str(e))


def ready(w, job):
    """An old take may have needed a one-time extraction of its bind matrices."""
    def show():
        if not enabled(w) or w.busy or w.contact_saving:
            return
        try:
            for c in w.characters:
                if c['id']==job['id'] and not c.get('needs_retarget'):
                    for take in c.get('takes',[]):
                        folder = _folder(w,c,take)
                        if folder==Path(job['folder']):
                            _edit(w,c,take,folder)
                            return
        except Exception as error:
            _warn(w,error)
    QTimer.singleShot(0,show)


def _choose(w, options):
    if len(options)==1:
        return options[0]
    menu = QMenu(w)
    items = {}
    try:
        for c,i,take in options:
            label = c['name'].replace('&','&&')
            if len(c['takes'])>1:
                label += '   ·   '+L('Take ','Дубль ')+str(i+1)+f"   ·   {take['start']:.2f} s"
            action = menu.addAction(label)
            items[action] = c,i,take
            time = w.motion_view.scene_time-take['start']
            if 0.<=time<take['frames']/take['fps']:
                action.setCheckable(True)
                action.setChecked(True)
        button = w.fusion_props
        return items.get(menu.exec(button.mapToGlobal(button.rect().bottomLeft())))
    finally:
        menu.deleteLater()


def open_props(w, character=None):
    if not enabled(w) or w.busy or w.contact_saving:
        return
    w.stop_playback()
    chosen = character or w.selected_character()
    actors = [chosen] if chosen else w.characters
    try:
        options = [(c,i,t) for c in actors if c['kind']=='mixamo' and not c.get('needs_retarget')
                   for i,t in enumerate(c.get('takes',[]))]
        if not options:
            QMessageBox.information(w,L('Props','Реквизит'),L(
                'First transfer a capture to a mannequin or FBX character.',
                'Сначала перенесите захват на манекен или персонажа FBX.'))
            return
        row = _choose(w,options)
        if row is None:
            return
        c,_,take = row
        folder = _folder(w,c,take)
        if Path(io_path(folder/'animation-anchors.json')).is_file():
            _edit(w,c,take,folder)
        else:
            w.start_character_job(dict(mode='layer_anchors',id=c['id'],folder=str(folder),
                                       fps=take['fps'],output=str(w.character_path('anchors-'+uuid4().hex))))
    except Exception as error:
        _warn(w,error)
