"""Find a local movement between poses and transfer only its interior arc."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (QDialog, QFileDialog, QHBoxLayout, QLabel, QListWidget,
                                QPushButton, QSpinBox, QVBoxLayout)

from .language import localized as L
from .retarget import animation_layers as layers, contact_lock
from .retarget.layer_profile import read_profile
from .retarget.mapping import NAMES


def channels(profile, frames, anchors=None):
    """Rest-relative joint rotations in XYZW and translation channels in centimetres."""
    ids = np.asarray(frames)
    offsets = layers._deltas(profile, ids, NAMES+['Root'])
    result = {}
    if anchors is not None:
        matrices = contact_lock.frames_for(anchors)
        root = anchors['roles']['Root']
        origin = anchors['bind'][root,:,3]
        result['Root'] = 100.*(matrices[ids,root,:3] @ origin - origin[:3])
    for name in NAMES:
        q = None
        if anchors is not None:
            i = anchors['roles'][name]
            parent = anchors['parents'][i]
            bind = anchors['bind'][i,:3,:3]
            motion = matrices[ids,i,:3,:3].astype(float)
            if parent>=0:
                motion = np.linalg.solve(matrices[ids,parent,:3,:3],motion)
            q = Rotation.from_matrix(np.linalg.inv(bind) @ motion @ bind)
        if name in offsets:
            change = Rotation.from_quat(np.roll(offsets[name],-1,axis=-1))
            q = change if q is None else q*change
        if q is not None:
            result[name] = q.as_quat()
    if 'Root' in offsets:
        result['Root'] = result.get('Root',0.)+100.*offsets['Root']
    for layer in profile['layers']:
        if not layer['mute'] and layer['weight']:
            for name in contact_lock.IK:
                if layer['keys'].get(name):
                    shift = layer['weight'] * layers._sample(layer,name,ids)
                    result[name] = result.get(name,0.)+shift
    if not all(np.isfinite(track).all() for track in result.values()):
        raise ValueError('Non-finite movement data.')
    return result


def match(source, n, fps, target, seconds):
    """Search contiguous windows using sign-independent joint angles and IK offsets."""
    if n<3 or seconds<=0. or not 0.<fps<=1000.:
        raise ValueError('Invalid source interval.')
    error = np.zeros((n,2))
    for role in NAMES:
        q = source.get(role, np.array([[0.,0.,0.,1.]]))
        pair = target.get(role, np.array([[0.,0.,0.,1.]]))
        angle = np.rad2deg(2.*np.arccos(np.minimum(1.,abs(q @ pair.T))))
        error += angle**2/len(NAMES)
    for role in contact_lock.IK:
        delta = (source.get(role,np.zeros((1,3)))[:,None] -
                 target.get(role,np.zeros((1,3)))[None,:,:])
        error += .16*np.sum(delta*delta,axis=-1)
    best = None
    for rate in (1.,.8,1.25):
        span = int(np.clip(round(seconds*fps*rate),2,n-1))
        cost = np.sqrt((error[:-span,0]+error[span:,1])*.5)
        first = int(cost.argmin())
        score = float(cost[first]+4.*abs(np.log(span/fps/seconds)))
        candidate = (score, first, first+span)
        if best is None or candidate<best:
            best = candidate
    return best


def arc(source, a, b, start, end, name, weight):
    """Remove endpoint travel, including on turns crossing ±180 degrees."""
    if b-a<2 or end-start<2 or min(start,a)<0:
        raise ValueError('Leave at least one frame between poses.')
    # Preserve the shape while bounding file size on very long shots.
    frames = np.unique(np.rint(np.linspace(start,end,min(end-start+1,720))).astype(int))
    u = (frames-start)/(end-start)
    x = a+(b-a)*u
    blend = np.minimum(1.,np.minimum(u,1.-u)*8.)
    envelope = (blend*blend*(3.-2.*blend))[:,None]
    keys = {}
    for role, track in source.items():
        if role in NAMES:
            rotations = Rotation.from_quat(track[a:b+1])
            actual = Slerp(np.arange(a,b+1),rotations)(x)
            path = Slerp([0.,1.],rotations[[0,-1]])(u)
            spin = (path.inv()*actual).as_rotvec()
            # A large spin is ambiguous as an additive turn. Skip that channel.
            if np.linalg.norm(np.diff(spin,axis=0),axis=1).max()>np.pi:
                continue
            spin /= np.maximum(1.,np.linalg.norm(spin,axis=1,keepdims=True)/np.deg2rad(55.))
            values = Rotation.from_rotvec(spin*envelope).as_euler('xyz',degrees=True)
        else:
            samples = np.stack([np.interp(x,np.arange(len(track)),v) for v in track.T],axis=-1)
            values = (samples-track[a]-u[:,None]*(track[b]-track[a]))*envelope
            values /= np.maximum(1.,np.linalg.norm(values,axis=1,keepdims=True)/35.)
        if np.max(abs(values))>.01:
            values[[0,-1]] = 0.
            keys[role] = [[int(f),*row] for f,row in zip(frames,values.round(4).tolist())]
    return dict(name=name, weight=weight, mute=False, keys=keys)


def read(path, rate, target, seconds):
    if path.suffix.lower()=='.fusionkeys':
        from .keyframe_ui import portable
        n,rate,profile = portable(path)
        anchors = None
    else:
        anchors = layers.load_anchors(path)
        n = anchors['frames']
        if n>54000:
            raise ValueError('Too many frames.')
        profile = (read_profile(path,anchors) if (path/'animation-layers.json').is_file()
                   else dict(version=1,layers=[]))
    source = channels(profile,np.arange(n),anchors)
    score,a,b = match(source,n,rate,target,seconds)
    return score,a,b,source


class Library(QDialog):
    def __init__(self, editor):
        super().__init__(editor)
        self.editor = editor
        self.setWindowTitle(L('Motion library','Библиотека движений'))
        self.setObjectName('keys')
        self.setMinimumWidth(530)
        self.extra = []
        self.rows = []
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18,16,18,16)
        title = QLabel(L('Match motion between two poses','Подбор движения между позами'))
        title.setObjectName('title')
        outer.addWidget(title)
        line = QHBoxLayout()
        outer.addLayout(line)
        self.start,self.end,self.weight = QSpinBox(),QSpinBox(),QSpinBox()
        layer = editor.layer
        if layer.get('follows_previous'):
            layer = editor.profile['layers'][editor.idx-1]
        marks = sorted({f for keys in layer['keys'].values() for f,*_ in keys})
        pairs = [(a,b) for a,b in zip(marks,marks[1:]) if b-a>=2]
        a,b = min(pairs,key=lambda ab:abs(editor.frame-ab[0])+abs(editor.frame-ab[1]),
                  default=(0,editor.n-1))
        for text,box,upper,value in [(L('From','С кадра'),self.start,editor.n-2,a+1),
                (L('To','По кадр'),self.end,editor.n,b+1),(L('Weight','Вес'),self.weight,100,60)]:
            line.addWidget(QLabel(text))
            line.addWidget(box)
            box.setRange(1,upper)
            box.setValue(value)
        self.weight.setSuffix(' %')
        self.end.setMinimum(self.start.value()+2)
        self.listing = QListWidget()
        self.listing.setMinimumHeight(155)
        outer.addWidget(self.listing)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setObjectName('quiet')
        outer.addWidget(self.info)
        buttons = QHBoxLayout()
        outer.addLayout(buttons)
        add = QPushButton(L('Add .fusionkeys…','Добавить .fusionkeys…'))
        add.clicked.connect(self.open_files)
        buttons.addWidget(add)
        buttons.addStretch()
        cancel = QPushButton(L('Cancel','Отмена'))
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        self.apply = QPushButton(L('Add layer','Добавить слой'))
        self.apply.setObjectName('main')
        self.apply.clicked.connect(self.transfer)
        buttons.addWidget(self.apply)
        for button in (add,cancel,self.apply):
            button.setAutoDefault(False)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.search)
        self.start.valueChanged.connect(self.queue)
        self.end.valueChanged.connect(self.queue)
        self.search()

    def queue(self):
        self.apply.setEnabled(False)
        self.timer.start(185)

    def open_files(self):
        from .keyframe_ui import FILTER
        files,_ = QFileDialog.getOpenFileNames(self,L('Motion clips','Анимации'),'',FILTER)
        if files:
            self.extra.extend(Path(p) for p in files)
            self.search()

    def search(self):
        self.end.blockSignals(True)
        self.end.setMinimum(self.start.value()+2)
        self.end.blockSignals(False)
        self.listing.clear()
        self.rows.clear()
        frames = np.array([self.start.value()-1,self.end.value()-1])
        target = channels(self.editor.profile,frames)
        candidates = list(getattr(self.editor,'motion_clips',[]))
        folder = getattr(self.editor,'motion_directory',None)
        paths = list(self.extra)
        if folder and folder.is_dir():
            paths.extend(sorted(folder.glob('*.fusionkeys'),reverse=True)[:30])
        candidates.extend((path.stem,path,None) for path in dict.fromkeys(paths))
        skipped = 0
        for name,path,rate in candidates:
            try:
                score,a,b,source = read(path,rate,target,(frames[1]-frames[0])/self.editor.fps)
                layer = arc(source,a,b,*frames,L('Motion','Движение')+' · '+name[:40],1.)
                if not layer['keys']:
                    skipped += 1
                    continue
                self.rows.append((score,name,a,b,layer))
            except (OSError,EOFError,ValueError,TypeError,KeyError,IndexError,OverflowError,np.linalg.LinAlgError):
                skipped += 1
        self.rows.sort(key=lambda row:row[0])
        for i,(_,name,a,b,_) in enumerate(self.rows):
            self.listing.addItem(f'{i+1:02}     {name}      ·      {a+1} – {b+1}')
        self.apply.setEnabled(bool(self.rows))
        if self.rows:
            self.listing.setCurrentRow(0)
            text = L('Closest poses first. Numbers show source frames. Boundary poses stay fixed.',
                     'Сверху ближайшие позы. Указаны кадры источника. Граничные позы сохраняются.')
        else:
            text = L('Open a saved clip with motion or use a capture on this character.',
                     'Добавьте файл с движением или используйте захват на этом персонаже.')
        if skipped:
            text += L(' Unsuitable clips: ',' Пропущено клипов: ')+str(skipped)
        self.info.setText(text)

    def transfer(self):
        row = self.listing.currentRow()
        if row<0:
            return
        editor = self.editor
        layer = dict(self.rows[row][-1], weight=self.weight.value()/100.)
        candidate = dict(editor.profile, layers=[*editor.profile['layers'],layer])
        try:
            layers.validate(candidate,editor.n,editor.roles)
            from json import dumps
            if len(dumps(candidate,ensure_ascii=False,indent=2).encode())>6.8*1024**2:
                raise ValueError(L('Too many keys. Shorten this interval.',
                                   'Слишком много ключей. Сократите интервал.'))
        except ValueError as exc:
            self.info.setText(str(exc))
            return
        editor.record()
        editor.idx = len(editor.profile['layers'])
        editor.profile['layers'].append(layer)
        editor.sync()
        self.accept()


def browse(editor):
    if editor.n<3:
        editor.notice.setText(L('Leave a frame between poses.', 'Оставьте кадр между позами.'))
        return
    box = Library(editor)
    try:
        box.exec()
    finally:
        box.deleteLater()
