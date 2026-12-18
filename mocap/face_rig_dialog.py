"""Map ARKit channels to existing relative shape keys or local bone axes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PySide6.QtCore import Qt, QSignalBlocker
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QMessageBox,
    QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)
from .language import localized as L
from . import face_rig as rig


def targets(folder):
    folder = Path(folder)
    info = json.loads((folder/'bake.json').read_text(encoding='utf8'))
    kind = json.loads((folder/'import.json').read_text(encoding='utf8'))['kind']
    data = json.loads((folder/f'{kind}-rig.json').read_text(encoding='utf8'))
    if 'face_morphs' in data:
        names = [entry['name'] for entry in data['bones']]
    else:
        # Legacy imports have no list of morphs. Inspect a read-only copy in Blender.
        from .retarget.worker import invoke
        with TemporaryDirectory(prefix='rgb-face-') as tmp:
            invoke('face_targets', Path(tmp), folder)
            data = json.loads((Path(tmp)/'face_targets.json').read_text(encoding='utf8'))
            names = data['bones']
    return sorted(set(data['face_morphs'])), sorted(set(names) - set(info['keyed_bones']))


class FaceMappingDialog(QDialog):
    def __init__(self, morphs, bones, profile=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle(L('Facial animation · ARKit', 'Сопоставление мимики · ARKit'))
        self.resize(895, 570)
        self.morphs, self.bones = list(morphs), list(bones)
        self.cc_kind = rig.cc_profile_kind(self.morphs)
        self.result_profile = None
        self.rows = []
        self.ru = L(False, True)
        layout = QVBoxLayout(self)
        help_label = QLabel(L('Select a region and assign a morph or a local bone axis. A negative amount reverses motion. '
                              'Use + for a second target. The last column sets the response at full expression.',
                              'Выберите область лица и назначьте морф или локальную ось кости. Знак «−» меняет направление. '
                              'Кнопка «+» добавляет ещё одно назначение для того же движения. Амплитуда задаётся для максимальной интенсивности.'))
        help_label.setWordWrap(True)
        layout.addWidget(help_label)
        bar = QHBoxLayout()
        self.region = QComboBox()
        for en, ru, _ in rig.GROUPS:
            self.region.addItem(L(en, ru))
        bar.addWidget(self.region, 1)
        for text, action in [(L('Match by name', 'По именам'), self.auto),
                             (L('Load profile…', 'Загрузить профиль…'), self.load),
                             (L('Save profile…', 'Сохранить профиль…'), self.save)]:
            b = QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(action)
            bar.addWidget(b)
        layout.addLayout(bar)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels([L('Expression','Движение'), L('Mode','Тип'),
            L('Target','Морф или кость'), L('Amount','Амплитуда'), ''])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(40)
        self.table.setColumnWidth(0, 246)
        self.table.setColumnWidth(1, 150)
        self.table.horizontalHeader().setSectionResizeMode(2,QHeaderView.Stretch)
        self.table.setColumnWidth(3, 135)
        self.table.setColumnWidth(4, 44)
        layout.addWidget(self.table)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText(L('Apply', 'Применить'))
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.region.currentIndexChanged.connect(self.render)
        self.set_profile(rig.auto_profile(self.morphs) if profile is None else profile)

    def set_profile(self, profile):
        parsed = rig.validate_profile(profile, self.morphs, self.bones)
        self.rows = [dict(b) for b in parsed['bindings']]
        self.render()

    def draft(self):
        return rig.validate_profile(dict(version=1,bindings=[b for b in self.rows if b.get('target')]),
                                    self.morphs,self.bones)

    def render(self):
        self.table.setRowCount(0)
        for channel in rig.GROUPS[self.region.currentIndex()][2]:
            group = [b for b in self.rows if b['channel']==channel]
            if not group:
                group = [dict(channel=channel)]
                self.rows.extend(group)
            for row in group:
                self.append_row(row)
        self.update_status()

    def append_row(self, row):
        i = self.table.rowCount()
        self.table.insertRow(i)
        channel = row['channel']
        item = QTableWidgetItem(rig.channel_label(channel,self.ru))
        item.setToolTip(channel)
        self.table.setItem(i,0,item)
        mode, target = QComboBox(),QComboBox()
        amount = QDoubleSpinBox()
        amount.setKeyboardTracking(False)
        more = QPushButton('+')
        more.setAutoDefault(False)
        more.setToolTip(L('Add another target', 'Добавить назначение'))
        for j, widget in enumerate((mode,target,amount,more),1):
            self.table.setCellWidget(i,j,widget)
        mode.addItem('—','')
        if self.morphs:
            mode.addItem(L('Morph','Морф'),'morph')
        if self.bones:
            for k, label in [('rotation',L('Rotate','Поворот')),('location',L('Move','Смещение'))]:
                for axis in 'XYZ':
                    mode.addItem(label+' '+axis, k+axis)
        if row.get('kind'):
            mode.setCurrentIndex(mode.findData('morph' if row['kind']=='morph' else row['transform']+row['axis']))
        def sync():
            name = target.currentData()
            spec = mode.currentData()
            row.clear()
            row['channel'] = channel
            if spec:
                row.update(kind='morph' if spec=='morph' else 'bone',target=name,
                           amount=amount.value()/(1000 if spec.startswith('location') else 1))
                if spec!='morph':
                    row.update(transform=spec[:-1],axis=spec[-1])
            amount.setEnabled(bool(name))
            self.update_status()
        def rebuild(initial=False):
            spec=mode.currentData()
            key=spec if spec in ('','morph') else spec[:-1]
            old = row.get('target')
            scale = 1000 if key=='location' else 1
            limit=rig.AMOUNT_LIMITS.get(key,1)*scale
            with QSignalBlocker(target), QSignalBlocker(amount):
                target.clear()
                target.addItem('—',None)
                if spec:
                    for name in (self.morphs if key=='morph' else self.bones):
                        target.addItem(name, name)
                target.setCurrentIndex(max(0,target.findData(old)) if old else 0)
                target.setEnabled(bool(spec))
                amount.setDecimals(3 if key=='morph' else 2)
                amount.setSingleStep(.05 if key=='morph' else 1.)
                amount.setRange(-limit,limit)
                amount.setSuffix({'rotation':'°','location':L(' mm',' мм')}.get(key,''))
                amount.setValue(row.get('amount',1)*scale if initial else (15 if key=='rotation' else 1))
            amount.setEnabled(bool(target.currentData()))
            if not initial:
                sync()
        rebuild(True)
        mode.currentIndexChanged.connect(lambda _:rebuild())
        target.currentIndexChanged.connect(sync)
        amount.valueChanged.connect(sync)
        more.clicked.connect(lambda: self.add_target(channel))

    def add_target(self,channel):
        self.rows.append(dict(channel=channel))
        self.render()

    def update_status(self):
        n = len({b['channel'] for b in self.rows if b.get('target')})
        title = {'ic7': 'iClone 7', 'standard': 'CC Standard', 'extended': 'CC Extended'}.get(self.cc_kind)
        prefix = title + '  ·  ' if title else ''
        self.status.setText(prefix + L(f'{n}/52 channels assigned. Tongue movement is unavailable in MediaPipe.',
                                       f'Назначено каналов {n} из 52. MediaPipe не отслеживает движение языка.'))
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(n>0)

    def auto(self):
        # Fill empty slots without erasing any manual bindings.
        try:
            self.set_profile(rig.auto_profile(self.morphs, self.draft()))
        except ValueError as error:
            QMessageBox.warning(self, self.windowTitle(), str(error))

    def load(self):
        filename,_ = QFileDialog.getOpenFileName(self,L('Load profile','Загрузить профиль'),'','JSON (*.json)')
        if filename:
            try:
                self.set_profile(rig.load_profile(filename,self.morphs,self.bones))
            except (OSError,ValueError) as error:
                QMessageBox.warning(self,self.windowTitle(),str(error))

    def save(self):
        filename,_ = QFileDialog.getSaveFileName(self,L('Save profile','Сохранить профиль'),'face.json','JSON (*.json)')
        if filename:
            try:
                rig.save_profile(filename,self.draft())
            except (OSError,ValueError) as error:
                QMessageBox.warning(self,self.windowTitle(),str(error))

    def accept(self):
        try:
            self.result_profile = self.draft()
            if self.result_profile['bindings']:
                super().accept()
        except ValueError as error:
            QMessageBox.warning(self,self.windowTitle(),str(error))

