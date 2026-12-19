"""Layer editor shared by capture corrections and standalone animation."""
import time
from bisect import bisect_left
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFrame,
    QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget, QMessageBox, QPushButton, QSlider, QSpinBox,
    QVBoxLayout)

from .keyframe_timeline import Timeline
from .keyframe_view import KeyframeView
from .language import localized as L
from .preview_data import FrameArray
from .retarget import animation_layers as layers
from .retarget import contact_lock, pivot_layers
from .retarget.layer_weight import enabled as layer_enabled, weighted_layers, weight_at
from .retarget.file_paths import io_path
from .storage import atomic_json

STYLE = """
QDialog#keys, QFrame#strip { background: #101725; }
QFrame#panel { background: #172235; border: 1px solid #293852; border-radius: 8px; }
QDialog#keys QLabel, QDialog#keys QCheckBox { color: #d7e5f7; background: transparent; }
QDialog#keys QLabel#quiet { color: #98adc8; }
QDialog#keys QLabel#section { color: #83bdfc; font-weight: 600; }
QDialog#keys QLabel#title { font-size: 15px; font-weight: 700; color: #76ddce; }
QDialog#keys QPushButton, QDialog#keys QComboBox, QDialog#keys QDoubleSpinBox, QDialog#keys QSpinBox {
    background: #23324b; color: #e1ebff; border: 1px solid #354969; border-radius: 5px;
    min-height: 23px; padding: 2px 7px; }
QDialog#keys QPushButton:hover { background: #314868; border-color: #599be4; }
QDialog#keys QPushButton:pressed, QDialog#keys QPushButton:checked { background: #25528b; }
QDialog#keys QPushButton#tool:checked { background: #1c484e; color: #8cf6df; border-color: #47bbaa; }
QDialog#keys QPushButton#main { background: #5fdac4; color: #0c202a; font-weight: 600; border-color: #5fdac4; }
QDialog#keys QPushButton#main:hover { background: #97ecd8; }
QDialog#keys QPushButton#neural { background: #353568; color: #e5dcff; font-weight: 600; border-color: #776cc2; }
QDialog#keys QPushButton#neural:hover { background: #514491; }
QDialog#keys QPushButton:disabled { background: #182336; color: #728299; border-color: #26354d; }
QDialog#keys QListWidget { background: #0e1726; border: 1px solid #2b3a54;
    border-radius: 5px; outline: 0; color: #cddbf1; }
QDialog#keys QListWidget::item { padding: 5px; }
QDialog#keys QListWidget::item:selected { background: #25486d; color: #edfbff; }
QDialog#keys QSlider::groove:horizontal { height: 4px; background: #30425f; }
QDialog#keys QSlider::sub-page:horizontal { background: #61c2db; }
QDialog#keys QSlider::handle:horizontal { background: #8de6ed; width: 12px; margin: -4px 0; border-radius: 6px; }
"""


def _button(layout, label, slot, tip='', style=''):
    b = QPushButton(label)
    b.setAutoDefault(False)
    b.setObjectName(style)
    b.setToolTip(tip or label)
    b.clicked.connect(lambda: slot())
    layout.addWidget(b)
    return b


def _label(layout, text, style='quiet', stretch=0):
    label = QLabel(text)
    label.setTextFormat(Qt.PlainText)
    label.setObjectName(style)
    layout.addWidget(label, stretch)
    return label


def _row(layout):
    line = QHBoxLayout()
    line.setSpacing(6)
    layout.addLayout(line)
    return line


def _silent(widget, setter, value):
    blocked = widget.blockSignals(True)
    try:
        getattr(widget, setter)(value)
    finally:
        widget.blockSignals(blocked)


def _shortcut_guide(owner):
    dialog = QDialog(owner)
    dialog.setObjectName('keys')
    dialog.setWindowTitle(L('Keyframe Mode shortcuts', 'Горячие клавиши Keyframe Mode'))
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(18, 14, 18, 14)
    heading = _row(layout)
    _label(heading, '◆   KEYFRAME MODE', 'title', 1)
    _label(heading, L('Keyboard and mouse', 'Клавиатура и мышь'), 'quiet')
    columns = _row(layout)

    def panel(title, entries):
        frame = QFrame()
        frame.setObjectName('panel')
        columns.addWidget(frame, 1)
        body = QVBoxLayout(frame)
        body.setSpacing(9)
        _label(body, title, 'section')
        for key, action in entries:
            line = _row(body)
            _label(line, key, 'section').setMinimumWidth(127)
            _label(line, action, '', 1)
        body.addStretch()

    panel(L('VIEW AND TOOLS', 'ВИД И ИНСТРУМЕНТЫ'), [
        ('Q', L('Select a joint', 'Выбрать сустав')),
        ('W', L('Move hips, hands or feet', 'Сдвинуть таз, кисть или стопу')),
        ('E', L('Rotate on local axes', 'Повернуть по локальным осям')),
        (L('LMB', 'ЛКМ'), L('Pick a joint or drag a handle', 'Выбрать кость или тянуть за ось')),
        (L('W  ·  Center square', 'W  ·  Квадрат в центре'), L('Drag in the view plane', 'Тянуть в плоскости экрана')),
        (L('Click padlock', 'Клик по замку'), L('Release or pin the contact interval', 'Снять или вернуть фиксацию интервала')),
        (L('MMB', 'СКМ'), L('Use the last axis or plane', 'Повторить выбор оси или плоскости')),
        ('Shift', L('Fine adjustment during drag', 'Точная правка при перетаскивании')),
        ('Esc    /    G', L('Cancel drag  /  Repeat edit', 'Отменить жест  /  Повторить правку')),
        (L('Alt + LMB', 'Alt + ЛКМ'), L('Orbit', 'Вращать вид')),
        (L('Alt + MMB', 'Alt + СКМ'), L('Pan', 'Сдвинуть вид')),
        (L('Alt + RMB', 'Alt + ПКМ'), L('Dolly', 'Приблизить или отдалить')),
        ('F    /    A', L('Frame selection  /  Frame all', 'К выбору  /  Вписать всё'))])
    panel(L('POSES AND TIME', 'ПОЗЫ И ВРЕМЯ'), [
        ('S', L('Set an animation key', 'Поставить ключ анимации')),
        ('1 / 2', L('Copy pose / Paste pose on selected layer', 'Копировать позу / Вставить позу в выбранный слой')),
        ('3', L('Delete pose keys on selected layer at this frame', 'Удалить ключи позы выбранного слоя на этом кадре')),
        ('4', L('Key layer weight at 0%', 'Поставить ключ веса слоя 0%')),
        ('K    /    Delete', L('Key joint  /  Remove joint key', 'Ключ кости  /  Удалить ключ')),
        ('Shift + W', L('Key translation', 'Ключ перемещения')),
        ('Shift + E', L('Key rotation', 'Ключ поворота')),
        ('Space    /    Alt + V', L('Play or pause', 'Пуск или пауза')),
        (',    /    .', L('Previous or next key', 'Предыдущий или следующий ключ')),
        ('←    /    →', L('Back or forward one frame', 'На кадр назад или вперёд')),
        ('Alt + ,   /   Alt + .', L('Back or forward one frame', 'На кадр назад или вперёд')),
        ('Alt + Shift + V', L('Go to first frame', 'В начало')),
        ('Z    /    Ctrl + Z', L('Undo', 'Отменить')),
        ('Shift + Z   /   Ctrl + Y', L('Redo', 'Вернуть')),
        ('Ctrl + S', L('Save in scene', 'Сохранить в сцене'))])
    footer = _row(layout)
    _label(footer, L('Click a different joint while using W or E to keep the current tool.',
                     'В режиме W или E щёлкните другую кость, чтобы продолжить тем же инструментом.'), 'quiet', 1)
    _button(footer, L('Close', 'Закрыть'), dialog.accept, 'Esc')
    QShortcut(QKeySequence('F1'), dialog).activated.connect(dialog.accept)
    return dialog


def _track(layer, role, frame, xyz):
    # Replace tracks instead of mutating history, including on each mouse event.
    rows = list(layer['keys'].get(role, []))
    pos = bisect_left(rows, [frame])
    at = pos < len(rows) and rows[pos][0] == frame
    rows[pos:pos+int(at)] = [[frame, *xyz]] if xyz is not None else []
    if rows:
        layer['keys'][role] = rows
    else:
        layer['keys'].pop(role, None)


def _layer(name):
    return dict(name=name, mute=False, weight=1., keys={})


def _near_xyz(matrix, previous):
    """Unwrap Rz @ Ry @ Rx into the nearest continuous set of XYZ channels."""
    m = matrix
    c = np.hypot(m[0, 0], m[1, 0])
    y = np.degrees(np.arctan2(-m[2, 0], c))
    if c < 1.e-9:
        # At either pole only X - sign(Y)*Z is observable. Split the
        # correction between them instead of resetting one channel to zero.
        sign = np.sign(y)
        angle = np.degrees(np.arctan2(-m[1, 2], m[1, 1]))
        diff = (angle-previous[0]+sign*previous[2]+180.) % 360. - 180.
        return previous + [diff*.5, (y-previous[1]+180.) % 360. - 180., -sign*diff*.5]
    x = np.degrees(np.arctan2(m[2, 1], m[2, 2]))
    z = np.degrees(np.arctan2(m[1, 0], m[0, 0]))
    options = np.array([[x, y, z], [x+180., 180.-y, z+180.]])
    delta = (options-previous+180.) % 360. - 180.
    return previous + delta[np.argmin(np.sum(delta**2, axis=1))]


def _turn_key(start, direction, weight, previous, angle, step):
    """Rotate about the picked local ring, preserving full turns on repeat."""
    base = Rotation.from_euler('xyz', weight*start, degrees=True)
    nearby = weight*np.asarray(previous)
    count = max(1, int(np.ceil(abs(step)*weight/60.)))
    for j in range(count):
        delta = angle - step*((count-1-j)/count)
        turn = Rotation.from_rotvec(direction*np.deg2rad(weight*delta))
        nearby = _near_xyz((base*turn).as_matrix(), nearby)
    return np.clip(np.round(nearby/weight, 12), -1.e6, 1.e6).tolist()


def _file(w, title, ext, label):
    path, _ = QFileDialog.getSaveFileName(w, title, 'Fusion'+ext, label)
    if path and not path.lower().endswith(ext):
        path += ext
        if Path(path).exists() and QMessageBox.question(w, title, L('Replace file?', 'Заменить файл?')) != QMessageBox.Yes:
            return ''
    return path


class KeyframeEditor(QDialog):
    def __init__(self, owner, title, folder, asset, anchors, fps, profile, on_save, *, standalone, fresh):
        super().__init__(owner)
        self.setObjectName('keys')
        self.setWindowTitle('RGB Fusion    /    Keyframe Mode    /    '+title)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint)
        self.setStyleSheet(STYLE)
        self.standalone, self.on_save = standalone, on_save
        self.n, self.fps, self.anchors = anchors['frames'], fps, anchors
        self.roles = list(anchors['roles'])
        self.profile = deepcopy(profile) if profile else dict(version=1, layers=[])
        self.has_handle = Path(io_path(folder/'handle-preview.npy')).is_file()
        if 'contacts' not in self.profile:
            # Opening an existing authored pose stack must not change its result.
            enable = profile is None and (fresh or not standalone)
            self.profile['contacts'] = contact_lock.settings(fps, feet=enable, grip=enable)
        self.locks = self.profile['contacts']
        self.protected = False
        self.tool = 'rotate'
        self.advanced_mode = self.standalone
        self._drag = self._repeat = None
        self._pulse_pair = None
        if not self.profile['layers']:
            self.profile['layers'].append(_layer(L('Poses', 'Позы') if standalone else L('Correction', 'Правка')))
        self.idx, self.frame, self.role = 0, 0, 'Hips'
        self.stack, self.redo_stack = [], []
        self.dirty = fresh
        self.export_path = self.clipboard = self.frames = None
        self.playback = QTimer(self)
        self.playback.setTimerType(Qt.PreciseTimer)
        self.playback.timeout.connect(self.tick)
        self._layout(title)
        self.auto_transition.setChecked(standalone and fresh and profile is None)
        space = self.screen().availableGeometry()
        self.resize(min(1340, space.width()-55), min(840, space.height()-76))
        try:
            self.frames = FrameArray(io_path(folder/'preview-frames.npy'))
            self.view.load(folder, asset, anchors)
            self.sync()
        except Exception:
            self.release()
            raise

    @property
    def layer(self):
        return self.profile['layers'][self.idx]

    @property
    def channel(self):
        if self.layer.get('pivot'):
            return pivot_layers.MOVE if self.tool=='translate' else pivot_layers.TURN
        if self.ik.isChecked() and self.role == 'Hips':
            return 'Root'
        return self.role+'IK' if self.ik.isChecked() and self.role in contact_lock.ENDS else self.role

    def _layout(self, title):
        compact = self.screen().availableGeometry().height() < 810
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 5 if compact else 8, 12, 5 if compact else 10)
        root.setSpacing(4 if compact else 8)
        line = _row(root)
        _label(line, '◆   KEYFRAME MODE', 'title')
        _label(line, '    '+title, 'quiet', 1).setMinimumWidth(30)
        self.motions = _button(line, L('Motions…','Движения…'), self.browse_motions,
                               L('Motion library for animations without video',
                                 'Библиотека движений для анимации без видео'))
        self.motions.setEnabled(self.standalone)
        self.advanced = _button(line,L('Advanced','Дополнительно'),self.toggle_advanced)
        self.advanced.setCheckable(True)
        self.advanced.setChecked(self.advanced_mode)
        self.audit = _button(line, L('Motion Audit…','Проверка…'), self.audit_motion,
                             L('Review peaks and compare Pulse smoothing',
                               'Проверить пики и сравнить варианты сглаживания Pulse'), 'tool')
        _button(line, L('Shortcuts   F1', 'Клавиши   F1'), self.show_shortcuts)
        self.undo = _button(line, '↶', lambda: self.history(False), L('Undo', 'Отменить')+'   Ctrl+Z')
        self.redo = _button(line, '↷', lambda: self.history(True), L('Redo', 'Повторить')+'   Ctrl+Y')
        _button(line, L('Save', 'Сохранить'), self.save, 'Ctrl+S')
        if self.standalone:
            _button(line, L('Save as…', 'Сохранить как…'), self.portable, 'Fusion Keyframes')
        _button(line, L('Export FBX…', 'Экспорт FBX…'), self.export, style='main')
        center = _row(root)
        stage = QVBoxLayout()
        center.addLayout(stage, 1)
        locks = _row(stage)
        self.tools = {}
        for tool, label, tip in [
                ('select', L('Q  Select', 'Q  Выбор'), L('Pick joints without a manipulator', 'Выбор костей без манипулятора')),
                ('translate', L('W  Move · Full Body IK', 'W  Сдвиг · Full Body IK'),
                 L('Move a hand, foot or the root in world space', 'Перемещение кисти, стопы или корня по мировым осям')),
                ('rotate', L('E  Rotate', 'E  Поворот'), L('Rotate the selected joint locally', 'Вращение по локальным осям кости'))]:
            button = _button(locks, label, lambda t=tool: self.set_tool(t), tip, 'tool')
            button.setCheckable(True)
            self.tools[tool] = button
        self.ik = self.tools['translate']
        self.contact_label = _label(locks, L('    CONTACT LOCK','    КОНТАКТЫ'), 'section')
        self.feet = QCheckBox(L('Feet', 'Стопы'))
        self.grip = QCheckBox(L('Grip', 'Хват'))
        self.grip.setEnabled(self.has_handle)
        self.grip.setToolTip(L('Requires a Rod with a baked grip', 'Нужен перенос с хватом предмета Rod'))
        for box, key in ((self.feet, 'feet'), (self.grip, 'grip')):
            locks.addWidget(box)
            box.toggled.connect(lambda enabled, k=key: self.switch(k, enabled))
        locks.addStretch()
        self.pin_contact = _button(locks, L('Pin / release…', 'Закрепить / отпустить…'), self.edit_contact)
        self.view = KeyframeView(self)
        self.view.selected.connect(self.select)
        self.view.contactClicked.connect(self.toggle_contact_badge)
        self.view.manipulatorPressed.connect(self.pause)
        self.view.dragStarted.connect(self.begin_drag)
        self.view.dragCancelled.connect(self.undo_drag)
        self.view.dragFinished.connect(self.end_drag)
        self.view.dragged.connect(self.rotate)
        self.view.pivotPicked.connect(self.set_picked_pivot)
        self.view.planeDragged.connect(lambda delta: self.rotate(self.view.SCREEN, delta))
        stage.addWidget(self.view, 1)
        tools = _row(stage)
        self.notice = _label(tools, '', 'quiet', 1)
        self.notice.setMinimumWidth(20)
        self.props = _button(tools, L('Props…','Реквизит…'), self.edit_prop,
                             L('Choose a prop and key handoffs','Предмет, ведущая рука и перехваты'),'tool')
        self._camera_root = None
        if self.standalone:
            self.track_steps = QCheckBox(L('Follow', 'Следовать'))
            self.track_steps.setToolTip(L('Follow walking and running on the ground plane',
                                          'Перемещать камеру за персонажем при ходьбе и беге'))
            self.track_steps.setChecked(True)
            self.track_steps.toggled.connect(lambda _: self.show_frame(self.frame))
            tools.addWidget(self.track_steps)
        check = QCheckBox(L('Skeleton', 'Скелет'))
        check.setChecked(True)
        check.toggled.connect(self.view.set_skeleton)
        tools.addWidget(check)
        if self.has_handle:
            handle = QCheckBox(L('Handle', 'Рукоять'))
            handle.setChecked(True)
            handle.toggled.connect(self.view.set_handle)
            tools.addWidget(handle)
        _button(tools, L('F  Focus', 'F  К выбору'), self.view.frame_selected,
                L('Frame selected joint', 'Приблизить выбранный сустав'))
        _button(tools, L('A  All', 'A  Всё'), self.view.fit, L('Frame all', 'Вписать персонажа'))
        panel = QFrame()
        panel.setObjectName('panel')
        center.addWidget(panel)
        panel.setMinimumWidth(302)
        controls = QVBoxLayout(panel)
        controls.setSpacing(3 if compact else 7)
        if compact:
            controls.setContentsMargins(7, 5, 7, 5)
            stage.setSpacing(3)
        top = _row(controls)
        _label(top, L('LAYERS', 'СЛОИ'), 'section', 1)
        _button(top, L('+ Layer','+ Слой'), self.add, L('Add layer', 'Добавить слой'))
        self.up = _button(top, '↑', lambda: self.reorder(-1), L('Move up', 'Поднять слой'))
        self.down = _button(top, '↓', lambda: self.reorder(1), L('Move down', 'Опустить слой'))
        self.remove = _button(top, '−', self.delete, L('Delete layer', 'Удалить слой'))
        self.listing = QListWidget()
        self.listing.setMinimumHeight(57)
        self.listing.setToolTip(L('Double-click to rename', 'Двойной щелчок для переименования'))
        self.listing.currentRowChanged.connect(self.choose)
        self.listing.itemDoubleClicked.connect(self.rename)
        controls.addWidget(self.listing, 1)
        pivots=_row(controls)
        self.pivot_edit = _button(pivots, L('IK Pivot +', 'IK-пивот +'), self.edit_pivot,
                        L('Add a correction layer that moves a point on a hand, foot, or held prop.',
                          'Добавить слой для правки точки на кисти, стопе или удерживаемом предмете.'), 'tool')
        self.pivot_pick = _button(pivots, L('Pick on prop','Точка на модели'), self.toggle_pivot_pick,
                           L('Click the visible prop surface to place the pivot',
                             'Кликни по поверхности реквизита, чтобы поставить пивот'), 'tool')
        self.pivot_pick.setCheckable(True)
        mix = _row(controls)
        self.mute = QCheckBox(L('Mute', 'Выкл.'))
        self.mute.toggled.connect(self.toggle)
        mix.addWidget(self.mute)
        self.weight = QSlider(Qt.Horizontal)
        self.weight.setRange(0, 100)
        self.weight.setToolTip(L('Layer weight. With weight keys, the slider edits the current frame.',
                                 'Вес слоя. С ключами веса ползунок меняет текущий кадр.'))
        self.weight.sliderPressed.connect(self.record)
        self.weight.sliderReleased.connect(self.finish_blend)
        self.weight.valueChanged.connect(self.blend)
        mix.addWidget(self.weight, 1)
        self.percent = _label(mix, '100 %')
        self.percent.setMinimumWidth(46)
        envelope = _row(controls)
        _button(envelope, '0%', lambda: self.set_weight_key(0), L('Key 0% on this frame (4)','Ключ 0% на этом кадре (4)'))
        self.weight_key = _button(envelope, L('Key weight','Ключ веса'), self.set_weight_key)
        self.weight_key.setCheckable(True)
        _button(envelope, '100%', lambda: self.set_weight_key(100), L('Key 100% on this frame','Ключ 100% на этом кадре'))
        self.weight_erase = _button(envelope, '×', self.erase_weight_key, L('Delete weight key here','Удалить ключ веса на этом кадре'))
        self.detail_widgets=[self.audit,self.contact_label,self.feet,self.grip,self.pin_contact,
                             self.up,self.down,self.remove,self.motions]
        transition = _row(controls)
        self.neural = _button(transition, L('Neural transition', 'Нейропереход'), self.generate,
                L('Generate a separate layer between two or more keyed poses',
                  'Постройте две разные позы на слое, чтобы создать переход на новом слое'), 'neural')
        self.auto_transition = QCheckBox(L('Auto', 'Авто'))
        self.auto_transition.setToolTip(L(
            'Create the first neural layer when S keys a second pose on the only layer',
            'Создать нейропереход после второй позы по S, пока в анимации один слой'))
        transition.addWidget(self.auto_transition)
        self.auto_transition.setVisible(self.standalone)
        self.physics = QCheckBox(L('Dynamics', 'Физика'))
        self.physics.setChecked(True)
        self.physics.setToolTip(L('Add weight transfer, foot lift, anticipation and follow-through',
                                  'Добавить перенос веса, подъём стопы, упреждение и инерцию'))
        self.physics.toggled.connect(self.transition_options)
        transition.addWidget(self.physics)
        self.detail_widgets += [self.neural,self.physics]
        if self.standalone:
            steps = _row(controls)
            steps_label = _label(steps, L('Steps', 'Шаги'), 'section')
            self.locomotion = QComboBox()
            self._draft_steps = 'auto'
            for mode, text in [('auto', L('Auto', 'Авто')), ('walk', L('Walk', 'Ходьба')),
                               ('run', L('Run', 'Бег')), ('off', L('Off', 'Выкл.'))]:
                self.locomotion.addItem(text, mode)
            self.locomotion.setToolTip(L(
                'Enable Dynamics and press S. Go to a later frame, move the hips with W and press S again. '
                'Auto picks walking or running from the distance and duration. Changing this setting rebuilds the transition.',
                'Включите «Физику» и нажмите S. Перейдите на другой кадр, переместите таз с помощью W и снова нажмите S. '
                '«Авто» выбирает ходьбу или бег по расстоянию и времени. Смена режима пересчитывает переход.'))
            steps.addWidget(self.locomotion, 1)
            self.gait_status = _label(steps, '', 'section')
            self.detail_widgets += [steps_label,self.locomotion,self.gait_status]
            self.locomotion.currentIndexChanged.connect(self.transition_options)
        self.axis_title = _label(controls, '', 'section')
        self.local = QCheckBox(L('Local edit  ·  ± 0.3 s', 'Локальная правка  ·  ± 0,3 с'))
        self.local.setToolTip(L('Add zero keys around the first edit on each channel',
                                'При первой правке кости поставить нулевые ключи по краям интервала'))
        self.local.setChecked(False)
        if not self.standalone:
            controls.addWidget(self.local)
            self.detail_widgets.append(self.local)
        self.bone = QComboBox()
        for role in ['Root']+[r for r in self.roles if r!='Root']:
            name = self.anchors['names'][self.anchors['roles'][role]]
            self.bone.addItem(role if role!='Root' else L('Root   ·   Translate', 'Root   ·   Перемещение'), role)
            self.bone.setItemData(self.bone.count()-1, name, Qt.ToolTipRole)
        self.bone.currentIndexChanged.connect(lambda _: self.select(self.bone.currentData()))
        controls.addWidget(self.bone)
        self.detail_widgets.append(self.axis_title)
        self.axes = []
        for i, color in enumerate(('#ff858d', '#72e1a3', '#7db6ff')):
            line = _row(controls)
            lab = _label(line, '  '+'XYZ'[i]+'  ')
            lab.setStyleSheet('QDialog#keys QLabel#quiet { color:'+color+'; font-weight: 700; }')
            spin = QDoubleSpinBox()
            spin.setDecimals(2)
            spin.setRange(-1.e6, 1.e6)
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(lambda val, axis=i: self.changed(axis, val))
            self.axes.append(spin)
            line.addWidget(spin, 1)
            zero=_button(line, '↺', lambda i=i: self.changed(i, 0.), L('Zero axis','Обнулить ось'))
            self.detail_widgets.extend((lab,spin,zero))
        line = _row(controls)
        self.key_selected = _button(line, L('Key joint', 'Ключ кости'), self.key_joint, 'K')
        self.erase = _button(line, L('Delete key', 'Удалить ключ'), self.erase_key, 'Del')
        line = _row(controls)
        self.copy = _button(line, L('Copy pose', 'Копировать позу'), self.copy_pose, '1')
        self.paste = _button(line, L('Paste pose', 'Вставить позу'), self.paste_pose, '2')
        self.paste.setEnabled(False)
        self.detail_widgets += [self.copy,self.paste,self.key_selected,self.erase]
        self.key_all = _button(controls, L('Set Key', 'Поставить ключ'), self.key_button,
                L('Key the pose and selected contact state (S)', 'Ключ позы и выбранного замка (S)'), 'main')
        transport = _row(root)
        _label(transport, f'{self.fps:g} FPS     /     {self.n/self.fps:.2f} s', 'section')
        transport.addStretch()
        _button(transport, '│◀', lambda: self.seek(0), L('First frame', 'В начало')+'   Alt+Shift+V')
        _button(transport, '◀ ◆', lambda: self.skip(-1), L('Previous key', 'Предыдущий ключ')+'   ,')
        self.play = _button(transport, '▶', self.run, L('Play / pause', 'Пуск / пауза')+'   Space / Alt+V')
        self.play.setMinimumWidth(56)
        _button(transport, '◆ ▶', lambda: self.skip(1), L('Next key', 'Следующий ключ')+'   .')
        _button(transport, '▶│', lambda: self.seek(self.n-1), L('Last frame', 'В конец'))
        transport.addStretch()
        self.counter = QSpinBox()
        self.counter.setRange(1, self.n)
        self.counter.setKeyboardTracking(False)
        self.counter.valueChanged.connect(lambda i: self.seek(i-1))
        transport.addWidget(self.counter)
        _label(transport, '/   '+str(self.n))
        self.timeline = Timeline(self.n)
        self.timeline.seek.connect(self.seek)
        self.timeline.moved.connect(self.move_keys)
        self.timeline.weightMoved.connect(self.move_weight_key)
        self.timeline.contact.connect(self.select)
        self.timeline.auditPeak.connect(self.go_to_peak)
        root.addWidget(self.timeline)
        for editor in self.findChildren(QLineEdit):
            editor.installEventFilter(self)
        for key, action in [('1', self.copy_pose), ('2', self.paste_pose),
                            ('3', self.erase_layer_pose_keys), ('4', lambda: self.set_weight_key(0))]:
            for binding in [key, 'Num+'+key]:
                shortcut = QShortcut(QKeySequence(binding), self)
                shortcut.setAutoRepeat(False)
                shortcut.activated.connect(lambda action=action: action() if self.view.last is None else None)
        layout_keys = dict(zip('QWEGFAKSVZY,.', 'ЙЦУПАФЛЫМЯНБЮ'))
        for key, slot in [('Ctrl+Z', self.undo.click), ('Ctrl+Y', self.redo.click), ('Ctrl+S', self.save),
                          ('F1', self.show_shortcuts),
                          ('Z', self.undo.click), ('Shift+Z', self.redo.click),
                          ('Shift+W', lambda: self.key_transform(True)), ('Shift+E', lambda: self.key_transform(False)),
                          ('Alt+V', self.run), ('Alt+Shift+V', lambda: self.seek(0)),
                          (',', lambda: self.skip(-1)), ('.', lambda: self.skip(1)),
                          ('Alt+,', lambda: self.seek(self.frame-1)), ('Alt+.', lambda: self.seek(self.frame+1)),
                          ('Space', self.run), ('K', self.key_joint), ('S', self.key_button),
                          ('Q', lambda: self.set_tool('select')), ('W', lambda: self.set_tool('translate')),
                          ('E', lambda: self.set_tool('rotate')), ('G', self.repeat_transform),
                          ('F', self.view.frame_selected), ('A', self.view.fit),
                          ('Delete', self.erase_key), ('Left', lambda: self.seek(self.frame-1)),
                          ('Right', lambda: self.seek(self.frame+1))]:
            # Keep the physical keys reachable with the Russian layout active.
            prefix, sep, letter = key.rpartition('+')
            russian = layout_keys.get(letter)
            for binding in [key, prefix+sep+russian] if russian else [key]:
                shortcut = QShortcut(QKeySequence(binding), self)
                shortcut.activated.connect(lambda action=slot: action() if self.view.last is None else None)

    def eventFilter(self, watched, event):
        if (isinstance(watched, QLineEdit) and event.type() == QEvent.ShortcutOverride
                and event.key() in (Qt.Key_1, Qt.Key_2, Qt.Key_3, Qt.Key_4)
                and event.modifiers() in (Qt.NoModifier, Qt.KeypadModifier)):
            event.accept()
            return True
        return super().eventFilter(watched, event)

    def toggle_advanced(self):
        self.advanced_mode=self.advanced.isChecked()
        self.sync()

    def key_button(self):
        if self.advanced_mode or self.standalone or self.layer.get('pivot'):
            self.key_pose(with_contact=True)
            return
        current=self.layer['keys']
        edited={r:layers.value(self.layer,r,self.frame) for r in current if current[r]}
        if edited:
            self.key_pose(edited, with_contact=True)
        else:
            self.key_joint(with_contact=True)

    def show_shortcuts(self):
        self.pause()
        guide = _shortcut_guide(self)
        try:
            guide.exec()
        finally:
            guide.deleteLater()
            self.view.setFocus(Qt.ShortcutFocusReason)

    def follow(self):
        stack = self.profile['layers']
        if self.idx+1 < len(stack) and stack[self.idx+1].get('follows_previous') is True:
            return stack[self.idx+1]

    def linked_transition(self):
        return self.layer if self.layer.get('follows_previous') else self.follow()

    def transition(self, source, dynamics, mode='off'):
        from .keyframe_motion import generate
        if source.get('weight_keys'):
            # Bake the generator at full strength. The linked layer follows
            # the source envelope at playback, without double attenuation.
            source={k:v for k,v in source.items() if k!='weight_keys'}
            source['weight']=1.
        result = generate(source, self.fps)
        gaits = []
        if dynamics:
            from .keyframe_dynamics import enhance
            from .keyframe_response import predict
            enhance(source, self.fps, result, self.anchors, self.frames, self.locks, predict)
            if self.standalone and mode != 'off':
                from .keyframe_locomotion import apply
                gaits = apply(source, self.fps, result, self.anchors, self.frames, self.profile, mode)
        result['dynamics'] = dynamics
        if self.standalone:
            result.update(locomotion=mode, gaits=gaits)
        return result

    @staticmethod
    def _replace_transition(linked, result):
        # Preserve the animator's name, weight, mute state and undo snapshots.
        for field in ('keys', 'dynamics', 'locomotion', 'gaits'):
            if field in result:
                linked[field] = result[field]

    def transition_options(self):
        linked = self.linked_transition()
        enabled = self.physics.isChecked()
        mode = self.locomotion.currentData() if self.standalone else 'off'
        if linked is None:
            if self.standalone:
                self._draft_steps = mode
                self.locomotion.setEnabled(enabled)
            return
        source = self.profile['layers'][self.idx-1] if linked is self.layer else self.layer
        try:
            result = self.transition(source, enabled, mode)
        except Exception as exc:
            self.sync()
            QMessageBox.warning(self, 'Keyframe Mode', str(exc))
            return
        self.record()
        self._replace_transition(linked, result)
        self.sync()

    def _rebuild(self, source, linked):
        # Existing takes without a locomotion choice keep the old interpolation.
        result = self.transition(source, linked.get('dynamics', False), linked.get('locomotion', 'off'))
        self._replace_transition(linked, result)

    def update_transition(self):
        following = self.follow()
        if following is not None:
            self._rebuild(self.layer, following)

    def contacts_changed(self):
        stack = self.profile['layers']
        for i, layer in enumerate(stack):
            if layer.get('follows_previous') and layer.get('dynamics'):
                self._rebuild(stack[i-1], layer)
        self.sync()

    def invalidate_pivots(self):
        present=any(layer.get('pivot') or layer.get('weight_keys') for layer in self.profile['layers'])
        if present or self.anchors.get('_pivot_editor'):
            for key in ('_fall','_release_blend','_prop_control','_pivot_limit'):
                self.anchors.pop(key,None)
        self.anchors['_pivot_editor']=present

    def edited(self):
        self.invalidate_pivots()
        # A manual edit to the generated track makes it independent. Never
        # overwrite the animator's work on a later change to the original.
        if self.layer.pop('follows_previous', None):
            self.sync()
            return
        self.update_transition()
        if self.standalone and self._drag is None:
            self.contact_bands()
        self.refresh()

    def edit_prop(self):
        from .prop_ui import edit
        self.pause()
        edit(self)

    def browse_motions(self):
        if self.standalone:
            from .motion_library import browse
            self.pause()
            browse(self)

    def go_to_peak(self, frame, role):
        self.seek(frame)
        self.select(role)

    def audit_motion(self):
        from .motion_audit_ui import AuditDialog
        self.pause()
        dialog = AuditDialog(self)
        try:
            dialog.exec()
            if dialog.result is None:
                return
            result = dialog.result
            if dialog.apply_layer:
                self.record()
                self.idx = len(self.profile['layers'])
                self.profile['layers'].append(result['layer'])
                self._pulse_pair = (self.layer,result['before'],result['after'])
                self.sync()
                self.timeline.set_audit(result['after'])
            else:
                self.timeline.set_audit(result['before'])
            if dialog.peak:
                self.go_to_peak(dialog.peak['frame'],dialog.peak['role'])
        finally:
            dialog.shutdown()
            dialog.deleteLater()

    def record(self):
        self.pause()
        self.timeline.set_audit(None)
        self._pulse_pair = None
        self.stack.append(self.snapshot())
        self.stack = self.stack[-50:]
        self.redo_stack.clear()
        self.undo.setEnabled(True)
        self.redo.setEnabled(False)
        self.dirty = True

    def snapshot(self):
        # Track lists are immutable once in history, so long takes are shared.
        return ([dict(l, keys=l['keys'].copy()) for l in self.profile['layers']], self.idx, self.frame,
                self.role, deepcopy(self.locks), self.tool, deepcopy(self.profile.get('prop')))

    def restore_snapshot(self, snapshot):
        self.timeline.set_audit(None)
        self._pulse_pair = None
        self.profile['layers'], self.idx, self.frame, self.role, self.locks, self.tool, prop = snapshot
        if prop is None:
            self.profile.pop('prop',None)
        else:
            self.profile['prop'] = prop
        self.profile['contacts'] = self.locks
        self.sync()

    def history(self, forward):
        self.pause()
        source, target = (self.redo_stack, self.stack) if forward else (self.stack, self.redo_stack)
        if source:
            target.append(self.snapshot())
            self.dirty = True
            self.restore_snapshot(source.pop())

    def contact_bands(self):
        plan = contact_lock.plan(self.anchors, self.locks)
        if self.standalone:
            plan = contact_lock.gait_bands(plan, self.profile, self.n)
            self.track_steps.setVisible(any(l.get('gaits') and layer_enabled(l)
                                            for l in self.profile['layers']))
            gaits = (self.linked_transition() or {}).get('gaits', ())
            labels = [self.locomotion.itemText(self.locomotion.findData(g)) for g in dict.fromkeys(gaits)]
            self.gait_status.setText(' + '.join(labels) if self.locomotion.currentData() == 'auto' else '')
        prop = self.profile.get('prop')
        if prop:
            from .retarget.prop_motion import timing
            weights = timing(self.anchors,prop,self.fps)
            plan = dict(plan)
            for j,h in enumerate(contact_lock.HANDS):
                grip = weights[:,j].copy()
                for a,b,target in self.locks['edits'].get(h, ()):
                    if target is None:
                        grip[a:b] = 0.
                plan[h] = (None,None,grip)
        self.timeline.contacts(plan)
        self.timeline.set_contact_keys(self.locks.get('keys', {}))

    def sync(self):
        self.invalidate_pivots()
        self.sync_tools()
        _silent(self.feet, 'setChecked', self.locks['feet'])
        prop = self.profile.get('prop')
        self.grip.setEnabled(self.has_handle and prop is None)
        _silent(self.grip, 'setChecked', bool(prop) or (self.has_handle and self.locks['grip']))
        self.grip.setToolTip(L('Grip controlled by Props','Хват задаётся в окне «Реквизит»') if prop
                             else L('Requires a Rod with a baked grip','Нужен перенос с хватом предмета Rod'))
        self.undo.setEnabled(bool(self.stack))
        self.redo.setEnabled(bool(self.redo_stack))
        self.up.setEnabled(self.idx > 0)
        self.down.setEnabled(self.idx+1 < len(self.profile['layers']))
        self.remove.setEnabled(len(self.profile['layers']) > 1)
        self.listing.blockSignals(True)
        self.listing.clear()
        for i, layer in enumerate(self.profile['layers']):
            mark = '○' if layer['mute'] else '↳' if layer.get('follows_previous') else '◆'
            self.listing.addItem(f"{mark}    {i+1:02}     {layer['name']}")
        self.listing.setCurrentRow(self.idx)
        self.listing.blockSignals(False)
        _silent(self.mute, 'setChecked', self.layer['mute'])
        self.update_weight_controls(self.frame)
        linked = self.linked_transition()
        self.auto_transition.setVisible(self.advanced_mode and self.standalone and len(self.profile['layers']) == 1)
        if linked:
            _silent(self.physics, 'setChecked', linked.get('dynamics', False))
        if self.standalone:
            mode = linked.get('locomotion', 'off') if linked else self._draft_steps
            _silent(self.locomotion, 'setCurrentIndex', self.locomotion.findData(mode))
            self.locomotion.setEnabled(self.physics.isChecked())
        self.contact_bands()
        pivot = self.layer.get('pivot')
        self.pivot_edit.setText(L('Edit IK Pivot…','Настроить IK-пивот…') if pivot else L('IK Pivot +','IK-пивот +'))
        for control in self.detail_widgets:
            control.setVisible(self.advanced_mode)
        self.motions.setVisible(self.advanced_mode and self.standalone)
        self.bone.setVisible(self.advanced_mode and not pivot)
        self.pivot_edit.setVisible(self.advanced_mode or bool(pivot))
        self.key_selected.setText(L('Key track','Ключ дорожки') if pivot else L('Key joint','Ключ кости'))
        self.neural.setEnabled(not pivot)
        self.neural.setText(L('Rebuild transition', 'Пересчитать переход') if linked else
                            L('Neural transition', 'Нейропереход'))
        self.select(self.role)

    def switch(self, key, enabled):
        self.record()
        self.locks[key] = enabled
        self.contacts_changed()

    def edit_contact(self):
        from .keyframe_contacts import interval
        self.pause()
        choice = interval(self, self.role, self.frame, self.n, self.locks)
        if choice:
            self.set_contact(*choice)

    def toggle_contact_badge(self, role):
        if role not in contact_lock.ENDS:
            return
        if role in self.view.released:
            mode = 'auto' if self.profile.get('prop') and role in contact_lock.HANDS else 'pin'
        elif role in self.view.locked:
            mode = 'free'
        else:
            return
        self.record()
        self.put_contact_key(role, mode)
        self.role = role
        self.contacts_changed()

    def put_contact_key(self, role, mode):
        index = self.anchors['roles'][role]
        pose = self.view.pose[index] @ self.anchors['bind'][index] if mode == 'pin' else None
        contact_lock.key(self.locks, role, self.frame, self.n, mode, pose)

    def selected_contact_state(self):
        role = self.layer.get('pivot', {}).get('target', self.role)
        if role in self.view.released:
            return role, 'free'
        if role in self.view.locked:
            manual = any(a <= self.frame < b and target is not None
                         for a,b,target in self.locks['edits'].get(role, ()))
            return role, 'pin' if manual else 'auto'
        return None

    def set_contact(self, role, start, stop, mode):
        index = self.anchors['roles'][role]
        pose = self.view.pose[index] @ self.anchors['bind'][index]
        self.record()
        contact_lock.override(self.locks, role, start, stop, mode, pose)
        keys = self.locks.get('keys', {})
        if role in keys:
            keys[role] = [[f,s] for f,s in keys[role] if not start <= f < stop]
            if not keys[role]:
                keys.pop(role)
        self.role = role
        self.contacts_changed()

    def choose(self, idx):
        if idx >= 0:
            self.idx = idx
            self.view.set_pivot_pick(False)
            self.sync()

    def sync_tools(self):
        for name, button in self.tools.items():
            _silent(button, 'setChecked', self.tool == name)
        self.view.set_tool(self.tool)

    def set_tool(self, tool):
        if self.view.last is not None:
            self.sync_tools()
            return
        self.tool = tool
        self.sync_tools()
        self.select('Hips' if self.role == 'Root' and tool == 'rotate' else self.role)
        self.view.setFocus(Qt.ShortcutFocusReason)

    def select(self, role):
        if self.view.active is not None and role != self.role:
            _silent(self.bone, 'setCurrentIndex', self.bone.findData(self.role))
            return
        self.role = role
        _silent(self.bone, 'setCurrentIndex', self.bone.findData(role))
        linear = self.channel == 'Root' or self.channel in contact_lock.IK or self.channel==pivot_layers.MOVE
        pivot = self.layer.get('pivot')
        self.axis_title.setText((L('PIVOT POSITION / WORLD AXES','ПИВОТ: ПОЗИЦИЯ / МИРОВЫЕ ОСИ') if linear
                                 else L('PIVOT ROTATION / WORLD AXES','ПИВОТ: ВРАЩЕНИЕ / МИРОВЫЕ ОСИ')) if pivot
                                else L('ROOT  /  WORLD AXES', 'ROOT  /  МИРОВЫЕ ОСИ') if self.channel == 'Root'
                                else L('POSITION  /  WORLD AXES', 'СМЕЩЕНИЕ  /  МИРОВЫЕ ОСИ') if linear
                                else L('JOINT  /  LOCAL AXES', 'КОСТЬ  /  ЛОКАЛЬНЫЕ ОСИ'))
        for axis in self.axes:
            axis.setSuffix(L(' cm', ' см') if linear else '°')
        self.refresh()

    def refresh(self):
        self.timeline.tracks(self.layer, self.channel)
        self.show_frame(self.frame)

    def show_frame(self, frame):
        self.frame = frame
        _silent(self.counter, 'setValue', frame+1)
        self.update_weight_controls(frame)
        self.timeline.frame = frame
        self.timeline.update()
        self.erase.setEnabled(frame in self.timeline.keys[1])
        goals = {}
        pose = layers.preview_frame(self.frames[frame], frame, self.anchors, self.profile, goals)
        tracks = self.timeline.contact_plan
        active = {r for r,t in tracks.items() if t[2][frame] > 0.}
        prop = self.profile.get('prop')
        released = {role for role in self.locks['edits']
                    if contact_lock.released(self.locks, role, frame)}
        self.view.set_locked(active, released)
        self.view.set_handle_lock(self.locks['grip'])
        self.view.prop = (self.anchors,prop) if prop else None
        track = tracks.get(self.role)
        self.protected = self.role in active and (self.role in contact_lock.HANDS or self.channel not in contact_lock.IK
                                                 or (len(track)>3 and track[3][frame]))
        finger = contact_lock.grip_fingers(self.role, frame, self.anchors, self.locks)
        if prop:
            finger |= any(self.role!=h and self.role.startswith(h) and h in active for h in contact_lock.HANDS)
            if self.role in contact_lock.HANDS and prop['motion'] in ('follow','video'):
                self.protected = False
        self.protected = self.protected or finger
        pivot = self.layer.get('pivot')
        pivot_point = None
        if pivot:
            target=pivot['target']
            pivot_point=pivot_layers.world_point(pivot,pose,self.anchors,prop,frame)
            self.protected=(pivot_point is None or
                            target in pivot_layers.protected_hands(self.anchors,self.profile,frame) or
                            any(a<=frame<b and m is not None
                                for a,b,m in self.locks['edits'].get(target,())))
        self.view.pivot_point = pivot_point
        picking=bool(pivot and pivot['target']=='Prop' and pivot_point is not None)
        self.pivot_pick.setVisible(picking)
        if not picking and self.view.picking_pivot:
            self.view.set_pivot_pick(False)
        _silent(self.pivot_pick,'setChecked',self.view.picking_pivot)
        self.view.set_editable(not self.protected)
        for editor, value in zip(self.axes, layers.value(self.layer, self.channel, frame)):
            _silent(editor, 'setValue', value)
            editor.setEnabled(not self.protected)
        self.view.set_pose(pose, frame, self.role)
        if self.standalone and self._drag is None:
            if self.track_steps.isHidden() or not self.track_steps.isChecked():
                self._camera_root = None
            else:
                # Translate the orbit pivot with the character. Preserve user
                # pans, distance and angle, and never move the camera mid-drag.
                root = self.view.joints[self.anchors['roles']['Root'], [0,2]]
                if self._camera_root is None:
                    self.view.center[[0,2]] = root
                else:
                    self.view.center[[0,2]] += root-self._camera_root
                self._camera_root = root
        residual = 0.
        for role, point in goals.items():
            i = self.anchors['roles'][role]
            actual = pose[i, :3] @ self.anchors['bind'][i, :, 3]
            residual = max(residual, np.linalg.norm(actual-point)*1000)
        if pivot:
            if self.view.picking_pivot:
                msg=L('Click a point on the prop • Right click cancels',
                      'Кликни по точке на предмете • правая кнопка отменяет')
            elif pivot_point is None:
                msg=L('This pivot needs a supported prop still held in the hand.',
                      'Этот пивот доступен, пока поддерживаемый предмет удерживается рукой.')
            elif self.protected:
                msg=L('This point is pinned. Release the contact or use a Prop pivot for a grip.',
                      'Точка закреплена. Освободи контакт или используй пивот предмета для хвата.')
            elif self.layer['mute'] or not self.active_weight():
                msg=L('The selected layer is muted.', 'Слой выключен.')
            elif pivot['target']=='Prop' and self.anchors.get('_pivot_limit',1.) < .999:
                msg=L('Prop movement limited to keep the grip in reach.',
                      'Ход предмета ограничен, чтобы сохранить хват.')
            elif residual > 3.:
                msg=L('IK target is out of reach by ','Цель IK вне досягаемости на ')+f'{residual:.1f} mm'
            else:
                msg=L('W Move pivot • E Rotate around pivot • K Key current track',
                      'W двигать пивот • E вращать вокруг пивота • K поставить ключ')
        elif residual > 3.:
            msg = L('IK  ·  Target out of reach by ', 'IK  ·  Цель недостижима на ')+f'{residual:.1f} '+L('mm','мм')
        elif prop and self.protected and (finger or self.role in contact_lock.HANDS):
            msg = L('Prop controls this grip. Change hands in Props.',
                    'Хват задан в окне «Реквизит». Там можно сменить руку.')
        elif finger:
            msg = L('Automatic grip. Release the hand interval to rotate this finger.',
                    'Автохват. Для поворота пальца освободите кисть на этом интервале.')
        elif self.protected and self.role in contact_lock.FEET and (len(track) == 3 or not track[3][frame]):
            msg = L('Foot planted. Use Full Body IK to move it.', 'Стопа на опоре. Для перемещения включите Full Body IK.')
        elif self.protected:
            msg = L('Pinned. Release this interval to move the joint.', 'Сустав закреплён. Освободите интервал для правки.')
        elif self.layer['mute'] or not self.active_weight():
            msg = L('The selected layer is muted.', 'Выбранный слой отключён.')
        elif self.tool == 'select':
            msg = L('Pick a joint   ·   W Move   ·   E Rotate   ·   F Focus',
                    'Выберите сустав   ·   W Сдвиг   ·   E Поворот   ·   F К выбору')
        elif self.tool == 'translate' and self.channel == 'Root':
            msg = L('Move Root in cm   ·   E Rotate hips', 'Сдвиг Root в см   ·   E Поворот таза')
        elif self.channel in contact_lock.IK:
            msg = L('IK  ·  Drag an axis to move the joint', 'IK  ·  Тяните за стрелку, чтобы переместить сустав')
        elif self.tool == 'translate':
            msg = L('W moves hips, hands and feet. Press E to rotate this joint.',
                    'W перемещает таз, кисти и стопы. E — вращение этой кости.')
        elif self.role == 'Root':
            msg = L('W Move Root   ·   E Rotate hips', 'W Сдвиг Root   ·   E Поворот таза')
        elif prop:
            msg = L('Space to play   ·   Change grip in Props', 'Пробел — просмотр   ·   Смена хвата в окне «Реквизит»')
        elif self.standalone and not self.layer['keys']:
            msg = L('Press S for the first pose. Change frame, pose the joints and press S again.',
                    'S — первая поза. Смените кадр, поверните кости и снова нажмите S.')
        else:
            msg = L('Alt + LMB Orbit   ·   Alt + MMB Pan   ·   Alt + RMB Dolly',
                    'Alt + ЛКМ Орбита   ·   Alt + СКМ Сдвиг   ·   Alt + ПКМ Наезд')
        self.notice.setText(msg)

    def ring_direction(self, axis):
        if self.layer.get('pivot'):
            e=np.asarray(layers.value(self.layer,pivot_layers.TURN,self.frame))
            basis=Rotation.from_euler('xyz',e*(self.active_weight() or 1.),degrees=True)
            return basis.inv().apply(np.eye(3)[axis])
        # Recover the visible ring in the active layer's local basis.
        # The preview also includes later layers and contact IK. Cancel
        # inherited motion using the actual parent in the skin palette.
        w = self.view
        i = w.roles[self.role]
        parent = w.parents[i]
        raw = self.frames[self.frame]
        basis = raw[i, :3, :3] @ w.bind[i, :3, :3]
        if parent >= 0:
            basis = w.pose[parent, :3, :3] @ np.linalg.solve(raw[parent, :3, :3], basis)
        for layer in list(weighted_layers(self.profile))[:self.idx+1]:
            mix=weight_at(layer,self.frame)
            if not layer['mute'] and mix and self.role in layer['keys']:
                angles = np.asarray(layers.value(layer, self.role, self.frame))*mix
                basis = basis @ Rotation.from_euler('xyz', angles, degrees=True).as_matrix()
        direction = np.linalg.solve(basis, w.world[i, :3, axis])
        direction /= np.linalg.norm(direction)
        direction[np.abs(direction) < 1.e-6] = 0.  # Float32 preview noise at Euler poles.
        return direction / np.linalg.norm(direction)

    def begin_drag(self):
        if self.protected:
            return
        if self.view.active is not None:
            # Keep redo and the oldest undo entry intact if Escape cancels the gesture.
            self._drag = (self.stack.copy(), self.redo_stack.copy(), self.dirty, self.timeline.audit, self._pulse_pair)
            self._drag_delta = 0.
            self._drag_axis = self.view.active[0]
            if self.tool == 'rotate':
                self._drag_start = np.asarray(layers.value(self.layer, self.channel, self.frame))
                self._drag_direction = self.ring_direction(self._drag_axis)
        self.record()

    def undo_drag(self):
        if self._drag is not None:
            before = self.stack[-1]
            self.stack, self.redo_stack, self.dirty, audit, pair = self._drag
            self._drag = None
            self.restore_snapshot(before)
            self.timeline.set_audit(audit)
            if pair:
                self._pulse_pair = (self.profile['layers'][-1],pair[1],pair[2])

    def end_drag(self):
        if self._drag is not None:
            if np.linalg.norm(self._drag_delta) < 1.e-7:
                self.undo_drag()
                return
            self._repeat = (self.tool, self._drag_axis, self._drag_delta)
            self._drag = None
            if self.standalone:
                self.contact_bands()
                self.show_frame(self.frame)

    def repeat_transform(self):
        if self.protected or not self._repeat or not self.view._handles():
            return
        tool, axis, amount = self._repeat
        if self.tool == tool and np.linalg.norm(amount) > 1.e-6:
            self.record()
            self.rotate(axis, amount)

    def seek(self, frame):
        self.pause()
        self.show_frame(max(0, min(self.n-1, frame)))

    def skip(self, direction):
        contacts = {f for rows in self.timeline.contact_keys.values() for f in rows}
        keys = sorted(self.timeline.keys[0] | self.timeline.weight_keys | contacts, reverse=direction < 0)
        if keys:
            self.seek(next((k for k in keys if (k-self.frame)*direction > 0), keys[0]))

    def run(self):
        if self.playback.isActive():
            self.pause()
        else:
            self.play.setText('Ⅱ')
            self.start = time.monotonic()-self.frame/self.fps
            self.playback.start(max(5, round(500/self.fps)))

    def pause(self):
        self.playback.stop()
        self.play.setText('▶')

    def tick(self):
        frame = int((time.monotonic()-self.start)*self.fps) % self.n
        if frame != self.frame:
            self.show_frame(frame)

    def toggle_pivot_pick(self):
        self.pause()
        self.view.set_pivot_pick(self.pivot_pick.isChecked())
        self.show_frame(self.frame)

    def set_picked_pivot(self, xyz):
        if xyz is not None:
            pivot=self.layer.get('pivot')
            if not pivot or pivot['target']!='Prop':
                return
            self.record()
            self.layer['pivot']=dict(pivot,offset_cm=np.clip(np.round(xyz,2),-500.,500.).tolist())
        self.view.set_pivot_pick(False)
        self.sync()

    def edit_pivot(self):
        from .keyframe_pivot import configure
        self.pause()
        old=self.layer.get('pivot')
        settings=configure(self,self.profile.get('prop'),self.roles,self.role,old)
        if settings is None or settings==old:
            return
        self.record()
        if old is not None:
            self.layer['pivot']=settings
        else:
            self.idx += 2 if self.follow() else 1
            layer=_layer(L('IK Pivot','IK-пивот'))
            layer['pivot']=settings
            self.profile['layers'].insert(self.idx,layer)
        self.tool='translate'
        self.sync()

    def add(self):
        self.record()
        self.idx += 2 if self.follow() else 1
        self.profile['layers'].insert(self.idx, _layer(L('Layer ', 'Слой ')+str(self.idx+1)))
        self.sync()

    def rename(self):
        name, ok = QInputDialog.getText(self, L('Layer', 'Слой'), L('Name', 'Название'), text=self.layer['name'])
        if ok and name.strip():
            self.record()
            self.layer['name'] = name.strip()[:96]
            self.sync()

    def delete(self):
        if len(self.profile['layers']) == 1:
            return
        self.record()
        if self.follow():
            self.profile['layers'].pop(self.idx+1)
        self.profile['layers'].pop(self.idx)
        if not self.profile['layers']:
            self.profile['layers'].append(_layer(L('Poses', 'Позы')))
        self.idx = max(0, self.idx-1)
        self.sync()

    def reorder(self, direction):
        self.record()
        stack = self.profile['layers']
        # Reordering severs affected links; keep the curve as a normal layer.
        for i in range(min(self.idx, self.idx+direction), min(len(stack), max(self.idx, self.idx+direction)+2)):
            stack[i].pop('follows_previous', None)
        stack.insert(self.idx+direction, stack.pop(self.idx))
        self.idx += direction
        self.sync()

    def toggle(self, checked):
        pair = self._pulse_pair
        self.record()
        self.layer['mute'] = checked
        self.update_transition()
        self.sync()
        if pair and pair[0] is self.layer:
            self._pulse_pair = pair
            self.timeline.set_audit(pair[1] if checked else pair[2])

    def active_weight(self):
        return weight_at(list(weighted_layers(self.profile))[self.idx],self.frame)

    def update_weight_controls(self, frame):
        amount=weight_at(self.layer,frame)
        _silent(self.weight,'setValue',round(100*amount))
        self.percent.setText(f'{amount:.0%}')
        keyed=any(f==frame for f,_ in self.layer.get('weight_keys',[]))
        _silent(self.weight_key,'setChecked',keyed)
        self.weight_erase.setEnabled(keyed)

    def put_weight(self, frame, value):
        old=self.layer.get('weight_keys',[])
        keys=[row for row in old if row[0]!=frame]
        if value is not None:
            keys.append([int(frame),float(value)])
        if keys:
            self.layer['weight_keys']=sorted(keys)
        else:
            self.layer.pop('weight_keys',None)

    def set_weight_key(self, percent=None):
        value=weight_at(self.layer,self.frame) if percent is None else float(percent)/100.
        self.record()
        was_animated=bool(self.layer.get('weight_keys'))
        self.put_weight(self.frame,value)
        self.invalidate_pivots()
        if not was_animated:
            self.update_transition()
        self.refresh()

    def erase_weight_key(self):
        if not any(f==self.frame for f,_ in self.layer.get('weight_keys',[])):
            return
        self.record()
        self.put_weight(self.frame,None)
        self.invalidate_pivots()
        if not self.layer.get('weight_keys'):
            self.update_transition()
        self.refresh()

    def move_weight_key(self, before, after):
        keys=dict(self.layer.get('weight_keys',[]))
        if before not in keys or after in keys or not 0<=after<self.n:
            return
        self.record()
        self.put_weight(before,None)
        self.put_weight(after,keys[before])
        self.invalidate_pivots()
        self.refresh()

    def blend(self, percent):
        if not self.weight.isSliderDown():
            self.record()
        if self.layer.get('weight_keys'):
            self.put_weight(self.frame,percent/100.)
        else:
            self.layer['weight'] = percent*.01
            self.update_transition()
        self.invalidate_pivots()
        if self.standalone and not self.weight.isSliderDown():
            self.contact_bands()
        self.refresh()

    def finish_blend(self):
        if self.standalone:
            self.contact_bands()
            self.show_frame(self.frame)

    def put(self, role, xyz):
        if role in contact_lock.IK and role not in self.layer['keys']:
            # An IK track first created after S must respect earlier full poses.
            for f, *_ in self.layer['keys'].get(role[:-2], []):
                if f != self.frame:
                    _track(self.layer, role, f, [0.,0.,0.])
        if self.local.isChecked() and role not in self.layer['keys'] and any(xyz):
            span = max(1, round(.30*self.fps))
            for f in (max(0,self.frame-span), min(self.n-1,self.frame+span)):
                if f != self.frame:
                    _track(self.layer, role, f, [0., 0., 0.])
        _track(self.layer, role, self.frame, xyz)

    def changed(self, axis, val):
        if self.protected:
            return
        self.record()
        xyz = layers.value(self.layer, self.channel, self.frame)
        xyz[axis] = val
        self.put(self.channel, xyz)
        self.edited()

    def rotate(self, axis, amount):
        if self.protected:
            return
        xyz = layers.value(self.layer, self.channel, self.frame)
        if self.tool == 'rotate' and self.channel != 'Root':
            if self._drag is None:
                start, direction, total = np.asarray(xyz), self.ring_direction(axis), amount
            else:
                self._drag_delta += amount
                start, direction, total = self._drag_start, self._drag_direction, self._drag_delta
            xyz = _turn_key(start, direction, self.active_weight() or 1., xyz, total, amount)
        elif axis == self.view.SCREEN:
            value = np.clip(np.asarray(xyz)+amount, -1.e6, 1.e6)
            if self._drag is not None:
                self._drag_delta += value-xyz
            xyz = value.tolist()
        else:
            value = max(-1.e6, min(1.e6, xyz[axis]+amount))
            if self._drag is not None:
                self._drag_delta += value-xyz[axis]
            xyz[axis] = value
        self.put(self.channel, xyz)
        self.edited()

    def key_transform(self, linear):
        if self.layer.get('pivot'):
            if not self.protected:
                self.record()
                channel=pivot_layers.MOVE if linear else pivot_layers.TURN
                self.put(channel,layers.value(self.layer,channel,self.frame))
                self.edited()
            return
        if linear:
            if self.role in ('Hips', 'Root'):
                channel = 'Root'
            elif self.role in contact_lock.ENDS:
                channel = self.role+'IK'
            else:
                self.notice.setText(L('Move the hips, a hand or a foot.', 'Для сдвига выберите таз, кисть или стопу.'))
                return
        else:
            channel = 'Hips' if self.role == 'Root' else self.role
        self.record()
        self.put(channel, layers.value(self.layer, channel, self.frame))
        self.edited()

    def key_joint(self, *, with_contact=False):
        if with_contact:
            return self.key_pose({self.channel: layers.value(self.layer, self.channel, self.frame)},
                                 with_contact=True)
        if self.layer.get('pivot') and self.protected:
            return
        self.record()
        self.put(self.channel, layers.value(self.layer, self.channel, self.frame))
        self.edited()

    def erase_key(self):
        if self.frame in self.timeline.keys[1]:
            self.record()
            _track(self.layer, self.channel, self.frame, None)
            self.edited()

    def erase_layer_pose_keys(self):
        channels = [r for r, keys in self.layer['keys'].items()
                    if any(key[0] == self.frame for key in keys)]
        if not channels or (self.layer.get('pivot') and self.protected):
            return
        self.record()
        for channel in channels:
            _track(self.layer, channel, self.frame, None)
        self.edited()

    def pose(self):
        if self.layer.get('pivot'):
            return {r:layers.value(self.layer,r,self.frame) for r in pivot_layers.CHANNELS}
        extra = [r for r in contact_lock.IK if self.ik.isChecked() or r in self.layer['keys']]
        return {r: layers.value(self.layer, r, self.frame) for r in self.roles+extra}

    def copy_pose(self):
        self.clipboard = self.pose()
        self.paste.setEnabled(True)

    def paste_pose(self):
        if self.clipboard:
            self.key_pose(self.clipboard)

    def key_pose(self, data=None, *, with_contact=False):
        pivot=self.layer.get('pivot')
        state = self.selected_contact_state() if with_contact else None
        entries = {} if pivot and self.protected and not state else {
            r: xyz for r,xyz in (data or self.pose()).items()
            if (r in pivot_layers.CHANNELS)==bool(pivot)}
        if not entries and not state:
            return
        self.record()
        if state:
            self.put_contact_key(*state)
        for role, xyz in entries.items():
            self.put(role, xyz)
        if entries:
            self.edited()
        if state:
            self.contacts_changed()
        if pivot or not entries:
            return
        if self.auto_transition.isChecked() and len(self.profile['layers']) == 1:
            # Do not treat a drag or isolated joint key as a second pose.
            keys = self.layer['keys']
            common = {f for f, *_ in keys.get('Hips', ()) if abs(f-self.frame) >= 2}
            for role in self.roles:
                if not common:
                    return
                common.intersection_update(k[0] for k in keys.get(role, ()))
            if common:
                self.generate(automatic=True)

    def move_keys(self, before, after, whole):
        tracks = self.layer['keys']
        roles = [r for r in (tracks if whole else [self.channel]) if any(k[0]==before for k in tracks.get(r, []))]
        if any(k[0]==after for r in roles for k in tracks[r]):
            self.notice.setText(L('A key already exists there.', 'Кадр уже занят ключом.'))
            return
        self.record()
        for role in roles:
            xyz = layers.value(self.layer, role, before)
            _track(self.layer, role, before, None)
            _track(self.layer, role, after, xyz)
        self.edited()

    def generate(self, *, automatic=False):
        if self.layer.get('pivot'):
            return
        self.pause()
        try:
            source = self.idx-1 if self.idx and self.layer.get('follows_previous') else self.idx
            stack = self.profile['layers']
            mode = self.locomotion.currentData() if self.standalone else 'off'
            result = self.transition(stack[source], self.physics.isChecked(), mode)
            if not result['keys']:
                if automatic:
                    return
                QMessageBox.information(self, 'Keyframe Mode', L(
                    'Key two different poses on an active layer. Leave at least one frame in between.',
                    'На включённом слое задайте две разные позы. Оставьте между ними хотя бы один свободный кадр.'))
                return
            result['name'] = L('Neural transition', 'Нейропереход')+'  ·  '+stack[source]['name'][:35]
            result['follows_previous'] = True
            if automatic:
                # The S operation owns this undo step. Keep authoring on the source.
                stack.insert(source+1, result)
                self.sync()
                self.notice.setText(L('Transition ready   ·   Space to play',
                                      'Переход готов   ·   Пробел для просмотра'))
                return
            self.record()
            self.idx = source + 1
            if self.idx < len(stack) and stack[self.idx].get('follows_previous'):
                self._replace_transition(stack[self.idx], result)
            else:
                stack.insert(self.idx, result)
            self.sync()
        except Exception as exc:
            QMessageBox.warning(self, 'Keyframe Mode', str(exc))

    def checked(self):
        data = layers.validate(self.profile, self.n, self.roles)
        envelope = dict(version=1, frames=self.n, fps=self.fps, profile=data) if self.standalone else data
        if len(json.dumps(envelope, ensure_ascii=False, indent=2).encode('utf-8')) > 7*1024**2:
            raise ValueError(L('Too many keys. Shorten this take or remove a layer.',
                               'Слишком много ключей. Укоротите дубль или удалите слой.'))
        return deepcopy(data)

    def save(self):
        self.pause()
        try:
            self.on_save(self.checked())
            self.dirty = False
            self.notice.setText(L('Saved in scene', 'Сохранено в сцене')+
                (L('    ·    Save As keeps a portable copy.', '    ·    «Сохранить как» создаст переносимую копию.') if self.standalone else ''))
            return True
        except Exception as exc:
            QMessageBox.warning(self, 'Keyframe Mode', str(exc))
            return False

    def portable(self):
        from .keyframe_ui import FILTER
        self.pause()
        path = _file(self, L('Save animation', 'Сохранить анимацию'), '.fusionkeys', FILTER)
        if path:
            try:
                payload = dict(version=1, frames=self.n, fps=self.fps, profile=self.checked())
                atomic_json(Path(path), payload)
                self.save()
            except Exception as exc:
                QMessageBox.warning(self, 'Keyframe Mode', str(exc))

    def export(self):
        if not self.save():
            return
        path = _file(self, L('Export animation', 'Экспорт анимации'), '.fbx', 'FBX (*.fbx)') if self.standalone else True
        if path:
            self.export_path = path
            self.accept()

    def reject(self):
        if self.view.cancel_drag():
            return
        self.pause()
        if self.dirty:
            choice = QMessageBox.question(self, 'Keyframe Mode', L('Save changes?', 'Сохранить изменения?'),
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
            if choice == QMessageBox.Cancel or (choice == QMessageBox.Save and not self.save()):
                return
        super().reject()

    def release(self):
        self.playback.stop()
        self.view.cleanup()
        if self.frames is not None:
            self.frames.close()
            self.frames = None
