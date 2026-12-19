"""Direct manipulation of one rigid prop and its two hand sockets on a capture."""
from copy import deepcopy
import math
import os
import time

import numpy as np
from PySide6.QtCore import QEvent, QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel,
                               QPushButton, QScrollArea, QSlider, QSpinBox, QVBoxLayout, QWidget)

from . import prop_view, prop_gizmo
from .language import localized as L
from .preview_data import FrameArray
from .retarget import animation_layers as layers, prop_motion as motion
from .retarget.file_paths import io_path

_GL = os.environ.get('QT_QPA_PLATFORM') not in ('offscreen','minimal')
_COLORS = prop_gizmo.COLORS


class Scene(QOpenGLWidget if _GL else QWidget):
    moved = Signal(object)
    picked = Signal(int)
    started = Signal()
    finished = Signal(bool)
    manipulated = Signal(object)

    def __init__(self,parent):
        super().__init__(parent)
        if _GL:
            fmt = QSurfaceFormat()
            fmt.setVersion(4,3)
            fmt.setProfile(QSurfaceFormat.CoreProfile)
            fmt.setDepthBufferSize(24)
            fmt.setSamples(4)
            self.setFormat(fmt)
        self.setMinimumSize(310,285)
        self.center = np.zeros(3)
        self.yaw,self.pitch,self.distance = .85,.15,1.8
        self.pose = self.placed = self.mesh = None
        self.loader = self.actor = self.model = None
        self.action = self.drag = None
        self.tool = 'move'
        self.control_axes = np.eye(3)
        self.gizmo = self.hover = None
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.selection = 0
        self.editing = False
        self.markers = []
        self.error = ''

    def load(self,editor):
        if _GL:
            from .character_data import CharacterLoader
            self.loader = CharacterLoader(self)
            self.destroyed.connect(self.loader.close)
            self.loader.ready.connect(self.loaded)
            self.loader.failed.connect(self.failed)
            self.loader.start()
            self.loader.request(editor.folder,editor.frame,editor.asset)
        else:
            with np.load(io_path(editor.folder/'preview.npz'),allow_pickle=False) as data:
                self.mesh = dict(data,key=str(editor.folder))

    def loaded(self,key,data):
        if self.loader:
            self.mesh = data['asset']
            self.update()

    def failed(self,key,message):
        self.error = message
        self.update()

    def camera(self):
        c,s = math.cos(self.yaw),math.sin(self.yaw)
        h,v = math.cos(self.pitch),math.sin(self.pitch)
        basis = np.array([[c,0,-s],[-s*v,h,-c*v],[-s*h,-v,-c*h]])
        return self.center-self.distance*basis[2],basis

    def project(self,points):
        eye,basis = self.camera()
        view = (points-eye)@basis.T
        focal = .5*self.height()/math.tan(math.radians(20))
        xy = view[...,:2]*[focal,-focal]/np.maximum(.03,view[...,2:])
        return xy+[.5*self.width(),.5*self.height()],view[...,2]

    def focus(self):
        if self.placed is None:
            return
        if self.placed[0] is None:
            self.hands()
            return
        v = prop_view.mesh(self.placed)[0]
        self.center = .5*(v.min(axis=0)+v.max(axis=0))
        self.distance = max(.79,np.linalg.norm(np.ptp(v,axis=0))*1.65)
        self.update()

    def face_grip(self,anchors,kind):
        # Choose the side of the prop facing away from the torso. A fixed
        # camera can hide the entire grip behind the actor in a rear view.
        index = anchors['roles']['Neck']
        neck = (self.pose[index] @ anchors['bind'][index])[:3,3]
        away = self.markers[0]-neck
        away[1] = 0.
        away /= max(1.e-6,np.linalg.norm(away))
        local = self.placed[1][:3,:3]
        side = local[:,0] if kind in motion.FIREARMS else np.cross(local[:,1],[0.,1.,0.])
        if side@away<0.:
            side = -side
        direction = side+.48*away
        self.yaw = math.atan2(direction[0],direction[2])
        self.pitch = .12

    def hands(self):
        if self.placed is not None:
            self.center = self.markers[1:].mean(0)
            self.distance = max(.58,1.9*np.linalg.norm(self.markers[1]-self.markers[2]))
            self.update()

    def _render(self):
        painter = QPainter(self)
        try:
            painter.fillRect(self.rect(),QColor('#172336'))
            if self.pose is None:
                return
            if _GL and not self.error:
                painter.beginNativePainting()
                try:
                    from .character_gl import CharacterRenderer
                    camera = self.camera()
                    if self.mesh is not None:
                        if self.actor is None:
                            self.actor = CharacterRenderer()
                            self.actor.mannequin = True
                        self.actor.load(self.mesh,len(self.pose))
                        self.actor.frame_key = None
                        self.actor.deform_frame(self.pose,self.frame)
                        self.actor.draw(*camera,self.width(),self.height())
                    if self.placed is not None and self.placed[0] is not None:
                        if self.model is None:
                            self.model = CharacterRenderer()
                        prop_view.draw(self.model,self.placed,camera,self)
                        if self.editing:
                            # The manipulator is a screen overlay. Qt's native
                            # paint engine may reuse depth on multisampled FBOs.
                            self.model.gl.glClear(0x0100)
                except Exception as exc:
                    self.error = str(exc)
                finally:
                    painter.endNativePainting()
            if not _GL or self.error:
                parts = [prop_view.mesh(self.placed)] if self.placed is not None and self.placed[0] is not None else []
                if self.mesh is not None:
                    parts.insert(0,prop_view.skin(self.mesh,self.pose))
                prop_view.software(self,painter,parts,self.project)
            if self.placed is None or not self.editing:
                return
            painter.setRenderHint(QPainter.Antialiasing)
            markers,depth = self.project(self.markers)
            if self.handles() is not None:
                gizmo = self.gizmo or prop_gizmo.Gizmo(self,self.tool=='rotate')
                gizmo.paint(painter,self.hover)
            for i,xy in enumerate(markers):
                if depth[i]<.03 or i and not self.active[i-1]:
                    continue
                pt = QPointF(*xy)
                painter.setPen(QPen(QColor('#ffe09a' if self.selection==i else '#91e6ff'),2))
                painter.setBrush(QColor('#172336'))
                painter.drawEllipse(pt,6,6)
                if i:
                    painter.drawText(pt+QPointF(7,-8),' LR'[i])
            if self.error:
                painter.drawText(12,21,self.error[:70])
        finally:
            painter.end()

    def initializeGL(self):
        self.context().aboutToBeDestroyed.connect(self.close_renderers)

    def paintGL(self):
        self._render()

    def paintEvent(self,event):
        if _GL:
            super().paintEvent(event)
        else:
            self._render()

    def close_renderers(self):
        if self.actor or self.model:
            self.makeCurrent()
            for renderer in (self.actor,self.model):
                if renderer:
                    renderer.close()
            self.actor = self.model = None
            self.doneCurrent()

    def release(self):
        self.close_renderers()
        if self.loader:
            self.loader.close()
            self.loader.deleteLater()
            self.loader = None

    def handles(self):
        if (not self.editing or self.placed is None or self.tool=='select'
                or (self.selection and not self.active[self.selection-1])
                or (not self.selection and self.placed[0] is None)):
            return None
        gizmo = prop_gizmo.Gizmo(self,self.tool=='rotate')
        return gizmo if gizmo.lines else None

    def mousePressEvent(self,event):
        if self.drag is not None:
            return
        self.setFocus()
        self.drag = event.position()
        alt = event.modifiers()&Qt.AltModifier
        if event.button()==Qt.MiddleButton:
            self.action = 'pan'
        elif event.button()==Qt.RightButton and alt:
            self.action = 'zoom'
        elif not self.editing or self.placed is None or event.button()==Qt.RightButton or alt:
            self.action = 'orbit'
        elif event.button()==Qt.LeftButton:
            xy,z = self.project(self.markers)
            mouse = np.array([self.drag.x(),self.drag.y()])
            hit = np.linalg.norm(xy-mouse,axis=1)
            for j in (self.selection,*np.argsort(hit)):
                if hit[j]<9 and z[j]>.03 and (not j or self.active[j-1]):
                    self.picked.emit(int(j))
                    break
            handles = self.handles()
            if handles is None:
                self.drag = None
                return
            axis,tangent = handles.hit(mouse)
            if axis is not None and hit[self.selection]>8.:
                self.gizmo = handles
                self.gizmo.start(mouse,axis,tangent)
                self.action = 'axis'
            elif self.tool=='rotate' or event.modifiers()&Qt.ShiftModifier:
                if self.tool=='rotate' and np.linalg.norm(mouse-handles.origin)>handles.radius*1.25:
                    self.drag = None
                    return
                self.action = 'free'
                self.free_start,self.free_axes = mouse,self.control_axes.copy()
            else:
                self.action = 'move'
                self.free_start,self.free_axes = mouse,self.camera()[1].copy()
                self.cm_per_px = 200.*math.tan(math.radians(20))*z[self.selection]/max(1,self.height())
            self.started.emit()
            self.update()

    def mouseMoveEvent(self,event):
        mouse = np.array([event.position().x(),event.position().y()])
        if self.drag is None:
            handles = self.handles()
            hover = handles.hit(mouse)[0] if handles else None
            if hover!=self.hover:
                self.hover = hover
                self.update()
            return
        diff = event.position()-self.drag
        self.drag = event.position()
        x,y = diff.x(),diff.y()
        if self.action=='orbit':
            self.yaw -= x*.011
            self.pitch = float(np.clip(self.pitch+y*.011,-1.49,1.49))
        elif self.action=='zoom':
            self.distance = float(np.clip(self.distance*math.exp(.009*(y-x)),.085,90.))
        elif self.action=='axis':
            m = self.gizmo.move(mouse,bool(event.modifiers()&Qt.ControlModifier))
            self.manipulated.emit((self.gizmo.rotate,m))
        elif self.action=='free':
            u,v = mouse-self.free_start
            axes = self.camera()[1]
            axis = self.free_axes.T @ (u*axes[1]+v*axes[0])
            self.manipulated.emit((True,motion._turn(axis*math.radians(.5))))
        elif self.action=='move':
            u,v = mouse-self.free_start
            self.manipulated.emit((False,(u*self.free_axes[0]-v*self.free_axes[1])*self.cm_per_px))
        elif self.action=='pan':
            axes = self.camera()[1]
            shift = (x*axes[0]-y*axes[1])*(2.*math.tan(math.radians(20))*self.distance/self.height())
            self.center -= shift
        self.update()

    def end_drag(self,cancel=False):
        editing = self.action in ('axis','move','free')
        self.drag = self.gizmo = self.hover = self.action = None
        if editing:
            self.finished.emit(cancel)
        self.update()

    def mouseReleaseEvent(self,event):
        self.end_drag()

    def leaveEvent(self,event):
        self.hover = None
        self.update()

    def wheelEvent(self,event):
        if self.drag is not None:
            return
        self.distance = float(np.clip(self.distance*1.17**(-event.angleDelta().y()/120.),.085,90.))
        self.update()
        event.accept()

    def mouseDoubleClickEvent(self,event):
        self.focus()


class Position(QDialog):
    def __init__(self,owner,editor,prop):
        super().__init__(owner)
        self.setWindowTitle(L('Props','Реквизит'))
        self._pressed_fit = False
        self._history,self._future = [],[]
        self._drag_start = None
        self.setWindowFlag(Qt.WindowMaximizeButtonHint)
        self.editor = editor
        self.preview = None
        self.prop = deepcopy(prop)
        self.anchors = editor.anchors
        self.frame = editor.frame
        self.fields = {}
        self.changing = False
        root = QVBoxLayout(self)
        toolbar = QHBoxLayout()
        root.addLayout(toolbar)
        self.load_button = QPushButton(L('Load FBX / OBJ…','Загрузить FBX / OBJ…'))
        self.load_button.clicked.connect(self.load_model)
        self.editing = QPushButton(L('Edit grip','Править хват'))
        self.editing.setCheckable(True)
        active_style = ('QPushButton:checked {background:#164b54; color:#b3fff0; '
                        'border:1px solid #65cfbf; border-radius:5px;}')
        self.editing.setStyleSheet(active_style)
        self.editing.setEnabled(bool(prop))
        self.editing.toggled.connect(self.toggle)
        self.remove = QPushButton(L('Remove prop','Убрать предмет'))
        self.remove.clicked.connect(self.remove_prop)
        self.remove.setVisible(bool(prop))
        toolbar.addWidget(self.load_button)
        self.native_button = QPushButton(L('Use rig prop','Реквизит из рига'))
        self.native_button.clicked.connect(self.use_native)
        self.native_button.setVisible(bool(self.anchors.get('native_prop')))
        toolbar.addWidget(self.native_button)
        toolbar.addWidget(self.editing)
        self.tools = {}
        for mode,text in [('select',L('Select  Q','Выбор  Q')),('move',L('Move  W','Сдвиг  W')),
                          ('rotate',L('Rotate  E','Поворот  E'))]:
            button = QPushButton(text)
            button.setCheckable(True)
            button.setStyleSheet(active_style)
            button.clicked.connect(lambda _,mode=mode:self.set_tool(mode))
            self.tools[mode] = button
            toolbar.addWidget(button)
        self.undo = QPushButton('↶')
        self.redo = QPushButton('↷')
        for button,tip in ((self.undo,L('Undo','Отменить')+'  Ctrl+Z'),
                           (self.redo,L('Redo','Повторить')+'  Ctrl+Y')):
            button.setToolTip(tip)
            button.setAccessibleName(tip)
            button.setFixedWidth(40)
            button.setEnabled(False)
            toolbar.addWidget(button)
        self.undo.clicked.connect(lambda:self.history(False))
        self.redo.clicked.connect(lambda:self.history(True))
        toolbar.addStretch()
        toolbar.addWidget(self.remove)
        area = QHBoxLayout()
        root.addLayout(area,1)
        self.scene = Scene(self)
        area.addWidget(self.scene,1)
        self.panel = QScrollArea()
        self.panel.setWidgetResizable(True)
        self.panel.setFrameShape(QScrollArea.NoFrame)
        self.panel.setFixedWidth(280)
        content = QWidget()
        panel = QVBoxLayout(content)
        self.panel.setWidget(content)
        area.addWidget(self.panel)
        self.panel.hide()
        panel.addWidget(QLabel(L('Grip','Хват')))
        self.hands = QComboBox()
        for key,text in [('right',L('Right','Правая')),('left',L('Left','Левая')),
                         ('both_right',L('Both · right leads','Обе · ведущая правая')),
                         ('both_left',L('Both · left leads','Обе · ведущая левая'))]:
            self.hands.addItem(text,key)
        self.hands.activated.connect(self.change_grip)
        panel.addWidget(self.hands)
        self.reverse = QCheckBox(L('Reverse grip','Обратный хват'))
        self.reverse.clicked.connect(self.flip_blade)
        panel.addWidget(self.reverse)
        self.relax_staff = QPushButton(L('Reduce staff wrist bend','Смягчить изгиб запястий на шесте'))
        self.relax_staff.setToolTip(L('Apply the current staff solver to an older grip without moving the palm off the handle.',
                                      'Применить новый расчёт к старому хвату, не отрывая ладони от рукояти.'))
        self.relax_staff.clicked.connect(self.reduce_staff_bend)
        panel.addWidget(self.relax_staff)
        self.when = QComboBox()
        self.when.addItem(L('Whole clip','Весь ролик'),'all')
        self.when.addItem(L('From this frame','С текущего кадра'),'key')
        self.hands.setToolTip(L('Changing the hand applies to the selected interval.',
                                'Выбранная кисть применяется на указанном интервале.'))
        panel.addWidget(self.when)
        self.erase = QPushButton(L('Remove grip change','Убрать смену хвата'))
        self.erase.clicked.connect(lambda:self.change_grip(-1))
        panel.addWidget(self.erase)
        self.release_mode = QComboBox()
        self.release_mode.addItem(L('Set down: stay in place','Оставить на месте'),True)
        self.release_mode.addItem(L('Drop: fall to the floor','Уронить на пол'),False)
        self.release_mode.setToolTip(L(
            'Release from motion: the item inherits motion and contacts the floor and simplified body colliders.',
            'Отпустить по движению: предмет наследует движение и сталкивается с полом и упрощёнными коллайдерами тела.'))
        panel.addWidget(self.release_mode)
        self.mark_release = QPushButton(L('Release both hands here','Отпустить обе руки с этого кадра'))
        self.mark_release.setToolTip(L('This is the first frame with no prop grip. Existing poses remain editable.',
                                       'Это первый кадр без хвата предмета. Позы по-прежнему можно редактировать.'))
        self.mark_release.clicked.connect(lambda:self.change_release(False))
        panel.addWidget(self.mark_release)
        self.clear_release = QPushButton(L('Remove release','Удалить отпускание'))
        self.clear_release.clicked.connect(lambda:self.change_release(True))
        panel.addWidget(self.clear_release)
        panel.addWidget(QLabel(L('Adjust','Настроить')))
        self.which = QComboBox()
        self.which.addItems([L('Model','Модель'),L('Left grip','Левый хват'),L('Right grip','Правый хват')])
        panel.addWidget(self.which)
        self.model_only = QCheckBox(L('Rotate model only','Вращать только модель'))
        self.model_only.setToolTip(L('Rotate the visible prop without moving either hand or changing the grip.',
                                     'Поворачивает модель реквизита, не меняя хват и положение кистей.'))
        self.model_only.toggled.connect(self.independent_rotation)
        panel.addWidget(self.model_only)
        self.linked = QCheckBox(L('Move prop with hand  ·  D','Двигать предмет с кистью  ·  D'))
        self.linked.setToolTip(L('Tap D to switch. Hold D while dragging to invert temporarily.',
                                 'Нажмите D для переключения. Удерживайте D при перетаскивании для временной смены режима.'))
        self.linked.setChecked(True)
        self.linked.toggled.connect(self.link_mode)
        self.d_pressed = None
        self._release_after_drag = False
        panel.addWidget(self.linked)
        grid = QGridLayout()
        for col,title in enumerate((L('Move · cm','Сдвиг · см'),L('Rotate · °','Поворот · °'))):
            grid.addWidget(QLabel(title),0,col+1)
            fields = []
            for row,axis in enumerate('XYZ'):
                label = QLabel(axis)
                label.setStyleSheet('color:'+_COLORS[row])
                if col==0:
                    grid.addWidget(label,row+1,0)
                box = QDoubleSpinBox()
                box.setRange(-180,180)
                box.setDecimals(2)
                box.setSingleStep(.1 if not col else 1.)
                box.setKeyboardTracking(False)
                box.valueChanged.connect(self.changed)
                grid.addWidget(box,row+1,col+1)
                fields.append(box)
            self.fields['angles' if col else 'offset_cm'] = fields
        panel.addLayout(grid)
        self.scale = QDoubleSpinBox()
        self.scale.setSuffix(' %')
        self.scale.setRange(1.,10000.)
        self.scale.setKeyboardTracking(False)
        self.scale.valueChanged.connect(self.changed)
        panel.addWidget(QLabel(L('Model scale','Масштаб модели')))
        panel.addWidget(self.scale)
        self.diameter = QDoubleSpinBox()
        self.diameter.setSuffix(L(' mm',' мм'))
        self.diameter.setRange(12.,70.)
        self.diameter.setValue((prop or {}).get('diameter_mm',32.))
        self.diameter.setDecimals(1)
        self.diameter.valueChanged.connect(self.changed)
        panel.addWidget(QLabel(L('Handle diameter','Диаметр рукояти')))
        panel.addWidget(self.diameter)
        reset = QPushButton(L('Reset selection','Сбросить выбранное'))
        reset.clicked.connect(self.reset)
        panel.addWidget(reset)
        focus = QPushButton(L('Frame prop','Показать предмет целиком'))
        focus.clicked.connect(self.scene.focus)
        panel.addWidget(focus)
        hands = QPushButton(L('Frame hands','Приблизить кисти'))
        hands.clicked.connect(self.scene.hands)
        panel.addWidget(hands)
        help_text = QLabel(L('E rotates on the rings. Ctrl snaps to 15°. W moves. F frames the prop. Alt + drag orbits, pans or zooms with the left, middle or right button.',
                            'E — вращение за кольца. Ctrl — шаг 15°. W — сдвиг. F — показать предмет. Alt + ЛКМ, СКМ или ПКМ — поворот, сдвиг или приближение камеры.'))
        help_text.setWordWrap(True)
        help_text.setMaximumWidth(245)
        panel.addWidget(help_text)
        panel.addStretch()
        self.status = QLabel()
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        nav = QHBoxLayout()
        root.addLayout(nav)
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.play = QPushButton(L('Play','Смотреть'))
        self.play.clicked.connect(self.playback)
        nav.addWidget(self.play)
        self.slider = QSlider(Qt.Horizontal)
        self.counter = QSpinBox()
        for field in (self.slider,self.counter):
            field.setRange(1,editor.n)
            field.setValue(self.frame+1)
            nav.addWidget(field)
        self.counter.setSuffix(f' / {editor.n}')
        self.counter.setKeyboardTracking(False)
        self.counter.valueChanged.connect(self.slider.setValue)
        self.slider.valueChanged.connect(self.seek)
        cancel = QPushButton(L('Cancel','Отмена'))
        cancel.clicked.connect(self.reject)
        self.ok = QPushButton(L('Apply','Применить'))
        self.ok.clicked.connect(self.commit)
        self.ok.setObjectName('main')
        nav.addWidget(cancel)
        nav.addWidget(self.ok)
        self.scene.started.connect(self.start_drag)
        self.scene.finished.connect(self.end_drag)
        self.scene.manipulated.connect(self.manipulate)
        self.scene.moved.connect(self.drag)
        self.scene.picked.connect(self.which.setCurrentIndex)
        self.which.currentIndexChanged.connect(self.fill)
        self.auto_fit = QTimer(self)
        self.auto_fit.setSingleShot(True)
        self.auto_fit.timeout.connect(self.finish_fit)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        for child in [self,*self.findChildren(QWidget)]:
            child.installEventFilter(self)
        space = self.screen().availableGeometry()
        self.resize(min(1080,space.width()-45),min(745,space.height()-70))
        self.frames = FrameArray(io_path(editor.folder/'preview-frames.npy'))
        try:
            self.set_model(prop)
            self.scene.load(editor)
        except Exception:
            self.release()
            raise

    def set_tool(self,mode):
        if not self.prop or (mode=='move' and self.model_rotation()):
            return
        if self.scene.drag is not None:
            self.scene.end_drag()
        self.editing.setChecked(True)
        self.scene.tool = mode
        self.scene.hover = None
        for key,button in self.tools.items():
            button.setChecked(mode==key)
        self.scene.update()

    def model_rotation(self):
        return not self.which.currentIndex() and self.model_only.isChecked()

    def independent_rotation(self,checked):
        if checked:
            self.set_tool('rotate')
            self.which.setCurrentIndex(0)
        self.fill()

    def flip_blade(self,checked):
        self.pause()
        self.remember()
        self.prop = dict(self.prop,reverse_grip=checked)
        self.render()

    def remember(self):
        if self._drag_start is not None:
            return
        self._history.append(self.prop)
        self._history = self._history[-48:]
        self._future.clear()
        self.undo.setEnabled(True)
        self.redo.setEnabled(False)

    def history(self,redo):
        if self.scene.drag is not None:
            self.scene.end_drag(True)
            return
        src,dest = (self._future,self._history) if redo else (self._history,self._future)
        if not src:
            return
        self.pause()
        self.finish_fit()
        dest.append(self.prop)
        saved = src.pop()
        selected = self.which.currentIndex()
        self.set_model(saved,frame_view=False)
        if saved and self.which.model().item(selected).isEnabled():
            self.which.setCurrentIndex(selected)
        self.undo.setEnabled(bool(self._history))
        self.redo.setEnabled(bool(self._future))

    def start_drag(self):
        self.pause()
        self._drag_start = self.prop
        self._start_part = self.part()
        self._parent = self.scene.placed[1][:3,:3]
        if self.which.currentIndex() and self.linked.isChecked():
            self._parent = self._parent @ motion._rotation(self._start_part.get('angles',[0.]*3)).T

    def end_drag(self,cancel):
        if self._drag_start is None:
            return
        before,self._drag_start = self._drag_start,None
        after = self.prop
        if cancel or after!=before:
            self.prop = before
            if not cancel:
                self.remember()
                self.prop = after
            self.fill()
        self.auto_fit.stop()
        self._pressed_fit = False
        if self._release_after_drag:
            self._release_after_drag = False
            self.finish_shortcut()
        self.render()

    def manipulate(self,event):
        if self._drag_start is None:
            return
        if self.d_pressed is not None:
            self.d_pressed[2] = True
        rotation,delta = event
        if self.model_rotation() and not rotation:
            return
        a = self._start_part.get('angles',[0.]*3)
        offset = self._start_part.get('offset_cm',[0.]*3)
        angles = prop_gizmo.rotated(a,delta) if rotation else a
        if not rotation:
            offset = offset+self._parent.T@delta
        self.changing = True
        for key,values in (('angles',angles),('offset_cm',offset)):
            for field,value in zip(self.fields[key],values):
                field.setValue(float(value))
        self.changing = False
        # Always solve from the press pose. This avoids accumulating rounded
        # spin-box offsets and keeps the selected palm fixed on long drags.
        self.prop = self._drag_start
        if not self.model_rotation() and 'custom' in self.prop and (not self.which.currentIndex() or not self.linked.isChecked()):
            self._pressed_fit = True
            self.auto_fit.start(85)
        self.changed()

    def link_mode(self):
        if self.prop and not self.which.currentIndex() and not self.model_rotation():
            self.which.setCurrentIndex(1+int(motion.mode(self.prop,self.frame).endswith('right')))
        self.fill()

    def finish_shortcut(self,cancel=False):
        if self.d_pressed is None:
            return
        start,was,dragged = self.d_pressed
        self.d_pressed = None
        if cancel or dragged or time.monotonic()-start>=.28:
            self.linked.setChecked(was)

    def eventFilter(self,obj,event):
        kind = event.type()
        if obj is self and kind in (QEvent.WindowDeactivate,QEvent.Hide):
            if self.scene.drag is not None:
                self.scene.end_drag(True)
            self.finish_shortcut(True)
        if kind in (QEvent.KeyPress,QEvent.ShortcutOverride):
            key = event.key()
            ctrl = bool(event.modifiers()&Qt.ControlModifier)
            action = None
            if key==Qt.Key_Escape and self.scene.drag is not None:
                action = lambda:self.scene.end_drag(True)
            elif ctrl and key in (Qt.Key_Z,Qt.Key_Y):
                redo = key==Qt.Key_Y or bool(event.modifiers()&Qt.ShiftModifier)
                action = lambda:self.history(redo)
            elif self.prop and not event.modifiers()&(Qt.AltModifier|Qt.ControlModifier|Qt.MetaModifier):
                mode = {Qt.Key_Q:'select',Qt.Key_W:'move',Qt.Key_E:'rotate'}.get(key)
                if not mode:
                    mode = {0x51:'select',0x57:'move',0x45:'rotate'}.get(event.nativeVirtualKey())
                if mode:
                    action = lambda:self.set_tool(mode)
                elif key==Qt.Key_F or event.nativeVirtualKey()==0x46:
                    action = self.scene.focus
            if action is not None:
                event.accept()
                if kind==QEvent.KeyPress and not event.isAutoRepeat():
                    action()
                return True
        if (kind in (QEvent.KeyPress,QEvent.KeyRelease,QEvent.ShortcutOverride)
                and self.editing.isChecked() and self.prop and
                (event.key()==Qt.Key_D or event.nativeVirtualKey()==0x44)):
            if self.d_pressed is None and (event.modifiers() & (Qt.ControlModifier|Qt.AltModifier|Qt.MetaModifier)):
                return False
            event.accept()
            if not event.isAutoRepeat():
                if self._drag_start is not None:
                    if kind==QEvent.KeyRelease and self.d_pressed is not None:
                        self._release_after_drag = True
                    return True
                if kind==QEvent.KeyPress and self.d_pressed is None:
                    self.d_pressed = [time.monotonic(),self.linked.isChecked(),False]
                    self.linked.toggle()
                elif kind==QEvent.KeyRelease:
                    self.finish_shortcut()
            return True
        return super().eventFilter(obj,event)

    def set_model(self,prop,*,frame_view=True):
        from .prop_ui import upgrade
        self.prop = upgrade(deepcopy(prop))
        self.set_throw_mode(self.prop)
        is_bow = bool(prop and ('bow' in prop or prop.get('rigid_bow')))
        native = (prop or {}).get('joint_sockets')
        for i in range(self.hands.count()):
            mode = self.hands.itemData(i)
            lead = 'RightHand' if mode.endswith('right') else 'LeftHand'
            both = mode.startswith('both')
            enabled = not (both and is_bow) and (not native or (lead in native and (not both or len(native)==2)))
            self.hands.model().item(i).setEnabled(enabled)
            self.hands.view().setRowHidden(i,not enabled)
        self.when.setVisible(not is_bow)
        self.hands.setToolTip(L('Hand on the bow grip.',
                                'Кисть на рукояти лука.') if is_bow else
                              L('Changing the hand applies to the selected interval.',
                                'Выбранная кисть применяется на указанном интервале.'))
        from .retarget.blade_grip import short_blade
        self.reverse.setVisible(short_blade(prop))
        self.reverse.setChecked(bool((prop or {}).get('reverse_grip')))
        for button in self.tools.values():
            button.setVisible(bool(prop))
        self.editing.setEnabled(bool(prop))
        self.remove.setVisible(bool(prop))
        available = motion.model_rotation_available(prop)
        self.model_only.setVisible(available)
        if not available:
            self.model_only.setChecked(False)
        if not prop:
            self.editing.setChecked(False)
        else:
            self.changing = True
            self.diameter.setRange(*((24.,46.) if prop['kind'] in motion.FIREARMS else (12.,70.)))
            self.diameter.setValue(prop['diameter_mm'])
            self.changing = False
            self.which.setCurrentIndex(self.lead_selection() if self.editing.isChecked() else 0)
            self.fill()
        self.render()
        if not frame_view:
            return
        if self.scene.placed:
            self.scene.focus()
            self.scene.face_grip(self.anchors,prop['kind'])
        elif self.scene.pose is not None:
            a = self.anchors
            joints = self.scene.pose[:len(a['bind'])] @ a['bind']
            ids = [a['roles'][r] for r in ('Hips','Neck','LeftArm','RightArm')]
            hips,neck,left,right = joints[ids,:3,3]
            self.scene.center = hips*.72+neck*.28
            self.scene.distance = 3.2
            self.scene.yaw = math.atan2(right[2]-left[2],left[0]-right[0])+.28

    def lead_selection(self):
        return 1+int(motion.mode(self.prop,self.frame).endswith('right'))

    def commit(self):
        self.finish_fit()
        from .prop_ui import apply
        self.pause()
        try:
            apply(self.editor,self.prop)
        except (ValueError,TypeError,KeyError,OSError) as exc:
            self.status.setText(str(exc))
        else:
            self.accept()

    def use_native(self):
        from .retarget.native_prop import new_item
        self.pause()
        self.remember()
        self.set_model(new_item(self.anchors))
        self.editing.setChecked(True)

    def load_model(self):
        self.pause()
        path,_ = QFileDialog.getOpenFileName(self,L('Load prop','Загрузить реквизит'),'','FBX / OBJ (*.fbx *.obj *.FBX *.OBJ)')
        if not path:
            return
        from .prop_tasks import read
        from .prop_ui import imported
        try:
            custom,error = read(self,path)
            if custom:
                item = imported(self.editor,custom)
                self.remember()
                self.set_model(item)
            elif error:
                self.status.setText(error)
        except (ValueError,TypeError,KeyError,OSError) as exc:
            self.status.setText(str(exc))

    def remove_prop(self):
        self.pause()
        self.remember()
        self.set_model(None)

    def toggle(self,checked):
        self.pause()
        if checked and self.prop and not self.which.currentIndex():
            self.which.setCurrentIndex(self.lead_selection())
        if not checked:
            self.finish_shortcut(True)
        self.panel.setVisible(checked)
        self.scene.editing = checked
        for name,button in self.tools.items():
            button.setChecked(checked and self.scene.tool==name)
        self.scene.update()

    def reduce_staff_bend(self):
        from .prop_ui import staff_relaxation_available
        if not staff_relaxation_available(self.prop) or self.prop.get('grip_solver')==3:
            return
        self.pause()
        self.remember()
        self.prop = dict(self.prop,grip_solver=3)
        self.render()

    def set_throw_mode(self, prop):
        index = self.release_mode.findData('physics')
        eligible = motion.physical_release_available(prop)
        if eligible and index<0:
            self.release_mode.addItem(L('Release from motion (experimental)','Отпустить по движению (экспериментально)'),'physics')
        elif not eligible and index>=0:
            self.release_mode.removeItem(index)
        current=prop or {}
        automatic=eligible and (current.get('physical_release') or current.get('throw_arc'))
        self.release_mode.setCurrentIndex(self.release_mode.findData('physics') if automatic
                                          else (0 if current.get('resting',False) else 1))

    def change_release(self, remove):
        from .prop_ui import release_at
        self.pause()
        if not self.prop or {'joint_sockets','bow'}.intersection(self.prop):
            return
        mode = self.release_mode.currentData()
        try:
            updated = release_at(self.prop,None if remove else self.frame,self.editor.n,
                                 resting=mode is True,physical=mode=='physics')
        except (ValueError,TypeError) as error:
            self.status.setText(str(error))
            return
        if updated != self.prop:
            self.remember()
            self.prop = updated
            self.render()

    def change_grip(self,index):
        from .prop_ui import change,with_reload
        from .prop_binding import rebind
        self.pause()
        if not self.prop:
            return
        hand = self.hands.itemData(index) if index>=0 else None
        if 'bow' in self.prop or self.prop.get('rigid_bow'):
            if hand in ('left','right') and hand!=self.prop['keys'][0][1]:
                from .prop_ui import fit_bow
                try:
                    fitted = fit_bow(self.editor,self.prop,hand)
                    self.remember()
                    self.prop = fitted
                except (OSError,ValueError,TypeError,KeyError) as error:
                    self.hands.setCurrentIndex(self.hands.findData(self.prop['keys'][0][1]))
                    self.status.setText(str(error))
                    return
                self.which.setCurrentIndex(self.lead_selection())
            self.render()
            return
        if hand and self.when.currentData()=='all':
            keys = [[0,hand]]
        else:
            keys = change(self.prop['keys'],self.frame,hand)
        updated = dict(self.prop,keys=keys)
        if 'track' in updated:
            updated['track'] = rebind(getattr(self.editor,'prop_source',None),updated,self.prop['keys'])
        if updated!=self.prop:
            self.remember()
        self.prop = with_reload(updated,updated.get('reload'))
        if self.editing.isChecked() and self.which.currentIndex():
            self.which.setCurrentIndex(self.lead_selection())
        self.render()

    def pause(self):
        self.timer.stop()
        self.play.setText(L('Play','Смотреть'))

    def playback(self):
        if self.timer.isActive():
            self.pause()
        else:
            self.play.setText(L('Pause','Пауза'))
            self.timer.start(max(1,round(1000/self.editor.fps)))

    def tick(self):
        self.slider.setValue((self.frame+1)%self.editor.n+1)

    def part(self):
        j = self.which.currentIndex()
        if not j:
            if self.model_rotation():
                return dict(angles=self.prop.get('model_angles',[0.]*3))
            return self.prop.get('placement',{})
        if self.linked.isChecked():
            return self.prop.get('carry',{})
        return self.prop.get('grips',{}).get('left' if j==1 else 'right',{})

    def fill(self):
        if not self.prop:
            return
        self.changing = True
        selected = self.which.currentIndex()
        self.scene.selection = selected
        self.model_only.setEnabled(motion.model_rotation_available(self.prop))
        if self.model_rotation() and self.scene.tool=='move':
            self.scene.tool = 'rotate'
            self.tools['rotate'].setChecked(True)
            self.tools['move'].setChecked(False)
        self.tools['move'].setEnabled(not self.model_rotation())
        self.scale.setEnabled(selected==0 and not self.model_rotation() and not self.prop.get('joint_sockets'))
        data = self.part()
        self.scale.setValue(100*self.prop.get('placement',{}).get('scale',1.))
        for key,fields in self.fields.items():
            for i,box in enumerate(fields):
                limit = 180 if key=='angles' else 150 if selected else 500
                box.setRange(-limit,limit)
                box.setValue(data.get(key,[0.]*3)[i])
        self.show_contact()
        self.control_basis()
        self.changing = False
        self.scene.update()

    def control_basis(self):
        if self.scene.placed is not None and self.prop:
            base = self.scene.placed[1][:3,:3]
            if not self.which.currentIndex() or not self.linked.isChecked():
                base = base @ motion._rotation(self.part().get('angles',[0.]*3))
            self.scene.control_axes = base.copy()

    def show_contact(self):
        selected = self.which.currentIndex()
        ready = (not self.prop.get('joint_sockets') if not selected else
                 hasattr(self.scene,'active') and self.scene.active[selected-1])
        for name,fields in self.fields.items():
            for field in fields:
                field.setEnabled(bool(ready and (name=='angles' or not self.model_rotation())))
        auto = selected and self.prop.get('surface_fit') and 'custom' in self.prop
        self.diameter.setReadOnly(bool(auto))
        self.diameter.setToolTip(L('Estimated at the selected grip.','Измерено у выбранной кисти.') if auto else '')
        self.diameter.setRange(*((12.,70.) if auto or self.prop['kind'] not in motion.FIREARMS else (24.,46.)))
        value = (motion.contact_diameter(self.prop,selected-1,self.lead_selection()-1)
                 if auto else self.prop['diameter_mm'])
        if self.diameter.value()!=value:
            self.diameter.setValue(value)

    def reset(self):
        self.changing = True
        for fields in self.fields.values():
            for box in fields:
                box.setValue(0.)
        if not self.which.currentIndex():
            self.scale.setValue(100.)
        self.changing = False
        self.changed(reset=True)

    def drag(self,event):
        rotation,delta = event
        j = self.which.currentIndex()
        if (j and not self.scene.active[j-1]) or (self.model_rotation() and not event[0]):
            return
        if self.d_pressed is not None:
            self.d_pressed[2] = True
        if self.which.currentIndex() and self.linked.isChecked():
            delta = motion._rotation(self.part().get('angles',[0.]*3)) @ delta
        self.changing = True
        for box,amount in zip(self.fields['angles' if rotation else 'offset_cm'],delta):
            box.setValue(box.value()+amount)
        self.changing = False
        # While dragging, update the wrist and handle thickness immediately.
        # Fit each finger to triangles once the pointer settles.
        if (not self.model_rotation() and self.scene.drag is not None and 'custom' in self.prop
                and (not j or not self.linked.isChecked())):
            self._pressed_fit = True
            self.auto_fit.start(85)
        self.changed()

    def finish_fit(self):
        if self._pressed_fit:
            self.auto_fit.stop()
            self._pressed_fit = False
            self.prop = dict(self.prop) if self.prop else None
            self.render()

    def changed(self,*_,reset=False):
        if self.changing or not self.prop:
            return
        if self.model_rotation():
            angles = [box.value() for box in self.fields['angles']]
            before = self.prop.get('model_angles',[0.]*3)
            if angles!=before:
                self.remember()
                self.prop = dict(self.prop)
                if any(angles):
                    self.prop['model_angles'] = angles
                else:
                    self.prop.pop('model_angles',None)
                self.render()
            return
        self.remember()
        data = {k:[box.value() for box in fields] for k,fields in self.fields.items()}
        j = self.which.currentIndex()
        old = self.part()
        diameter = self.prop['diameter_mm'] if self.diameter.isReadOnly() else self.diameter.value()
        self.prop = dict(self.prop,diameter_mm=diameter,surface_fit=not self.prop.get('joint_sockets'))
        if j and self.linked.isChecked():
            # The carry transform is relative to the moving prop control.
            # Compensate for rotation about the selected socket, not the origin.
            before = old.get('angles',[0.]*3)
            if not reset and before!=data['angles']:
                lead = int(motion.mode(self.prop,self.frame).endswith('right'))
                pivot = 100.*motion.socket_frame(self.prop,j-1,lead)[:3,3]
                delta = (motion._rotation(before)-motion._rotation(data['angles'])) @ pivot
                data['offset_cm'] = np.clip(delta+data['offset_cm'],-150.,150.).tolist()
            if reset or not any(data['angles']+data['offset_cm']):
                self.prop.pop('carry',None)
            else:
                self.prop['carry'] = data
            self.fill()
        elif j:
            grips = dict(self.prop.get('grips',{}))
            grips['left' if j==1 else 'right'] = data
            if reset:
                grips.pop('left' if j==1 else 'right',None)
            if grips:
                self.prop['grips'] = grips
            else:
                self.prop.pop('grips',None)
        elif not self.prop.get('joint_sockets'):
            if reset:
                self.prop.pop('placement',None)
            else:
                self.prop['placement'] = dict(data,scale=self.scale.value()*.01)
        self.render()

    def seek(self,number):
        self.frame = number-1
        self.counter.setValue(number)
        self.render()

    def render(self):
        p,a,f = self.prop,self.anchors,self.frame
        try:
            # Edits replace the prop. Reuse the validated profile during playback
            # so a released item keeps its cached trajectory across frames.
            if self.preview is None or self.preview.get('prop') is not p:
                profile = dict(self.editor.profile,contacts=dict(self.editor.locks))
                if p:
                    motion.validate(p,self.editor.n)
                    profile.update(prop=p)
                    profile['contacts']['grip'] = False
                else:
                    old = profile.pop('prop',{})
                    if old.get('restore_grip') and self.editor.has_handle:
                        profile['contacts']['grip'] = True
                self.preview = profile
            if self._pressed_fit:
                a = dict(a,_quick_grip=True)
            pose = layers.preview_frame(self.frames[f],f,a,self.preview)
            placed = prop_view.place(pose,f,(a,p),controls=True) if p else None
            self.scene.pose = np.array(pose,np.float32,order='C')
            self.scene.placed = placed
            self.scene.frame = f
            if not p:
                self.scene.update()
                self.ok.setEnabled(bool(self.editor.profile.get('prop')))
                self.status.setText(L('Load a model to fit it to the hands.','Загрузите модель, чтобы привязать её к рукам.'))
                return
            from .prop_ui import staff_relaxation_available
            self.relax_staff.setVisible(staff_relaxation_available(p) and p.get('grip_solver')!=3)
            released = f>p.get('drop_frame',f)
            supported = not {'joint_sockets','bow'}.intersection(p)
            self.release_mode.setVisible(supported)
            self.mark_release.setVisible(supported)
            self.mark_release.setEnabled(f>0)
            self.clear_release.setVisible(supported and 'drop_frame' in p)
            self.hands.setEnabled(not released)
            self.when.setEnabled(not released)
            self.hands.setCurrentIndex(-1 if released else self.hands.findData(motion.mode(p,f)))
            for j in (1,2):
                self.which.model().item(j).setEnabled(('bow' not in p and not p.get('rigid_bow')) or j==self.lead_selection())
            self.erase.setVisible(bool(not released and f and any(k==f for k,_ in p['keys'])))
            weights = motion.timing(a,p,self.editor.fps)[f]
            self.scene.active = weights[:2]>.01
            self.changing = True
            self.show_contact()
            self.changing = False
            base = placed[1][:3,:3]
            shift = np.asarray(p.get('placement',{}).get('offset_cm',[0.]*3))*.01
            points = [placed[1][:3,3]+base@shift]
            for j in (0,1):
                local = motion.socket_frame(p,j,int(weights[2]))
                points.append((placed[1]@local)[:3,3])
            self.scene.markers = np.array(points)
            self.control_basis()
            self.scene.update()
            self.ok.setEnabled(True)
            selected = self.which.currentIndex()
            phase = ''
            if 'bow' in p or p.get('rigid_bow'):
                phase = L('Bow hand · ','Рукоять лука · ')+self.hands.currentText()
            self.status.setText(phase or (L('Released','Предмет отпущен') if not any(self.scene.active) else
                L('Selected hand is free on this frame.','На этом кадре выбранная кисть свободна.')
                if self.editing.isChecked() and selected and not self.scene.active[selected-1] else
                L('Grip  ·  ','Хват  ·  ')+self.hands.currentText()))
        except (OSError,ValueError,TypeError,KeyError) as exc:
            self.ok.setEnabled(False)
            self.status.setText(str(exc))

    def release(self):
        self.auto_fit.stop()
        self.timer.stop()
        self.scene.release()
        self.frames.close()
