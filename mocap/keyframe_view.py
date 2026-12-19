"""Editable Y-up character viewport. All poses come from the editor's current layer stack."""
import math
import os
from pathlib import Path

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QLinearGradient, QPainter, QPen, QPolygonF, QRadialGradient, QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QWidget

from . import prop_view
from .preview_data import FrameArray
from .language import localized as L
from .retarget import grip_lock
from .retarget.file_paths import io_path


_GL = os.environ.get('QT_QPA_PLATFORM') not in ('offscreen', 'minimal')
_AXES = ('#ff777d', '#72e1a3', '#67abff')
_IK = frozenset(('LeftHand', 'RightHand', 'LeftFoot', 'RightFoot'))
_ROD_COLOR = (1., .68, .28)
_ANGLE = np.linspace(0, math.tau, 97)
_CIRCLE = np.column_stack((np.cos(_ANGLE), np.sin(_ANGLE)))


def _nearest(points, cursor):
    """Closest point on a projected polyline, and its segment."""
    steps = np.diff(points, axis=0)
    offsets = cursor - points[:-1]
    fraction = (offsets*steps).sum(1) / np.maximum((steps*steps).sum(1), 1.e-10)
    distance = np.linalg.norm(offsets - steps*np.clip(fraction, 0, 1)[:, None], axis=1)
    i = int(distance.argmin())
    return distance[i], i


def _point(event):
    return np.array([event.position().x(), event.position().y()])


def _lines(painter, segments, color, width):
    if len(segments):
        painter.setPen(QPen(color if isinstance(color, QBrush) else QColor(color), width, Qt.SolidLine, Qt.RoundCap))
        painter.drawLines([QLineF(*segment.ravel()) for segment in segments])


class KeyframeView(QOpenGLWidget if _GL else QWidget):
    SCREEN = 3  # XYZ arrows occupy indices 0..2.
    selected = Signal(str)
    manipulatorPressed = Signal()
    dragged = Signal(int, float)
    planeDragged = Signal(object)
    dragStarted = Signal()
    dragFinished = Signal()
    dragCancelled = Signal()
    pivotPicked = Signal(object)
    contactClicked = Signal(str)
    CONTACT_OFFSET = (-16., -13.)

    def __init__(self, parent=None):
        super().__init__(parent)
        if _GL:
            fmt = QSurfaceFormat()
            fmt.setVersion(4, 3)
            fmt.setProfile(QSurfaceFormat.CoreProfile)
            fmt.setDepthBufferSize(24)
            fmt.setStencilBufferSize(8)
            fmt.setSamples(4)
            fmt.setSwapInterval(0)
            self.setFormat(fmt)
        self.setMinimumSize(310, 260)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.loader = self.renderer = self.mesh = self.pose = None
        self.grip = self.rod_renderer = None
        self.prop = self.placed = self.prop_renderer = None
        self.show_handle = True
        self.handle_locked = False
        self.ik = False
        self.editable = True
        self.tool = 'auto'
        self.navigation = self.frozen = self.axis = self.click_role = None
        self.started = False
        self.precise = False
        self.setToolTip(L(
            'Q Select   ·   W Move   ·   E Rotate   ·   F Frame selected   ·   A Frame all\n'
            'Alt + left / middle / right drag to orbit / pan / dolly. Wheel to zoom.\n'
            'W center square moves in the view plane. Middle-drag to reuse a handle. Shift for precision.\n'
            'Esc cancels a drag. G repeats the last transform. Space plays or pauses.',
            'Q Выбор   ·   W Сдвиг   ·   E Поворот   ·   F К выделению   ·   A Вся модель\n'
            'Alt + ЛКМ / СКМ / ПКМ — вращение вида / сдвиг / наезд. Колесо — масштаб.\n'
            'W — тяните за центр в плоскости экрана. СКМ — по выбранной оси или плоскости. Shift — точнее.\n'
            'Esc отменяет перетаскивание. G повторяет правку. Пробел — пуск или пауза.'))
        self.locked = frozenset()
        self.released = self.passive_locks = frozenset()
        self.contact_press = self.contact_hover = None
        self.frame = 0
        self.role = self.hover = self.active = self.last = None
        self.skeleton = True
        self.error = None
        self.center = np.array([0., .9, 0.])
        self.distance, self.yaw, self.pitch = 3.2, .4, .16
        self.auto_fit = True

    def load(self, folder, asset, anchors):
        self.cleanup()
        self.error = None
        folder, asset = Path(folder), Path(asset)
        self.roles, self.frames = anchors['roles'], anchors['frames']
        self.bind = np.asarray(anchors['bind'], dtype=float) if 'bind' in anchors else np.tile(
            np.eye(4), (len(anchors['rest']), 1, 1))
        if 'bind' not in anchors:
            self.bind[:, :3, 3] = anchors['rest']
        self.parents = np.asarray(anchors['parents'], dtype=int)
        self.links = []
        targets = {i: name for name, i in self.roles.items() if name != 'Root'}
        for i, name in targets.items():
            j = self.parents[i]
            while j >= 0 and j not in targets:
                j = self.parents[j]
            if j >= 0:
                self.links.append((targets[j], name))
        frames = FrameArray(io_path(folder/'preview-frames.npy'))
        try:
            if len(frames) != self.frames:
                raise ValueError('Pose editor frame count differs from the take.')
            self.grip = grip_lock.preview(folder, frames, anchors)
            self.set_pose(frames[0], 0, None)
        finally:
            frames.close()
        # Face the performer using the shoulder line. Leave room to see depth.
        if {'LeftArm', 'RightArm'} <= self.roles.keys():
            across = self.joints[self.roles['LeftArm']] - self.joints[self.roles['RightArm']]
            self.yaw = math.atan2(-across[2], across[0]) + .36
        self.fit()
        if _GL:
            from .character_data import CharacterLoader
            self.loader = CharacterLoader(self)
            self.destroyed.connect(self.loader.close)
            self.loader.ready.connect(self._loaded)
            self.loader.failed.connect(self._failed)
            self.loader.start()
            self.loader.request(folder, 0, asset)
        else:
            self._read_mesh(folder)

    def _loaded(self, key, data):
        if self.loader is not None and self.sender() is self.loader:
            self.mesh = data['asset']
            self.update()

    def _failed(self, key, error):
        if self.loader is not None and self.sender() is self.loader:
            self.error = error
            self._read_mesh(Path(key))

    def _read_mesh(self, folder):
        try:
            path = Path(io_path(folder/'preview.npz'))
            if path.stat().st_size > 128*1024**2:
                raise ValueError('Preview mesh too large')
            with np.load(path, allow_pickle=False) as archive:
                self.mesh = dict(archive, key=str(folder))
        except (OSError, ValueError, KeyError) as error:
            self.error = str(error)
        self.update()

    def set_pose(self, matrices, frame, selected_role):
        matrices = np.asarray(matrices)
        n = len(self.bind)
        if (matrices.shape != (n+1, 4, 4) or not np.isfinite(matrices).all()
                or not 0 <= frame < self.frames):
            raise ValueError('Invalid pose editor palette')
        self.pose = np.array(matrices, dtype=np.float32, order='C', copy=True)
        if self.role != selected_role:
            self.hover = self.axis = None
        self.frame, self.role = frame, selected_role
        self.world = self.pose[:n] @ self.bind
        self.joints = self.world[:, :3, 3]
        previous = self.placed
        self.placed = prop_view.place(self.pose,frame,self.prop)
        if self.auto_fit and self.placed is not None and (previous is None or previous[0] is not self.placed[0]):
            self.fit()
        # CharacterRenderer normally caches by frame. A drag edits the same frame repeatedly.
        if self.renderer is not None:
            self.renderer.frame_key = None
        self.update()

    def set_skeleton(self, enabled):
        self.skeleton = enabled
        self.update()

    def set_handle(self, enabled):
        self.show_handle = bool(enabled)
        self.update()

    def set_handle_lock(self, enabled):
        if self.handle_locked != bool(enabled):
            self.handle_locked = bool(enabled)
            self.update()

    def set_locked(self, roles, released=(), passive=()):
        state = tuple(map(frozenset, (roles, released, passive)))
        if state != (self.locked, self.released, self.passive_locks):
            self.locked, self.released, self.passive_locks = state
            self.update()

    def _contact_badge_hit(self, cursor):
        roles = (self.locked | self.released) - self.passive_locks
        if not roles or self.pose is None:
            return None
        hits = []
        for role, point in self._controls().items():
            if role in roles:
                dx, dy = cursor - (point + self.CONTACT_OFFSET)
                if -7 <= dx <= 7 and -8 <= dy <= 7:
                    hits.append((dx*dx + dy*dy, role))
        return min(hits)[1] if hits else None

    def set_editable(self, enabled):
        if self.editable != enabled:
            self.editable = enabled
            self.hover = None
            self.unsetCursor()
            self.update()

    def set_ik(self, enabled):
        self.set_tool('translate' if enabled else 'auto')

    def set_tool(self, tool):
        if tool not in ('auto', 'select', 'translate', 'rotate'):
            raise ValueError('Unknown keyframe tool.')
        if self.active is None and self.tool != tool:
            self.tool = tool
            self.ik = tool == 'translate'
            self.hover = self.axis = None
            self.unsetCursor()
            self.update()

    pivot_point = None
    picking_pivot = False

    def set_pivot_pick(self, enabled):
        self.picking_pivot = bool(enabled)
        self.setCursor(Qt.CrossCursor) if enabled else self.unsetCursor()

    def pick_prop_pivot(self, cursor):
        from .retarget.pivot_layers import ray_hit
        if self.placed is None or len(self.placed)!=2:
            return None
        asset,mat=self.placed
        eye,cam=self._camera()
        focal=.5*self.height()/math.tan(math.radians(20))
        px,py=(np.asarray(cursor)-[self.width()*.5,self.height()*.5])/focal
        direction=cam.T @ [px,-py,1.]
        local=np.linalg.solve(mat[:3,:3],np.column_stack((eye-mat[:3,3],direction)))
        hit=ray_hit(asset['vertices'],asset['faces'],*local.T)
        return None if hit is None else hit*100.

    def _translate(self):
        if self.pivot_point is not None:
            return self.ik
        return self.role == 'Root' or (self.ik and (self.role == 'Hips' or self.role in _IK))

    def frame_selected(self):
        if self.pose is None or self.role not in self.roles:
            self.fit()
            return
        role = 'Hips' if self.role == 'Root' else self.role
        point = self.joints[self.roles[role]]
        lengths = [np.linalg.norm(self.joints[self.roles[b]]-point) for a,b in self.links if a == role]
        # Keep a finger large enough to pick while leaving room for its neighbours.
        close = 'Hand' in role and role[-1:].isdigit()
        span = max(lengths, default=.045 if close else .15)
        self.distance = float(np.clip(span*4., .22 if close else .5, 1.65))
        if self.pivot_point is not None:
            self.distance=max(.9,self.distance)
        self.center = (point if self.pivot_point is None else self.pivot_point).copy()
        self.auto_fit = False
        self.update()

    def fit(self):
        if self.pose is None:
            return
        points = self.joints[[i for r, i in self.roles.items() if r != 'Root']]
        if self.placed is not None:
            points = np.vstack((points,prop_view.mesh(self.placed)[0]))
        lo, hi = points.min(0), points.max(0)
        hi[1] += .23
        lo[1] -= .09
        self.center = .5*(lo+hi)
        self.center[1] += .02
        _, basis = self._camera()
        width, _, depth = np.ptp((points - self.center) @ basis.T, axis=0)
        size = max(hi[1]-lo[1], width*self.height()/max(self.width(), 1))
        self.distance = max(.5, size*1.6 + depth*.25)
        self.auto_fit = True
        self.update()

    def _camera(self):
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        basis = np.array([[cy, 0, -sy], [-sy*sp, cp, -cy*sp], [-sy*cp, -sp, -cy*cp]])
        return self.center - self.distance*basis[2], basis

    def _project(self, points):
        eye, basis = self._camera()
        v = (points-eye) @ basis.T
        focal = .5*self.height()/math.tan(math.radians(20))
        xy = v[..., :2]*[focal, -focal]/np.maximum(.03, v[..., 2:])
        return xy + [.5*self.width(), .5*self.height()], v[..., 2]

    def _grid(self, painter):
        gradient = QRadialGradient(self.width()*.5, self.height()*.48, max(self.width(), self.height())*.7)
        gradient.setColorAt(0, QColor('#223147'))
        gradient.setColorAt(1, QColor('#101622'))
        painter.fillRect(self.rect(), gradient)
        if self.pose is None:
            return
        x, _, z = self.center.round()
        lines, kinds = [], []
        for k in range(-32, 33):
            v = k*.25
            lines.extend([[[x+v, 0, z-8], [x+v, 0, z+8]], [[x-8, 0, z+v], [x+8, 0, z+v]]])
            kinds.extend([k % 4 == 0]*2)
        lines = np.array(lines)
        _, depths = self._project(lines)
        # Clip in world space before projecting lines crossing the near plane.
        near = max(.05, self.distance*.08)
        for i in [0, 1]:
            mask = (depths[:, i] < near) & (depths[:, 1-i] >= near)
            f = (near-depths[mask, i])/(depths[mask, 1-i]-depths[mask, i])
            lines[mask, i] += (lines[mask, 1-i]-lines[mask, i])*f[:, None]
        xy, _ = self._project(lines)
        eye, _ = self._camera()
        focal = self.height()*.5/math.tan(math.radians(20))
        horizon = self.height()*.5 - focal*math.tan(self.pitch)
        edge = horizon + focal*eye[1]/(self.distance+6)
        for major, color in [(False, '#32496580'), (True, '#60536f8b')]:
            fade = QLinearGradient(0., edge, 0., edge + max(80., self.height()*.27))
            fade.setColorAt(0., QColor('#00496580'))
            fade.setColorAt(1., QColor(color))
            _lines(painter, xy[(np.array(kinds) == major) & (depths.max(1) >= near)], QBrush(fade), .9)
        ground = np.mean([self.joints[self.roles.get(r, self.roles['Hips'])] for r in ('LeftFoot', 'RightFoot')], axis=0)
        ground[1] = .002
        shadow = ground + .5*np.column_stack((_CIRCLE[:, 0], np.zeros(len(_CIRCLE)), _CIRCLE[:, 1]))
        xy, depth = self._project(shadow)
        if depth.min() > .03:
            bounds = QPolygonF([QPointF(*q) for q in xy]).boundingRect()
            shade = QRadialGradient(0., 0., 1.)
            shade.setColorAt(0., QColor('#8c02050c'))
            shade.setColorAt(1., QColor('#0002050c'))
            painter.save()
            painter.translate(bounds.center())
            painter.scale(bounds.width()*.5, bounds.height()*.5)
            painter.setBrush(shade)
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(QPointF(), 1., 1.)
            painter.restore()

    def _controls(self):
        xy, depth = self._project(self.joints)
        points = {r:xy[i] for r, i in self.roles.items() if depth[i] > .03}
        # A compact dot for the wrist at full height, individual knuckles when zoomed in.
        for side in ('LeftHand', 'RightHand'):
            if side in points and side+'Middle1' in points:
                if (np.linalg.norm(points[side]-points[side+'Middle1']) < 52
                        and not (self.role and self.role.startswith(side) and self.role != side)):
                    points = {r:q for r, q in points.items()
                              if not r.startswith(side) or r in (side, self.role)}
        return points

    def _handles(self):
        """Return axis polylines, sampled in the right-handed positive rotation direction."""
        if (not self.editable or self.role not in self.roles or self.tool == 'select' or
                (self.ik and not self._translate()) or
                (self.tool == 'rotate' and self.role == 'Root' and self.pivot_point is None)):
            return []
        root = self.role == 'Root'
        pivot = self.roles['Hips'] if root else self.roles[self.role]
        origin = self.joints[pivot] if self.pivot_point is None else self.pivot_point
        _, depth = self._project(origin)
        if depth <= .04:
            return []
        translate = self._translate()
        axes = np.eye(3) if translate or self.pivot_point is not None else self.world[pivot, :3, :3]
        if self.frozen is not None:
            # IK can move the pivot while rotating an elbow under a hand
            # lock. Follow that pivot, preserving the original ring axes.
            axes = self.frozen
        axes = axes / np.maximum(1.e-9, np.linalg.norm(axes, axis=0))
        radius = min(74, min(self.width(), self.height())*.135)
        scale = radius * 2 * math.tan(math.radians(20)) * depth / max(1, self.height())
        handles = []
        for axis in range(3):
            if translate:
                world = origin + np.array([[0.], [1.]])*scale*axes[:, axis]
            else:
                plane = axes[:, [(axis+1) % 3, (axis+2) % 3]]
                world = origin + scale*(_CIRCLE @ plane.T)
            xy, z = self._project(world)
            handles.append((xy, z <= depth, scale))
        return handles

    def _joint(self, cursor):
        points = self._controls()
        nearest = min(points, key=lambda r: np.linalg.norm(points[r]-cursor), default=None)
        if nearest and np.linalg.norm(points[nearest]-cursor) < 9:
            return nearest
        if self.skeleton:
            links = [(a, b) for a, b in self.links if a in points and b in points]
            best = min(((_nearest(np.array([points[a], points[b]]), cursor)[0], a) for a, b in links),
                       default=(float('inf'), None))
            if best[0] <= 5:
                return best[1]

    def _hit(self, cursor):
        if self.pose is None:
            return None
        hits = []
        handles = self._handles()
        if handles and self._translate() and np.max(np.abs(cursor-handles[0][0][0])) <= 7.:
            return self._screen_move(handles[0][2])
        for axis, (line, facing, scale) in enumerate(handles):
            distance, j = _nearest(line, cursor)
            tangent = line[j+1] - line[j]
            length = np.linalg.norm(tangent)
            if distance <= 6 and length > .25:
                if self._translate():
                    direction = self._arrow_direction(tangent, scale)
                else:
                    direction = tangent*(360/(len(line)-1))/max(length**2, 2.)
                hits.append((distance, axis, direction))
        if hits:
            _, axis, motion = min(hits, key=lambda hit: hit[0])
            return axis, motion
        return self._joint(cursor)

    def _drag_plane(self, axis):
        """Freeze the dragged ring in world space while the editor updates its pose."""
        if self._translate():
            return None
        i = self.roles[self.role]
        eye, basis = self._camera()
        axes = self.world[i,:3,:3] if self.pivot_point is None else np.eye(3)
        normal = axes[:,axis]
        offset = (self.joints[i] if self.pivot_point is None else self.pivot_point)-eye
        if abs(normal @ offset) < .18*np.linalg.norm(normal)*np.linalg.norm(offset):
            return None  # Edge-on ring. Use the projected tangent instead.
        xy = axes[:, [(axis+1) % 3, (axis+2) % 3]]
        xy = xy/np.linalg.norm(xy, axis=0)
        camera = basis @ np.column_stack((xy, offset))
        focal = self.height()*.5/math.tan(math.radians(20))
        screen = [[focal, 0., self.width()*.5], [0., -focal, self.height()*.5], [0., 0., 1.]]
        return np.linalg.inv(screen @ camera)

    def _draw_controls(self, painter):
        if self.pivot_point is not None:
            xy,z=self._project(self.pivot_point)
            if z>.03:
                painter.setBrush(QColor('#ffe09a'))
                painter.setPen(QPen(QColor('#263345'),1.7))
                painter.drawEllipse(QPointF(*xy),6.5,6.5)
        pts = self._controls()
        focus = self.active[0] if self.active is not None else self.hover
        if self.skeleton or self.mesh is None:
            for a, b in self.links:
                if a not in pts or b not in pts:
                    continue
                active = a in (self.role, focus)
                segment = [np.array([pts[a], pts[b]])]
                _lines(painter, segment, '#a6091424', 4 if active else 3.2)
                _lines(painter, segment, '#4ff2e1' if active else '#c78ad5fa', 2.5 if active else 1.4)
        for role, pt in pts.items():
            selected = role == self.role
            if not self.skeleton and not selected and role != focus and role not in self.locked and role not in self.released and self.mesh is not None:
                continue
            radius = 5 if selected or role == focus else 2 if role[-1:].isdigit() and 'Hand' in role else 3.2
            if selected or role == focus:
                painter.setBrush(QColor('#4059f7e4' if selected else '#50ffe579'))
                painter.setPen(Qt.NoPen)
                painter.drawEllipse(QPointF(*pt), 9., 9.)
            painter.setBrush(QColor('#59f7e4' if selected else '#ffeb91' if role == focus else '#c6e8fe'))
            painter.setPen(QPen(QColor('#132842'), 1.3))
            painter.drawEllipse(QPointF(*pt), radius, radius)
            if role in self.locked:
                # Keep the pivot clear so an active IK handle is still easy to pick.
                painter.setBrush(Qt.NoBrush)
                painter.setPen(QPen(QColor('#ffd780'), 1.7))
                painter.drawEllipse(QPointF(*pt), 8., 8.)
            if role in self.locked or role in self.released:
                x, y = pt + self.CONTACT_OFFSET
                closed = role in self.locked
                ink = QColor('#8b94a1' if role == self.contact_hover else '#ffd780' if closed else '#a6bed1')
                shackle = QRectF(x-3 if closed else x-1, y-6, 6, 8)
                sweep = 180 if closed else 120
                painter.setPen(QPen(QColor('#132842'), 4.5))
                painter.drawArc(shackle, 0, sweep*16)
                painter.setPen(QPen(ink, 2.))
                painter.drawArc(shackle, 0, sweep*16)
                painter.setBrush(ink)
                painter.setPen(QPen(QColor('#132842'), 1.2))
                painter.drawRoundedRect(QRectF(x-5, y-3, 10, 8), 2., 2.)
        handles = self._handles()
        for axis, (line, front, _) in enumerate(handles):
            chosen = focus == axis or (focus is None and self.axis == axis)
            color = QColor('#ffde69' if chosen else _AXES[axis])
            segments = np.stack((line[:-1], line[1:]), axis=1)
            _lines(painter, segments, '#9d0b1626', 5 if chosen else 4)
            if self._translate():
                _lines(painter, segments, color, 3.5 if chosen else 2.4)
                tip = line[1]
                v = (tip-line[0])/max(.01, np.linalg.norm(tip-line[0]))
                d = np.array([-v[1], v[0]])
                painter.setPen(Qt.NoPen)
                painter.setBrush(color)
                painter.drawPolygon(QPolygonF([QPointF(*pt) for pt in (tip+v*5, tip-v*9+d*5, tip-v*9-d*5)]))
            else:
                faint = QColor(color)
                faint.setAlpha(145 if chosen else 93)
                _lines(painter, segments[~front[:-1]], faint, 2.3 if chosen else 1.5)
                _lines(painter, segments[front[:-1]], color, 3.8 if chosen else 2.4)
        if handles and self._translate():
            x, y = handles[0][0][0]
            hot = focus == self.SCREEN or (focus is None and self.axis == self.SCREEN)
            painter.setBrush(QColor('#ffde69' if hot else '#1a3747'))
            painter.setPen(QPen(QColor('#132842' if hot else '#62edd8'), 1.7))
            painter.drawRect(QRectF(x-6., y-6., 12., 12.))
        if isinstance(focus, str) and focus in pts:
            text = self.fontMetrics().elidedText(focus, Qt.ElideRight, 200)
            width = self.fontMetrics().horizontalAdvance(text) + 18
            x, y = pts[focus]
            rect = QRectF(np.clip(x+13, 4, self.width()-width-4), np.clip(y-34, 4, self.height()-30), width, 26)
            painter.setBrush(QColor('#ed0c1828'))
            painter.setPen(QPen(QColor('#42617d'), 1))
            painter.drawRoundedRect(rect, 5, 5)
            painter.setPen(QColor('#d3f0ff'))
            painter.drawText(rect, Qt.AlignCenter, text)

    def _compass(self, painter):
        _, basis = self._camera()
        origin = np.array([self.width()-46., 46.])
        font = painter.font()
        font.setPixelSize(10)
        font.setBold(True)
        painter.setFont(font)
        for i in np.argsort(-basis[2]):
            tip = origin + basis[:2, i]*[26, -26]
            _lines(painter, [np.array([origin, tip])], _AXES[i], 1.7)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(_AXES[i]))
            painter.drawEllipse(QPointF(*tip), 7.5, 7.5)
            painter.setPen(QColor('#101725'))
            painter.drawText(QRectF(tip[0]-8, tip[1]-8, 16, 16), Qt.AlignCenter, 'XYZ'[i])

    def _rod_mesh(self):
        if self.prop is not None or not self.show_handle or self.grip is None:
            return None
        shaft = grip_lock.segment(self.grip, self.pose, self.frame, self.handle_locked)
        if shaft is None:
            return None
        from .object_view import geometry
        centre, axis, diameter, length = shaft
        x = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
        x /= max(np.linalg.norm(x), 1.e-8)
        basis = np.column_stack((x, axis, np.cross(x, axis)))
        unit, asset = geometry('Rod', self.grip[4] if len(self.grip)>4 else ())
        return (unit * [diameter, length, diameter]) @ basis.T + centre, asset

    def _software(self, painter):
        """Offscreen platform plugins do not support QOpenGLWidget."""
        parts = [prop_view.skin(self.mesh,self.pose)]
        if self.placed is not None:
            parts.append(prop_view.mesh(self.placed))
        rod = self._rod_mesh()
        if rod is not None:
            points, asset = rod
            parts.append((points,asset['faces'],np.tile(_ROD_COLOR,(len(points),1))))
        prop_view.software(self,painter,parts,self._project)

    def _draw(self):
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.Antialiasing)
            self._grid(painter)
            if self.mesh is not None and _GL and not self.error:
                painter.beginNativePainting()
                try:
                    from .character_gl import CharacterRenderer
                    if self.renderer is None:
                        self.renderer = CharacterRenderer()
                        self.renderer.mannequin = True
                    self.renderer.load(self.mesh, len(self.pose))
                    self.renderer.deform_frame(self.pose, self.frame)
                    self.renderer.draw(*self._camera(), self.width(), self.height())
                    if self.placed is not None:
                        if self.prop_renderer is None:
                            self.prop_renderer = CharacterRenderer()
                        prop_view.draw(self.prop_renderer,self.placed,self._camera(),self)
                    rod = self._rod_mesh()
                    if rod is not None:
                        from .rig_gl import RigRenderer
                        points, asset = rod
                        if self.rod_renderer is None:
                            self.rod_renderer = RigRenderer()
                        self.rod_renderer.load(asset)
                        self.rod_renderer.deform(points, points.tobytes())
                        self.rod_renderer.draw(*self._camera(), self.width(), self.height(),
                                               _ROD_COLOR, clear_depth=False)
                except Exception as error:
                    self.error = str(error)
                finally:
                    painter.endNativePainting()
            if self.mesh is not None and (not _GL or self.error):
                try:
                    self._software(painter)
                except (ImportError, ValueError, IndexError, KeyError) as error:
                    self.mesh = None
                    self.error = str(error)
            if self.pose is not None:
                self._draw_controls(painter)
            self._compass(painter)
        finally:
            painter.end()

    def paintEvent(self, event):
        if _GL:
            super().paintEvent(event)
        else:
            self._draw()

    def initializeGL(self):
        self.context().aboutToBeDestroyed.connect(self._release)

    def paintGL(self):
        self._draw()

    def _release(self):
        if self.renderer is not None or self.rod_renderer is not None or self.prop_renderer is not None:
            self.makeCurrent()
            for renderer in (self.renderer, self.rod_renderer, self.prop_renderer):
                if renderer is not None:
                    renderer.close()
            self.renderer = self.rod_renderer = self.prop_renderer = None
            self.doneCurrent()

    def cleanup(self):
        self._release()
        if self.loader:
            self.loader.close()
            self.loader.deleteLater()
            self.loader = None
        self.mesh = self.pose = self.active = self.last = self.hover = self.contact_press = None
        self.navigation = self.frozen = self.axis = self.click_role = None
        self.started = False
        self.grip = None
        self.prop = self.placed = None
        self.handle_locked = False
        self.locked = self.released = self.passive_locks = frozenset()

    def closeEvent(self, event):
        self.cleanup()
        super().closeEvent(event)

    def resizeEvent(self, event):
        if self.auto_fit:
            self.fit()
        super().resizeEvent(event)

    def _screen_move(self, scale):
        # Freeze the camera basis and centimetres per pixel at the picked
        # joint's depth. The pivot may move during IK while dragging.
        _, basis = self._camera()
        radius = min(74, min(self.width(), self.height())*.135)
        return self.SCREEN, np.stack((basis[0], -basis[1]))*(100*scale/radius)

    def _arrow_direction(self, tangent, scale):
        # A nearly end-on arrow has no useful screen direction. A horizontal
        # sweep still edits the chosen axis at the normal on-screen scale.
        radius = min(74, min(self.width(), self.height())*.135)
        if np.linalg.norm(tangent) < radius*.2:
            return np.array([100*scale/radius, 0.])
        return tangent*(100*scale/(tangent @ tangent))

    def _middle_axis(self):
        """Middle drag uses the last picked axis from any point in the view."""
        lines = self._handles()
        if not lines:
            return None
        axis = self.axis if self.axis is not None else (self.hover if isinstance(self.hover, int) else 0)
        if self._translate():
            if axis == self.SCREEN:
                return self._screen_move(lines[0][2])
            line, _, scale = lines[axis]
            return axis, self._arrow_direction(line[-1]-line[0], scale)
        # A horizontal sweep turns the chosen local ring even if edge-on.
        return axis, np.array([.5, 0.])

    def mousePressEvent(self, event):
        if self.last is not None:
            return
        self.setFocus(Qt.MouseFocusReason)
        self.button = button = event.button()
        point = _point(event)
        if self.picking_pivot and not event.modifiers() & Qt.AltModifier:
            if button==Qt.LeftButton:
                spot=self.pick_prop_pivot(point)
                if spot is not None:
                    self.pivotPicked.emit(spot)
            if button==Qt.RightButton:
                self.pivotPicked.emit(None)
            self.button=None
            self.update()
            return
        if button == Qt.LeftButton and not event.modifiers() & (Qt.AltModifier | Qt.ShiftModifier):
            role = self._contact_badge_hit(point)
            if role:
                self.manipulatorPressed.emit()
                self.contact_press = role, point
                event.accept()
                return
        hit = None
        if event.modifiers() & Qt.AltModifier:
            self.navigation = {Qt.LeftButton:'orbit', Qt.MiddleButton:'pan', Qt.RightButton:'dolly'}.get(button)
        elif button == Qt.MiddleButton:
            hit = self._middle_axis()
            if hit is None:
                self.navigation = 'pan'
        elif button == Qt.RightButton:
            self.navigation = 'pan'
        elif button == Qt.LeftButton:
            hit = self._hit(point)
            if event.modifiers() & Qt.ShiftModifier and not isinstance(hit, tuple):
                self.navigation = 'pan'
            elif isinstance(hit, str):
                self.selected.emit(hit)
                self.update()
                return
            elif hit is None and self.tool != 'select':
                self.navigation = 'orbit'
        if isinstance(hit, tuple):
            # Keep the picked frame and its contact locks stable, even if the
            # mouse pauses on a ring before travelling far enough to edit.
            self.manipulatorPressed.emit()
            self.active = hit
            self.precise = bool(event.modifiers() & Qt.ShiftModifier)
            self.axis = hit[0]
            self.plane = self._drag_plane(self.axis) if button == Qt.LeftButton else None
            # A ring can cover another joint. A click picks that joint, while
            # a drag still uses the original ring until the button is released.
            self.click_role = self._joint(point) if button == Qt.LeftButton and self.axis != self.SCREEN else None
            self.frozen = (None if self._translate() else np.eye(3) if self.pivot_point is not None
                           else self.world[self.roles[self.role], :3, :3].copy())
        if self.navigation or self.active is not None:
            self.last = point
            self.setCursor(Qt.ClosedHandCursor)
        self.update()

    def mouseMoveEvent(self, event):
        cursor = _point(event)
        if self.last is None:
            if self.picking_pivot:
                self.setCursor(Qt.CrossCursor)
                return
            badge = self._contact_badge_hit(cursor)
            hit = None if badge else self._hit(cursor)
            hover = badge or (hit[0] if isinstance(hit, tuple) else hit)
            if self.hover != hover or self.contact_hover != badge:
                self.hover, self.contact_hover = hover, badge
                self.setCursor(Qt.PointingHandCursor if hover is not None else Qt.ArrowCursor)
                self.update()
            return
        delta = cursor-self.last
        if self.active is not None and not self.started and np.linalg.norm(delta) < 2.:
            return
        self.last = cursor
        if self.active is not None:
            axis, direction = self.active
            amount = delta @ direction
            if self.plane is not None:
                a, b = (self.plane @ [*point, 1.] for point in (cursor-delta, cursor))
                if a[2] > 0 and b[2] > 0:
                    amount = math.degrees(math.atan2(a[0]*b[1]-a[1]*b[0], a[0]*b[0]+a[1]*b[1]))
                    if abs(amount) > 90:
                        return  # Ignore a jump through the pivot.
            if np.linalg.norm(amount) > 1.e-5:
                if not self.started:
                    self.dragStarted.emit()
                    self.started = True
                precise = self.precise or event.modifiers() & Qt.ShiftModifier
                amount *= .2 if precise else 1.
                if axis == self.SCREEN:
                    self.planeDragged.emit(amount)
                else:
                    self.dragged.emit(axis, float(amount))
        else:
            if self.navigation == 'orbit':
                self.yaw -= delta[0]*.008
                self.pitch = np.clip(self.pitch+delta[1]*.006, -1.5, 1.5)
            elif self.navigation == 'dolly':
                self.distance = float(np.clip(self.distance*math.exp(np.clip((delta[1]-delta[0])*.009, -8., 8.)), .15, 80.))
            else:
                _, basis = self._camera()
                scale = 2*self.distance*math.tan(math.radians(20))/max(1, self.height())
                self.center += (-basis[0]*delta[0]+basis[1]*delta[1])*scale
            self.auto_fit = False
        self.update()

    def _end_drag(self, cancel):
        if self.last is None:
            return False
        started, role = self.started, self.click_role
        self.last = self.active = self.hover = self.navigation = self.frozen = self.click_role = None
        self.started = False
        self.precise = False
        self.unsetCursor()
        if started:
            (self.dragCancelled if cancel else self.dragFinished).emit()
        elif not cancel and role is not None and role != self.role:
            self.selected.emit(role)
        self.update()
        return True

    def cancel_drag(self):
        return self._end_drag(True)

    def mouseReleaseEvent(self, event):
        if self.contact_press is not None and event.button() == Qt.LeftButton:
            role, start = self.contact_press
            self.contact_press = None
            point = _point(event)
            if np.linalg.norm(point-start) < 6 and self._contact_badge_hit(point) == role:
                self.contactClicked.emit(role)
            event.accept()
            return
        if self.last is not None and event.button() == self.button:
            self._end_drag(False)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape and self.cancel_drag():
            event.accept()
            return
        if self.active is not None and event.key() == Qt.Key_Shift:
            self.precise = True
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key_Shift:
            self.precise = False
        super().keyReleaseEvent(event)

    def leaveEvent(self, event):
        self.hover = self.contact_hover = None
        self.update()
        super().leaveEvent(event)

    def wheelEvent(self, event):
        if self.last is not None:
            event.accept()
            return
        # Zoom around the cursor's point on the focus plane, useful for individual fingers.
        _, basis = self._camera()
        xy = _point(event)-[self.width()/2, self.height()/2]
        distance = np.clip(self.distance*math.exp(-event.angleDelta().y()*.001), .15, 80.)
        scale = (self.distance-distance)*2*math.tan(math.radians(20))/max(1, self.height())
        self.center += (basis[0]*xy[0]-basis[1]*xy[1])*scale
        self.distance, self.auto_fit = distance, False
        self.update()
        event.accept()

    def mouseDoubleClickEvent(self, event):
        if (event.button() == Qt.LeftButton and not event.modifiers() & (Qt.AltModifier | Qt.ShiftModifier)
                and not self.picking_pivot and self._contact_badge_hit(_point(event))):
            self.mousePressEvent(event)
            return
        if not event.modifiers() & Qt.AltModifier and self.last is None:
            hit = self._joint(_point(event)) if self.pose is not None else None
            if hit:
                self.selected.emit(hit)
                self.frame_selected()
            else:
                self.fit()
