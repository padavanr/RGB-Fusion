"""Two-lane dope sheet. Drag a key on the channel lane or the entire pose on the layer lane."""
import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QToolTip, QWidget

from .language import localized as L
from .retarget.contact_lock import ENDS


class Timeline(QWidget):
    seek = Signal(int)
    moved = Signal(int, int, bool)
    weightMoved = Signal(int, int)
    contact = Signal(str)
    auditPeak = Signal(int, str)

    def __init__(self, total, parent=None):
        super().__init__(parent)
        self.total = total
        self.frame = 0
        self.left = 111
        self.drag = None
        self.keys = (set(), set())
        self.weight_keys = set()
        self.bands = []
        self.contact_keys = {}
        self.contact_plan = None
        self.audit = self._bars = None
        self._resize_rows()
        self.setMouseTracking(True)
        self.setToolTip(L('Drag a diamond to retime a pose or a joint on this layer.',
                          'Тяните ромб, чтобы передвинуть позу или ключ одной кости на слое.'))

    pivot_track = False

    def tracks(self, layer, role):
        self.pivot_track=bool(layer.get('pivot'))
        self.weight_keys={f for f,_ in layer.get('weight_keys',[])}
        self._resize_rows()
        self.keys = ({key[0] for rows in layer['keys'].values() for key in rows},
                     {key[0] for key in layer['keys'].get(role, [])})
        self.update()

    def contacts(self, plan):
        if self.contact_plan is plan:
            return
        self.contact_plan = plan
        self.bands = []
        for i,role in enumerate(ENDS):
            if role not in plan:
                continue
            track = plan[role]
            weight = track[2]
            pinned = track[3] if len(track)>3 else np.zeros(len(weight), bool)
            for mask, color in [(weight>0., '#35546b'), (weight>=.999, '#43cdb5' if i < 2 else '#958ae8'),
                                (pinned, '#f7be66')]:
                for a,b in np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2):
                    self.bands.append((i,a,b,color))
        self._resize_rows()
        self.update()

    def set_contact_keys(self, keys):
        self.contact_keys = {role: dict(rows) for role, rows in keys.items() if rows}
        self._resize_rows()
        self.update()

    def _weight_y(self):
        return 113 if self.audit is not None else 108

    def _bands_y(self):
        return self._weight_y()+17 if self.weight_keys else 98

    def _resize_rows(self):
        self.setFixedHeight(self._bands_y()+(45 if self.bands or self.contact_keys else 0))

    def scale(self):
        return max(1, self.width()-self.left-24)/max(1, self.total-1)

    def x(self, frame):
        return self.left+frame*self.scale()

    def index(self, x):
        return min(self.total-1, max(0, round((x-self.left)/self.scale())))

    def set_audit(self, report):
        self.audit = report
        self._bars = None
        self._resize_rows()
        self.update()

    def _lane(self, lane):
        return (43+22*lane) if self.audit is not None else (48+32*lane)

    def _peak(self, point):
        if self.audit is not None and 76 <= point.y() < 98:
            for peak in self.audit['peaks']:
                if self.x(peak['start'])-6 <= point.x() <= self.x(peak['end'])+6:
                    return peak

    def hit(self, point):
        if self.weight_keys and abs(point.y()-self._weight_y())<=10:
            near=min(self.weight_keys,key=lambda f:abs(self.x(f)-point.x()))
            if abs(self.x(near)-point.x())<=7:
                return near,2
            return None
        lane = 0 if point.y() < self._lane(1)-11 else 1
        if abs(point.y()-self._lane(lane)) <= 10 and self.keys[lane]:
            hit = min(self.keys[lane], key=lambda k: abs(self.x(k)-point.x()))
            if abs(self.x(hit)-point.x()) <= 7:
                return hit, lane

    def _contact_row(self, point):
        row = int((point.y()-self._bands_y())//11)
        return ENDS[row] if 0 <= row < len(ENDS) else None

    def _contact_marker(self, point):
        role = self._contact_row(point)
        keys = self.contact_keys.get(role, {})
        if keys:
            frame = min(keys, key=lambda f: abs(self.x(f)-point.x()))
            if abs(self.x(frame)-point.x()) <= 6:
                return role, frame, keys[frame]
        return None

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            peak = self._peak(e.position())
            if peak:
                self.drag = None
                self.auditPeak.emit(peak['frame'], peak['role'])
                return
            row = self._contact_row(e.position())
            if (self.bands or self.contact_keys) and row:
                self.contact.emit(row)
                marker = self._contact_marker(e.position())
                if marker:
                    self.drag = None
                    self.seek.emit(marker[1])
                    return
            self.drag = self.hit(e.position())
            self.seek.emit(self.drag[0] if self.drag else self.index(e.position().x()))

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.LeftButton:
            self.seek.emit(self.index(e.position().x()))
        else:
            self.setCursor(Qt.SizeHorCursor if self.hit(e.position()) else Qt.PointingHandCursor)
            marker = self._contact_marker(e.position())
            if marker:
                _, frame, state = marker
                label = L('Released','Свободно') if state == 'free' else L('Locked','Закреплено')
                QToolTip.showText(e.globalPosition().toPoint(), f'{label} · {frame+1}', self)
            peak = self._peak(e.position())
            if peak:
                from .motion_audit_ui import describe
                QToolTip.showText(e.globalPosition().toPoint(), describe(peak), self)

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self.drag:
            frame, lane = self.drag
            self.drag = None
            if self.frame != frame:
                if lane==2:
                    self.weightMoved.emit(frame,self.frame)
                else:
                    self.moved.emit(frame, self.frame, lane == 0)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor('#101827'))
        for i, label in enumerate([L('Layer', 'Слой'), L('Track','Ось') if self.pivot_track else L('Joint', 'Кость')]):
            h = 10 if self.audit is not None else 15
            p.fillRect(0, self._lane(i)-h, self.width(), h*2, QColor('#1a2639' if not i else '#192234'))
            p.setPen(QColor('#a1b5d1'))
            p.drawText(16, self._lane(i)+5, label)
        if self.weight_keys:
            y=self._weight_y()
            p.fillRect(0,y-11,self.width(),22,QColor('#223044'))
            p.setPen(QColor('#b7cfff'))
            p.drawText(16,y+5,L('Weight','Вес слоя'))
        scale = self.scale()
        unit = 10**max(0, int(math.log10(58/scale)))
        step = next(s*unit for s in (1, 2, 5, 10) if s*unit*scale >= 56)
        for k in range(0, self.total, max(1, step//5)):
            x = round(self.x(k))
            p.setPen(QColor('#40506b'))
            p.drawLine(x, 25, x, 30)
        for k in range(0, self.total, step):
            x = round(self.x(k))
            p.setPen(QColor('#2c394f'))
            p.drawLine(x, 26, x, self.height())
            if abs(self.frame-k)*scale > 34:
                p.setPen(QColor('#9eafca'))
                p.drawText(QRectF(x-24, 2, 48, 23), Qt.AlignCenter, str(k+1))
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        for lane, keys in enumerate(self.keys):
            y = self._lane(lane)
            p.setBrush(QColor('#54dabe' if not lane else '#f7be66'))
            for x in {round(self.x(k)) for k in keys}:
                p.drawPolygon(QPolygonF([QPointF(x+dx,y+dy) for dx,dy in ((0,-6),(6,0),(0,6),(-6,0))]))
        if self.weight_keys:
            p.setBrush(QColor('#a59cfc'))
            y=self._weight_y()
            for x in {round(self.x(k)) for k in self.weight_keys}:
                p.drawPolygon(QPolygonF([QPointF(x+dx,y+dy) for dx,dy in ((0,-5),(5,0),(0,5),(-5,0))]))
        if self.audit is not None:
            p.setPen(QColor('#b5cbe6'))
            p.drawText(16, 92, L('Audit', 'Проверка'))
            p.fillRect(self.left, 78, self.width()-self.left-23, 18, QColor('#122b35'))
            if self._bars is None or self._bars[0] != self.width():
                # Downsample by maximum, so a one-frame spike survives zooming out.
                bins = np.zeros(self.width())
                x = np.rint(self.left+np.arange(self.total)*scale).astype(int)
                np.maximum.at(bins,np.clip(x,0,len(bins)-1),self.audit['risk'])
                self._bars = self.width(), [(int(i),bins[i]) for i in np.flatnonzero(bins>.05)]
            width = max(2., min(scale, 9.))
            for x,risk in self._bars[1]:
                h = min(17., max(2., risk*10))
                color = '#ff696c' if risk>1.5 else '#ffba59' if risk>1. else '#38828c'
                p.fillRect(QRectF(x-width*.5,96.-h,width,h),QColor(color))
        if self.bands or self.contact_keys:
            p.setPen(QColor('#a1b5d1'))
            p.drawText(16, self._bands_y()+15, L('Feet  L / R', 'Стопы  Л / П'))
            p.drawText(16, self._bands_y()+37, L('Hands  L / R', 'Кисти  Л / П'))
            p.setPen(Qt.NoPen)
            for i,a,b,color in self.bands:
                left = self.x(a) - min(4., scale*.5)
                end = self.x(b-1) + min(4., scale*.5)
                p.fillRect(QRectF(left, self._bands_y()+2+i*11, max(1., end-left), 7), QColor(color))
            for i,role in enumerate(ENDS):
                y = self._bands_y() + 5.5 + i*11
                for frame, state in self.contact_keys.get(role, {}).items():
                    x = self.x(frame)
                    p.setPen(QPen(QColor('#d2dfef'), 1.))
                    p.setBrush(QColor('#465568' if state == 'free' else '#f7be66'))
                    p.drawPolygon(QPolygonF([QPointF(x+dx,y+dy)
                                             for dx,dy in ((0,-4),(4,0),(0,4),(-4,0))]))
        x = self.x(self.frame)
        p.setPen(QPen(QColor('#6fb6ff'), 1.5))
        p.drawLine(QPointF(x, 21), QPointF(x, self.height()))
        p.setBrush(QColor('#82c6ff'))
        r = QRectF(x-22, 3, 44, 20)
        p.drawRoundedRect(r, 4, 4)
        p.setPen(QColor('#0d1b32'))
        p.drawText(r, Qt.AlignCenter, str(self.frame+1))
        p.end()
