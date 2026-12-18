"""Mark the visible axis of a prop on any frame. Track only the prepared take."""
from zipfile import BadZipFile

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QThread, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QLabel, QProgressBar, QPushButton,
                               QSlider, QSpinBox, QVBoxLayout, QWidget)

from .language import localized as L


class _Tracker(QThread):
    progress = Signal(int,int)

    def __init__(self, owner, marks):
        super().__init__(owner)
        self.project,self.n,self.size = owner.project,owner.n,owner.video_size
        self.prop,self.marks = owner.prop,marks
        self.automatic = sorted(owner.automatic)
        self.result = self.error = None

    def advance(self, done, total):
        if self.isInterruptionRequested():
            raise InterruptedError()
        self.progress.emit(done,total)

    def run(self):
        try:
            from .prop_tracking import track
            from .prop_binding import bind
            from .prop_auto import confidence
            rows = track(self.project/'input.mp4',self.n,self.marks,progress=self.advance)
            automatic = self.automatic
            confidence(rows,self.size,automatic,self.marks)
            self.result = bind(self.project,self.size,self.prop,self.marks,rows)
            if automatic:
                self.result['automatic'] = automatic
        except InterruptedError:
            pass
        except Exception as exc:
            self.error = str(exc)


class _Canvas(QWidget):
    picked = Signal(float,float)
    clear = Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(320,210)
        self.setCursor(Qt.CrossCursor)
        self.image = QImage()
        self.actor_box = None
        self.line = []
        self.color = QColor('#5ef1d4')
        self.zoom = 1.
        self.focus = QPointF(.5,.5)

    def image_rect(self):
        width,height = max(1,self.image.width()),max(1,self.image.height())
        s = min(self.width()/width,self.height()/height)*self.zoom
        w,h = width*s,height*s
        def start(limit,size,at):
            if size <= limit:
                return (limit-size)*.5
            return max(limit-size,min(0.,limit*.5-size*at))
        return QRectF(start(self.width(),w,self.focus.x()),start(self.height(),h,self.focus.y()),w,h)

    def uv(self, pt):
        rect = self.image_rect()
        return QPointF((pt.x()-rect.x())/rect.width(),(pt.y()-rect.y())/rect.height())

    def mousePressEvent(self, event):
        if event.button()==Qt.RightButton:
            self.clear.emit()
        elif event.button()==Qt.LeftButton and not self.image.isNull():
            uv = self.uv(event.position())
            if 0.<=uv.x()<=1. and 0.<=uv.y()<=1.:
                self.picked.emit(uv.x(),uv.y())

    def wheelEvent(self,event):
        uv = self.uv(event.position())
        old = self.zoom
        self.zoom = float(np.clip(old * 1.3**(event.angleDelta().y()/120.),1.,9.))
        if self.zoom==1.:
            self.focus = QPointF(.5,.5)
        else:
            rect = self.image_rect()
            self.focus = uv-QPointF((event.position().x()-self.width()/2)/rect.width(),
                                     (event.position().y()-self.height()/2)/rect.height())
        self.update()
        event.accept()

    def paintEvent(self,event):
        p = QPainter(self)
        try:
            p.fillRect(self.rect(),QColor('#080e17'))
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.setRenderHint(QPainter.Antialiasing)
            r = self.image_rect()
            p.drawImage(r,self.image)
            if self.actor_box is not None:
                a,b,c,d = self.actor_box
                p.setPen(QPen(QColor('#99c7fc'),1.,Qt.DashLine))
                p.drawRect(QRectF(r.x()+a*r.width(),r.y()+b*r.height(),(c-a)*r.width(),(d-b)*r.height()))
            pts = [QPointF(r.x()+x*r.width(),r.y()+y*r.height()) for x,y in self.line]
            for color,width in [(QColor('#0b1525'),4.),(self.color,2.)]:
                p.setPen(QPen(color,width))
                if len(pts)==2:
                    p.drawLine(*pts)
                for i,pt in enumerate(pts):
                    p.drawEllipse(pt,5.,5.)
                    p.drawText(pt+QPointF(8.,-6.),'AB'[i])
        finally:
            p.end()


def _button(layout, name, fn):
    btn = QPushButton(name)
    btn.setAutoDefault(False)
    btn.clicked.connect(fn)
    layout.addWidget(btn)
    return btn


class TrackDialog(QDialog):
    def __init__(self, parent, project, frames, frame, prop):
        super().__init__(parent)
        self.setObjectName('keys')
        self.setWindowTitle(L('Video tracking  /  Prop','Отслеживание предмета по видео'))
        self.resize(910,min(760,self.screen().availableGeometry().height()-88))
        self.project,self.prop,self.n = project,prop,frames
        self.worker = self.pending = None
        self.cancelled = False
        self.cap = cv2.VideoCapture(str(project/'input.mp4'))
        self.video_size = [int(self.cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT)]
        count = round(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        editor = getattr(parent,'editor',None)
        fps = getattr(editor,'fps',None)
        if (not self.cap.isOpened() or min(self.video_size)<1 or frames!=count or
                (fps and abs(self.cap.get(cv2.CAP_PROP_FPS)-fps)>.05)):
            self.cap.release()
            raise ValueError(L('Video and character take must match in frame count and rate.',
                               'Число кадров и частота видео должны совпадать с анимацией персонажа.'))
        self.boxes = None
        if getattr(editor,'prop_multi',False):
            from .camera_tracks import load_array
            try:
                boxes = load_array(project/'tracking.npz','boxes')
                if boxes.shape==(frames,4):
                    self.boxes = boxes/(self.video_size*2)
            except (OSError,ValueError,TypeError,KeyError,BadZipFile,EOFError):
                pass
        old = prop.get('track')
        self.result_track = old if old and old['size']==self.video_size else None
        self.marks = {f:[x,y,u,v] for f,x,y,u,v in (self.result_track or {}).get('marks',[])}
        self.automatic = set((self.result_track or {}).get('automatic',[]))
        layout = QVBoxLayout(self)
        hints = {
            'rifle': L('A  Stock      B  Front end','A  Приклад      B  Передний конец ствола'),
            'pistol': L('A  Rear of slide      B  Front of slide','A  Задний край затвора      B  Передний край затвора'),
            'sword': L('A  Guard      B  Tip','A  Гарда      B  Остриё')}
        actor = getattr(editor,'prop_actor','')
        hint = hints.get(prop['kind'], L('A  Base      B  Tip','A  Основание      B  Конец'))
        title = QLabel((actor[:48]+'    ·    ' if actor else '')+hint)
        title.setTextFormat(Qt.PlainText)
        title.setWordWrap(True)
        title.setObjectName('title')
        layout.addWidget(title)
        line = QLabel(L('Click A and B on one clear frame. Wheel to zoom. Add a new pair after an occlusion.',
                        'Отметьте A и B на чётком кадре. Колесо меняет масштаб. После перекрытия добавьте ещё одну пару.'))
        line.setWordWrap(True)
        if self.automatic:
            line.setText(L('Blue references were found automatically. To correct the axis, click A and B on a clear frame.',
                           'Синие метки найдены автоматически. Для поправки нажмите A и B на чётком кадре.'))
        layout.addWidget(line)
        self.canvas = _Canvas()
        self.canvas.picked.connect(self.pick)
        self.canvas.clear.connect(self.clear)
        layout.addWidget(self.canvas,1)
        nav = QHBoxLayout()
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(1,frames)
        self.counter = QSpinBox()
        self.counter.setRange(1,frames)
        self.counter.setSuffix(f' / {frames}')
        self.counter.setKeyboardTracking(False)
        self.counter.valueChanged.connect(self.slider.setValue)
        self.slider.valueChanged.connect(self.seek)
        nav.addWidget(self.slider,1)
        nav.addWidget(self.counter)
        layout.addLayout(nav)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.bar = QProgressBar()
        self.bar.hide()
        layout.addWidget(self.bar)
        buttons = QHBoxLayout()
        self.erase = _button(buttons,L('Clear frame','Снять метки'),self.clear)
        self.recalc = _button(buttons,L('Track clip','Рассчитать трек'),self.start)
        self.recalc.setObjectName('neural')
        buttons.addStretch()
        self.cancel = _button(buttons,L('Cancel','Отмена'),self.reject)
        self.apply = _button(buttons,L('Use track','Использовать трек'),self.accept)
        self.apply.setObjectName('main')
        layout.addLayout(buttons)
        self.slider.blockSignals(True)
        self.slider.setValue(frame+1)
        self.slider.blockSignals(False)
        self.seek(frame+1)

    def seek(self, number):
        self.counter.setValue(number)
        self.frame = number-1
        self.pending = None
        self.cap.set(cv2.CAP_PROP_POS_FRAMES,self.frame)
        ok, bgr = self.cap.read()
        self.canvas.actor_box = None
        if self.boxes is not None and np.isfinite(self.boxes[self.frame]).all():
            self.canvas.actor_box = np.clip(self.boxes[self.frame],0.,1.)
        if ok:
            h,w = bgr.shape[:2]
            self.canvas.image = QImage(bgr.data,w,h,bgr.strides[0],QImage.Format_BGR888).copy()
        else:
            self.canvas.image = QImage()
        self.refresh()

    def pick(self,x,y):
        if self.pending is None:
            self.pending = [x,y]
        else:
            if np.linalg.norm((np.asarray(self.pending)-[x,y])*self.video_size)<max(5.,max(self.video_size)*.004):
                self.status.setText(L('Pick a more distant point B.','Выберите точку B дальше от A.'))
                return
            self.marks[self.frame] = [*self.pending,x,y]
            self.automatic.discard(self.frame)
            self.pending = self.result_track = None
        self.refresh()

    def clear(self):
        if self.pending is not None:
            self.pending = None
        elif self.frame in self.marks:
            del self.marks[self.frame]
            self.automatic.discard(self.frame)
            self.result_track = None
        self.refresh()

    def refresh(self):
        active = self.pending is None and self.worker is None
        self.recalc.setEnabled(bool(self.marks) and active)
        self.erase.setEnabled(self.worker is None and (self.frame in self.marks or self.pending is not None))
        self.apply.setEnabled(active and self.result_track is not None)
        color = '#70b5ff' if self.frame in self.automatic and self.pending is None else '#ffcb79'
        points = self.marks.get(self.frame,[])
        labels = ', '.join(str(f+1) for f in sorted(self.marks)[:9])
        msg = L('Marked frames  ','Кадры с метками  ')+(labels or '—')
        if self.pending is not None:
            points = self.pending
            msg = L('Select B. Right-click to cancel.','Укажите точку B. Правая кнопка мыши отменяет выбор.')
        elif self.result_track:
            sample = self.result_track['samples'][self.frame]
            if self.frame not in self.marks:
                points = sample[:4] if sample[4] else []
                color = '#5ef1d4'
            msg += '    ·    '+(L('Track ','Трек ')+f'{sample[4]:.0%}' if sample[4] else
                                   L('Occlusion · Using hands','Перекрытие · По кистям'))
            msg += L('    ·    Frames tracked  ','    ·    Отслежено кадров  ')+f'{self.coverage()} / {self.n}'
        self.canvas.line = list(zip(points[::2],points[1::2]))
        self.canvas.color = QColor(color)
        self.canvas.update()
        self.status.setText(msg)

    def coverage(self):
        return sum(row[4]>0. for row in self.result_track['samples'])

    def start(self):
        if self.worker or not self.marks or self.pending is not None:
            return
        marks = [[f,*v] for f,v in sorted(self.marks.items())]
        self.worker = _Tracker(self,marks)
        self.worker.progress.connect(self.progress)
        self.worker.finished.connect(self.finished_tracking)
        self.canvas.setEnabled(False)
        self.bar.setRange(0,0)
        self.bar.show()
        self.refresh()
        self.status.setText(L('Tracking in both directions…','Отслеживание вперёд и назад…'))
        self.worker.start()

    def progress(self,done,total):
        self.bar.setRange(0,total)
        self.bar.setValue(done)

    def finished_tracking(self):
        worker,self.worker = self.worker,None
        if worker is None:
            return
        worker.deleteLater()
        self.canvas.setEnabled(True)
        self.bar.hide()
        if self.cancelled:
            super().reject()
            return
        self.result_track = worker.result
        self.refresh()
        if worker.error:
            self.status.setText(L('Tracking failed. ','Ошибка отслеживания. ')+worker.error)

    def reject(self):
        if self.worker is not None:
            self.cancelled = True
            self.worker.requestInterruption()
            self.cancel.setEnabled(False)
            return
        super().reject()

    def release(self):
        if self.worker is not None:
            self.worker.requestInterruption()
            self.worker.wait()
        self.cap.release()
