"""Set the scale of a fixed-camera Fusion take from a measured floor segment."""

import math
from pathlib import Path

from PySide6.QtCore import QLocale, QPointF, QProcess, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .language import localized as L
from .video import executable


class _FloorImage(QWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(320, 180)
        self.setCursor(Qt.CrossCursor)
        self.frame = QImage()
        self.points = []
        self.drag = None

    def image_rect(self):
        size = self.frame.size().scaled(self.size(), Qt.KeepAspectRatio)
        return QRectF(
            (self.width() - size.width()) / 2,
            (self.height() - size.height()) / 2,
            size.width(),
            size.height(),
        )

    def _markers(self):
        rect = self.image_rect()
        return [
            rect.topLeft() + QPointF(x * rect.width(), y * rect.height())
            for x, y in self.points
        ]

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#10151d"))
        if self.frame.isNull():
            return
        painter.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        painter.drawImage(self.image_rect(), self.frame)
        markers = self._markers()
        for color, line, ring in [("#10151d", 5, 5), ("#61ffe1", 2, 2)]:
            if len(markers) == 2:
                painter.setPen(QPen(QColor(color), line))
                painter.drawLine(*markers)
            painter.setPen(QPen(QColor(color), ring))
            for point in markers:
                painter.drawEllipse(point, 7, 7)
                painter.drawPoint(point)

    def clear(self):
        self.points.clear()
        self.drag = None
        self.update()
        self.changed.emit()

    def mousePressEvent(self, event):
        if self.frame.isNull() or event.button() != Qt.LeftButton:
            return
        pos = event.position()
        if not self.image_rect().contains(pos):
            return
        for i, marker in enumerate(self._markers()):
            if (marker - pos).manhattanLength() <= 12:
                self.drag = i
                return
        if len(self.points) == 2:
            self.points.clear()
        self.drag = len(self.points)
        self.points.append(None)
        self._move_point(pos)

    def mouseMoveEvent(self, event):
        if self.drag is not None and event.buttons() & Qt.LeftButton:
            self._move_point(event.position())

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drag = None

    def _move_point(self, pos):
        rect = self.image_rect()
        offset = pos - rect.topLeft()
        self.points[self.drag] = [
            min(1.0, max(0.0, offset.x() / rect.width())),
            min(1.0, max(0.0, offset.y() / rect.height())),
        ]
        self.update()
        self.changed.emit()


class _CalibrationDialog(QDialog):
    def __init__(self, parent, video, start_seconds, initial):
        super().__init__(parent)
        self.setWindowTitle(
            L("Precision · Floor calibration", "По масштабу · Калибровка пола")
        )
        self.seconds = max(0.0, float(start_seconds))
        self.initial = initial if isinstance(initial, dict) else {}
        layout = QVBoxLayout(self)
        instructions = QLabel(
            L(
                "Use a fixed camera without zoom and a level floor. Mark two points a known distance apart "
                "on the floor near the path, well below the horizon. Drag to adjust the markers.",
                "Камера должна быть неподвижной, угол обзора — постоянным. "
                "На ровном полу рядом с траекторией отметьте две точки с известным расстоянием между ними. "
                "Выберите точки заметно ниже линии горизонта. Метки можно перетаскивать.",
            )
        )
        instructions.setWordWrap(True)
        layout.addWidget(instructions)
        self.image = _FloorImage()
        layout.addWidget(self.image, 1)
        fields = QHBoxLayout()
        layout.addLayout(fields)
        self.stature = QDoubleSpinBox()
        self.distance = QDoubleSpinBox()
        for spin, name, key, scale in [
            (
                self.stature,
                L("Actor height (cm)", "Рост человека (см)"),
                "height_m",
                100,
            ),
            (
                self.distance,
                L("Floor distance (m)", "Длина отрезка (м)"),
                "distance_m",
                1,
            ),
        ]:
            spin.setLocale(QLocale(L("en_US", "ru_RU")))
            spin.setDecimals(1 if scale == 100 else 2)
            spin.setRange(0, 250 if scale == 100 else 100)
            spin.setSingleStep(1 if scale == 100 else 0.1)
            spin.setSpecialValueText("—")
            value = self.initial.get(key)
            if isinstance(value, (int, float)) and 0 < value * scale <= spin.maximum():
                spin.setValue(value * scale)
            fields.addWidget(QLabel(name))
            fields.addWidget(spin)
            spin.valueChanged.connect(self._validate)
        fields.addStretch()
        self.reset = QPushButton(L("Reset points", "Сбросить точки"))
        self.reset.setAutoDefault(False)
        self.reset.clicked.connect(self.image.clear)
        fields.addWidget(self.reset)
        self.status = QLabel(L("Loading frame…", "Загрузка кадра…"))
        self.status.setWordWrap(True)
        self.status.setObjectName("taskInfo")
        layout.addWidget(self.status)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.apply = self.buttons.button(QDialogButtonBox.Ok)
        self.apply.setText(L("Use calibration", "Применить калибровку"))
        self.buttons.button(QDialogButtonBox.Cancel).setText(L("Cancel", "Отмена"))
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.image.changed.connect(self._validate)
        self._validate()
        screen = self.screen().availableGeometry()
        self.resize(
            min(980, int(screen.width() * 0.9)), min(740, int(screen.height() * 0.88))
        )

        # Decode one frame asynchronously with the same auto-rotation as the working video.
        self.decoder = QProcess(self)
        self.decoder.finished.connect(self._decoded)
        self.decoder.errorOccurred.connect(self._failed)
        try:
            ffmpeg = executable("ffmpeg")
        except RuntimeError:
            self._failed()
            return
        self.decoder.start(
            ffmpeg,
            [
                "-nostdin",
                "-v",
                "error",
                "-ss",
                f"{self.seconds:.9f}",
                "-threads",
                "2",
                "-i",
                str(Path(video).resolve()),
                "-map",
                "0:v:0",
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "bmp",
                "pipe:1",
            ],
        )
        QTimer.singleShot(15000, self.decoder, self.decoder.kill)

    def _failed(self):
        self.status.setText(
            L(
                "Cannot read this frame. Check the original video and the clip start.",
                "Не удалось прочитать кадр. Проверьте исходное видео и начало фрагмента.",
            )
        )

    def _decoded(self, code, status):
        frame = QImage.fromData(self.decoder.readAllStandardOutput())
        if code or status != QProcess.NormalExit or frame.isNull():
            self._failed()
            return
        self.image.frame = frame
        saved = self.initial
        if (saved.get("width"), saved.get("height"), saved.get("time")) == (
            frame.width(),
            frame.height(),
            self.seconds,
        ):
            try:
                points = [[float(x), float(y)] for x, y in saved.get("points", ())]
            except (TypeError, ValueError):
                points = []
            if len(points) == 2 and all(0 <= v <= 1 for pair in points for v in pair):
                self.image.points = points
        self.image.update()
        self._validate()

    def _validate(self):
        frame = self.image.frame
        points = self.image.points
        self.reset.setEnabled(bool(points))
        self.apply.setEnabled(False)
        if frame.isNull():
            return
        if len(points) != 2:
            self.status.setText(
                L("Mark the floor segment", "Отметьте две точки на полу")
                + f"  ·  {len(points)}/2"
            )
            return
        (x, y), (u, v) = points
        length = math.hypot((u - x) * frame.width(), (v - y) * frame.height())
        if length < 0.02 * math.hypot(frame.width(), frame.height()):
            self.status.setText(
                L(
                    "Choose points farther apart.",
                    "Точки слишком близко. Выберите более длинный отрезок.",
                )
            )
        elif self.stature.value() < 50:
            self.status.setText(
                L(
                    "Enter the actor’s height (50–250 cm).",
                    "Введите рост человека (50–250 см).",
                )
            )
        elif self.distance.value() < 0.1:
            self.status.setText(
                L(
                    "Enter the real distance (0.1–100 m).",
                    "Введите длину отрезка на полу (0,1–100 м).",
                )
            )
        else:
            self.status.setText(
                L(
                    "Ready · Drag either marker or click to start over.",
                    "Готово. Перетащите метку для уточнения или нажмите в другом месте, чтобы начать заново.",
                )
            )
            self.apply.setEnabled(True)

    def calibration(self):
        frame = self.image.frame
        return {
            "height_m": self.stature.value() / 100,
            "distance_m": self.distance.value(),
            "points": self.image.points,
            "time": self.seconds,
            "width": frame.width(),
            "height": frame.height(),
        }


def calibrate(parent, video, start_seconds, initial=None):
    """Return measurements in metres and normalized full-frame points, or None."""
    dialog = _CalibrationDialog(parent, video, start_seconds, initial)
    try:
        if dialog.exec() == QDialog.Accepted and dialog.apply.isEnabled():
            return dialog.calibration()
        return None
    finally:
        if dialog.decoder.state() != QProcess.NotRunning:
            dialog.decoder.kill()
            dialog.decoder.waitForFinished(1000)
        dialog.deleteLater()
