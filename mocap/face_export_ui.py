"""Shared options for exporting facial expression tracks beside motion files."""
from .language import tr, localized as L
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QWidget


class FaceExportControls(QWidget):
    def __init__(self, parent=None, shape_keys=False, pmx_morphs=False):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.checkbox = QCheckBox(L('Export face', 'Экспорт мимики'))
        self.checkbox.setToolTip(tr('Save ARKit-style expressions from the source person beside the motion file.'))
        layout.addWidget(self.checkbox)
        self.format = QComboBox()
        self.format.addItem('ARKit · TXT', 'txt')
        self.format.addItem('MetaHuman · Live Link Face CSV', 'livelink_csv')
        if shape_keys:
            self.format.addItem(L('ARKit / Custom rig · FBX', 'ARKit / Свой риг · FBX'), 'shape_keys')
        if pmx_morphs:
            self.format.addItem('PMX Face and Eye Motion (VMD)', 'pmx_morphs')
        self.format.setAccessibleName('Face export format')
        self.format.setToolTip(L(
            'ARKit exports expression weights. MetaHuman uses a Live Link Face CSV sidecar. Independent head and eye rotations are zero.',
            'Для MetaHuman рядом с анимацией сохраняется CSV с коэффициентами ARKit. Отдельные углы поворота головы и глаз в CSV равны нулю.'))
        self.format.hide()
        self.checkbox.toggled.connect(self.format.setVisible)
        layout.addWidget(self.format, 1)
        self.smooth = QCheckBox(L('Smooth face','Сглаживание'))
        self.smooth.setChecked(True)
        self.smooth.setToolTip(tr('Reduce expression jitter using channel-specific One Euro filtering. Uncheck to export unsmoothed values. Saved neutral-face calibration still applies.'))
        self.smooth.hide()
        self.checkbox.toggled.connect(self.smooth.setVisible)
        layout.addWidget(self.smooth)
        layout.addStretch(1)

    def options(self):
        return dict(export_face=self.checkbox.isChecked(), face_format=self.format.currentData(),
                    smooth_face=self.smooth.isChecked())

    def controls(self):
        # Remembered by the export windows under the same names as options().
        return dict(export_face=self.checkbox, face_format=self.format, smooth_face=self.smooth)
