"""Controls for contact intervals. The dialog displays inclusive, one-based frames."""
from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QSpinBox

from .language import localized as L
from .retarget.contact_lock import ENDS


def interval(parent, role, frame, total, config):
    dialog = QDialog(parent)
    dialog.setWindowTitle(L('Contact Lock  /  Frame range', 'Contact Lock  /  Интервал'))
    form = QFormLayout(dialog)
    body = QComboBox()
    for channel, label in zip(ENDS, (L('Left foot', 'Левая стопа'), L('Right foot', 'Правая стопа'),
                                     L('Left hand', 'Левая кисть'), L('Right hand', 'Правая кисть'))):
        body.addItem(label, channel)
    body.setCurrentIndex(max(0, body.findData(role)))
    form.addRow(L('Joint', 'Сустав'), body)
    mode = QComboBox()
    mode.addItem(L('Pin current pose', 'Закрепить в текущей позе'), 'pin')
    mode.addItem(L('Release', 'Освободить'), 'free')
    mode.addItem(L('Restore automatic', 'Вернуть автофиксацию'), 'auto')
    form.addRow(L('Action', 'Действие'), mode)
    first, last = QSpinBox(), QSpinBox()
    for field in (first, last):
        field.setRange(1, total)
    first.valueChanged.connect(last.setMinimum)
    form.addRow(L('First frame', 'С кадра'), first)
    form.addRow(L('Last frame', 'По кадр'), last)

    def update():
        a, b = frame, total
        for start, stop, target in config['edits'].get(body.currentData(), []):
            if start <= frame < stop:
                a, b = start, stop
                break
        first.setValue(a+1)
        last.setValue(b)

    body.currentIndexChanged.connect(update)
    update()
    hint = QLabel(L('Pin holds the world position and orientation from frame ',
                    'Для фиксации берётся положение и поворот на кадре ')+str(frame+1)+'.')
    hint.setWordWrap(True)
    form.addRow(hint)
    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    form.addRow(buttons)
    try:
        if dialog.exec():
            return body.currentData(), first.value()-1, last.value(), mode.currentData()
    finally:
        dialog.deleteLater()
