"""Edit an opt-in height for an existing contact range on a FlowHMR take."""
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox, QFormLayout, QLabel, QMessageBox, QSpinBox)
from .language import localized as L
from .motion_tools import base_result
from .support_height import KEY,LIMIT


def dialog(window):
    info=window.contact_tracks[base_result(window.active_result)]
    frames=info['context']['frames']
    current=max(0,min(frames-1,window.slider.value()))
    selected=[(foot,a,b) for foot,row in enumerate(info['ranges'][:2]) for a,b in row if a<=current<b]
    previous=[(foot,a,b,y) for foot,row in enumerate(info.get(KEY,[[],[]])) for a,b,y in row if a<=current<b]
    committed=[y for row in info.get('levels',[]) for a,b,y in row if a<=current<b]
    if previous:
        start,end=previous[0][1:3]
        sides=tuple(row[0] for row in previous if row[1:]==previous[0][1:])
    elif selected:
        start,end=min(a for _,a,_ in selected),max(b for _,_,b in selected)
        sides=tuple(foot for foot,_,_ in selected)
    else:
        start,end=current,min(frames,max(current+1,window.slider.clip_out))
        sides=(0,1)
    view=QDialog(window)
    view.setWindowTitle(L('Support height','Высота опоры'))
    form=QFormLayout(view)
    note=QLabel(L('Sets an absolute world Y for existing foot contacts only. Set boundaries between holds to avoid an abrupt change. Height does not add a contact. If a foot is marked locked in the air, review its timing track.',
                 'Задаёт абсолютную высоту Y для существующих контактов. Ставьте границы между опорами, чтобы избежать скачка. Высота не добавляет контакт. Если стопа отмечена как зафиксированная в воздухе, проверьте её дорожку контактов.'))
    note.setWordWrap(True)
    form.addRow(note)
    foot=QComboBox()
    for label,s in [(L('Both feet','Обе стопы'),(0,1)),(L('Left','Левая'),(0,)),(L('Right','Правая'),(1,))]:
        foot.addItem(label,s)
    foot.setCurrentIndex({(0,1):0,(0,):1,(1,):2}.get(sides,0))
    form.addRow(L('Foot','Стопа'),foot)
    first,last=QSpinBox(),QSpinBox()
    for box in (first,last):box.setRange(1,frames)
    first.setValue(start+1);last.setValue(end)
    form.addRow(L('First frame','Первый кадр'),first)
    form.addRow(L('Last frame (inclusive)','Последний кадр (включительно)'),last)
    height=QDoubleSpinBox()
    height.setRange(-LIMIT,LIMIT);height.setDecimals(3);height.setSingleStep(.01);height.setSuffix(' m')
    height.setValue(previous[0][3] if previous else (committed[0] if committed else 0.))
    form.addRow(L('World Y','Мировая Y'),height)
    clear=QCheckBox(L('Clear override for this range','Снять ручную высоту на этом участке'))
    clear.toggled.connect(height.setDisabled)
    form.addRow(clear)
    # Optional review only. Saving a height remains exactly the same.
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QFrame, QPushButton, QScrollArea
    review_button = QPushButton(L('Check boundaries', 'Проверить границы'))
    review_button.setAutoDefault(False)
    form.addRow(review_button)
    review_note = QLabel()
    review_note.setWordWrap(True)
    review_area = QScrollArea()
    review_area.setWidgetResizable(True)
    review_area.setFrameShape(QFrame.NoFrame)
    review_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    review_area.setWidget(review_note)
    available = view.screen().availableGeometry()
    review_area.setMinimumWidth(min(510, max(230, available.width()-80)))
    review_area.hide()
    form.addRow(review_area)
    def inspect():
        from .support_height_preflight import review
        text = review(window.project, base_result(window.active_result), info,
                      tuple(foot.currentData()), first.value()-1, last.value(),
                      None if clear.isChecked() else height.value(), L)
        review_note.setText(text)
        review_area.show()
        # A long four-edge warning must not be clipped inside an already-open dialog.
        form.activate()
        view.adjustSize()
        width = max(120, review_area.viewport().width()-review_area.verticalScrollBar().sizeHint().width())
        needed = max(40, review_note.heightForWidth(width))
        review_note.setMinimumHeight(needed)
        review_area.setFixedHeight(min(needed+4, max(120,available.height()//3)))
        form.activate()
        view.adjustSize()
        review_area.verticalScrollBar().setValue(0)
    review_button.clicked.connect(inspect)
    for changed in (foot.currentIndexChanged, first.valueChanged, last.valueChanged, height.valueChanged, clear.toggled):
        changed.connect(lambda *_: review_area.hide())
    buttons=QDialogButtonBox(QDialogButtonBox.Ok|QDialogButtonBox.Cancel)
    buttons.rejected.connect(view.reject)
    def accept():
        try:
            if window.set_support_height(tuple(foot.currentData()),first.value()-1,last.value(),
                                         None if clear.isChecked() else height.value()):
                view.accept()
        except ValueError as error:
            QMessageBox.warning(view,view.windowTitle(),str(error))
    buttons.accepted.connect(accept)
    form.addRow(buttons)
    try:view.exec()
    finally:view.deleteLater()
