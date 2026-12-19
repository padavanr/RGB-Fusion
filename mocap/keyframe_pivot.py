"""Dialog for a named, editable local pivot."""
from PySide6.QtWidgets import (QComboBox, QCheckBox, QDialog, QDoubleSpinBox, QDialogButtonBox,
                               QFormLayout, QLabel, QPushButton, QHBoxLayout)
import numpy as np
from .language import localized as L
from .retarget import pivot_layers


def configure(parent, prop, roles, current, previous=None):
    dialog=QDialog(parent)
    dialog.setWindowTitle(L('IK Pivot Layer','Слой с IK-пивотом'))
    layout=QFormLayout(dialog)
    info=QLabel(L('Choose the point that W moves and E rotates around. The offset is measured in local centimetres.',
                  'Выбери точку для перемещения через W и вращения через E. Смещение задано в локальных сантиметрах.'))
    info.setWordWrap(True)
    layout.addRow(info)
    target=QComboBox()
    for role,label in [('LeftHand',L('Left wrist','Левая кисть')),('RightHand',L('Right wrist','Правая кисть')),
                       ('LeftFoot',L('Left foot','Левая стопа')),('RightFoot',L('Right foot','Правая стопа')),
                       ('Hips',L('Pelvis / body','Таз / корпус')),
                       ('Prop',L('Held prop','Предмет в руках'))]:
        if (role in roles or (role=='Prop' and (pivot_layers.prop_allowed(prop) or
                                                (previous or {}).get('target')=='Prop'))):
            target.addItem(label,role)
    default=(previous or {}).get('target',current if current in pivot_layers.EFFECTORS else
                                'Prop' if pivot_layers.prop_allowed(prop) else 'RightHand')
    selected=target.findData(default)
    target.setCurrentIndex(max(0,selected))
    layout.addRow(L('Target','Цель'),target)
    axes=[]
    offset=(previous or {}).get('offset_cm',[0.,0.,0.])
    for key,value in zip('XYZ',offset):
        x=QDoubleSpinBox()
        x.setDecimals(2); x.setRange(-500.,500.); x.setSuffix(L(' cm',' см')); x.setValue(value)
        axes.append(x)
        layout.addRow(f'{key}  '+L('local','локально'),x)
    row=QHBoxLayout()
    bounds=[]
    for label,i in [(L('Origin','Начало'),-1),('X+',0),('Y+',1),('Z+',2)]:
        button=QPushButton(label)
        row.addWidget(button)
        bounds.append(button)
        def preset(_, k=i):
            p=np.zeros(3)
            if k>=0 and target.currentData()=='Prop' and pivot_layers.prop_allowed(prop):
                from .retarget.prop_mesh import display_geometry
                v=display_geometry(prop)[0]*100.
                p=.5*(v.min(axis=0)+v.max(axis=0)); p[k]=v[:,k].max()
            for box,value in zip(axes,p): box.setValue(value)
        button.clicked.connect(preset)
    def refresh(_=0):
        for button in bounds[1:]:
            button.setEnabled(target.currentData()=='Prop' and pivot_layers.prop_allowed(prop))
    target.currentIndexChanged.connect(refresh); refresh()
    layout.addRow(row)
    lock=QCheckBox(L('Preserve the other feet along the original motion','Сохранить движение остальных стоп'))
    lock.setChecked((previous or {}).get('preserve_feet',True)); layout.addRow(lock)
    buttons=QDialogButtonBox(QDialogButtonBox.Ok|QDialogButtonBox.Cancel)
    buttons.accepted.connect(dialog.accept);buttons.rejected.connect(dialog.reject)
    layout.addRow(buttons)
    try:
        if dialog.exec():
            return dict(target=target.currentData(),offset_cm=[x.value() for x in axes],
                        preserve_feet=lock.isChecked())
    finally:
        dialog.deleteLater()
