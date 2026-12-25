"""FBX mapping review before character registration."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,QComboBox,
    QTableWidget,QTableWidgetItem,QHeaderView,QAbstractItemView,QLineEdit,QTreeWidget,QTreeWidgetItem,
    QDialogButtonBox,QCheckBox,QToolButton)
from .retarget.easy import ROLES,NAMES,FINGERS,PROP_ROLES,validate
from .retarget.fbx_roles import suggest_fbx
from .fusion_experimental import enabled
from .language import localized as L


def _mapping_error(error):
    """Localize the shared validator's diagnostics while keeping FBX names intact."""
    message = str(error)
    if message.startswith('Missing / Не назначены: '):
        names = message.removeprefix('Missing / Не назначены: ')
        return L('Unassigned bones: ', 'Назначьте кости: ') + names
    if message.startswith('Unknown bone: '):
        return L('Unknown bone: ', 'Кость не найдена: ') + message.removeprefix('Unknown bone: ')
    if message == 'Invalid humanoid bone hierarchy.':
        return L(message, 'Нарушена иерархия костей персонажа.')
    if message == 'The mapped humanoid body must share one hierarchy root.':
        return L(message, 'У всех назначенных костей должна быть общая корневая кость.')
    hierarchy = '? Check parents / Проверьте иерархию'
    if message.endswith(hierarchy):
        return L('Check the bone hierarchy: ', 'Проверьте иерархию костей: ') + message.removesuffix(hierarchy)
    if ' → ' in message and ' + ' in message:
        return L('Bone assigned twice: ', 'Кость назначена дважды: ') + message
    if message == 'Assign the prop root and at least one grip bone.':
        return L(message,'Назначьте корень реквизита и хотя бы одну кость хвата.')
    if message == 'Grip bones must be under the prop root, outside the body mapping.':
        return L(message,'Кости хвата должны быть под корнем реквизита, вне маппинга тела.')
    return message


class EasyDialog(QDialog):
    def __init__(self, parents, sources, parent=None, *, native_available=False):
        super().__init__(parent)
        self.parents = parents
        self.setWindowTitle(L('Easy Mode · FBX', 'Перенос анимации · Сопоставление костей FBX'))
        self.resize(900,690)
        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        layout.addLayout(top)
        self.profile = QComboBox()
        for title, key in [(L('Auto','Автоматически'),'auto'),('UE4 Mannequin','ue4'),('UE5 Manny / Quinn','ue5'),('Mixamo','mixamo'),
                           ('Character Creator / iClone', 'cc'), ('Unity / Godot / VRM Humanoid', 'humanoid')]:
            self.profile.addItem(title,key)
        self.profile.setToolTip(L('Auto detects the skeleton by bone names.',
                                  'В режиме «Автоматически» тип скелета определяется по именам костей.'))
        top.addWidget(self.profile)
        auto = QPushButton(L('Auto-map','Подобрать кости'))
        auto.clicked.connect(self.reset)
        top.addWidget(auto)
        top.addStretch()
        self.source = QComboBox()
        self.source.addItem(L('Rest pose only','Только исходная поза'),None)
        for source in sources:
            self.source.addItem(source['name'],source)
        if len(sources)==1:
            self.source.setCurrentIndex(1)
        top.addWidget(QLabel(L('Motion','Источник анимации')))
        top.addWidget(self.source)
        instructions = QLabel(L('Select a role, then click a bone on the right. Fingers are optional.',
                                'Выберите строку слева, затем укажите кость справа. Кости пальцев можно пропустить.'))
        instructions.setWordWrap(True)
        layout.addWidget(instructions)
        self.native_face = None
        if native_available:
            self.native_face = QCheckBox(L('Native CC jaw and eyes (Experimental)',
                                          'Нативная челюсть и глаза CC (Экспериментально)'))
            self.native_face.setChecked(False)
            self.native_face.setToolTip(L(
                'Use actual authored facial bones and original corrective shapes from the matching CC4 Expression JSON. New import only. Custom face mapping is disabled.',
                'Настоящие лицевые кости и исходные корректирующие шейпы из соответствующего CC4 Expression JSON. Только новый импорт. Своя карта мимики недоступна.'))
            self.native_face_advanced = QToolButton()
            self.native_face_advanced.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            self.native_face_advanced.setText(L('Advanced face options','Расширенные настройки лица'))
            self.native_face_advanced.setArrowType(Qt.RightArrow)
            self.native_face_advanced.setCheckable(True)
            self.native_face_advanced.setChecked(False)
            self.native_face.hide()
            layout.addWidget(self.native_face_advanced)
            layout.addWidget(self.native_face)
            def expose_native(checked):
                if not checked:self.native_face.setChecked(False)
                self.native_face_advanced.setArrowType(Qt.DownArrow if checked else Qt.RightArrow)
                self.native_face.setVisible(checked)
            self.native_face_advanced.toggled.connect(expose_native)
        row = QHBoxLayout()
        layout.addLayout(row,1)
        self.rows = (*ROLES,*PROP_ROLES) if enabled(parent) else ROLES
        self.table = QTableWidget(len(self.rows),2)
        self.table.setHorizontalHeaderLabels([L('Motion role','Исходная кость'),L('Character bone','Кость персонажа')])
        self.table.horizontalHeader().setSectionResizeMode(0,QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        for i,role in enumerate(self.rows):
            labels = {'PropRoot':L('Prop root (optional)','Корень реквизита (необязательно)'),
                      'PropGripLeft':L('Left grip bone','Кость хвата левой руки'),
                      'PropGripRight':L('Right grip bone','Кость хвата правой руки')}
            self.table.setItem(i,0,QTableWidgetItem(labels.get(role,role)))
        row.addWidget(self.table,6)
        right = QVBoxLayout()
        row.addLayout(right,5)
        search = QLineEdit()
        search.setPlaceholderText(L('Filter bones…','Поиск по имени кости…'))
        right.addWidget(search)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.items = {k:QTreeWidgetItem([k]) for k in parents}
        for name, p in parents.items():
            (self.items[p] if p else self.tree.invisibleRootItem()).addChild(self.items[name])
        self.tree.expandAll()
        right.addWidget(self.tree)
        self.tree.itemClicked.connect(lambda item,col:self.assign(item.text(0)))
        search.textChanged.connect(self.filter)
        self.next = QCheckBox(L('Advance after click','Переходить к следующей строке'))
        self.next.setChecked(True)
        right.addWidget(self.next)
        clear = QPushButton(L('Unassign selected role','Снять назначение'))
        clear.clicked.connect(lambda:self.assign(None))
        right.addWidget(clear)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok|QDialogButtonBox.Cancel)
        self.ok = buttons.button(QDialogButtonBox.Ok)
        self.ok.setText(L('OK','Применить'))
        buttons.button(QDialogButtonBox.Cancel).setText(L('Cancel','Отмена'))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        self.reset()

    def filter(self,text):
        visible = set()
        for name in self.items:
            if text.casefold() in name.casefold():
                while name and name not in visible:
                    visible.add(name)
                    name = self.parents[name]
        for name,item in self.items.items():
            item.setHidden(name not in visible)
        self.tree.expandAll()

    def reset(self):
        self.chosen = suggest_fbx(self.parents,self.profile.currentData())
        self.refresh()
        self.table.selectRow(next((i for i,r in enumerate(NAMES) if r not in self.chosen),0))

    def assign(self,bone):
        i = self.table.currentRow()
        if i < 0:
            return
        if bone:
            self.chosen[self.rows[i]] = bone
        else:
            self.chosen.pop(self.rows[i],None)
        self.refresh()
        if bone and self.next.isChecked() and i+1<len(self.rows):
            self.table.selectRow(i+1)

    def refresh(self):
        for i,role in enumerate(self.rows):
            item = QTableWidgetItem(self.chosen.get(role,'—'))
            if role in NAMES and role not in self.chosen:
                item.setForeground(Qt.darkYellow)
            self.table.setItem(i,1,item)
        try:
            validate(self.parents,self.chosen)
        except ValueError as error:
            self.status.setText(_mapping_error(error))
            self.ok.setEnabled(False)
        else:
            self.status.setText(L('Body 22/22 · Fingers ','Кости тела 22/22 · Кости пальцев ')+str(sum(r in self.chosen for r in FINGERS))+'/30')
            self.ok.setEnabled(True)
