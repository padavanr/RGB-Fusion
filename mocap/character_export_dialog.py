"""Export choices for an already baked character."""
from .language import tr, localized as L
from PySide6.QtWidgets import QApplication,QPushButton,QDialog,QVBoxLayout,QFormLayout,QComboBox,QCheckBox,QLabel,QDialogButtonBox,QMessageBox

from .face_export_ui import FaceExportControls
from .local_choices import apply_choices, control_values, remember, saved

CHOICES = 'character_export'


def has_prop(folder):
    from .retarget.layer_profile import read_data
    try:
        return folder is not None and bool(read_data(folder/'animation-layers.json').get('prop'))
    except (OSError,ValueError,TypeError,AttributeError):
        return False


def prop_joint_checkbox():
    box = QCheckBox(L('Create prop joint','Создать Joint предмета'))
    box.setToolTip(L('Bake RGB_Prop under the skeleton root, even without meshes. A detected reload also creates '
                     'RGB_Magazine and RGB_Magazine_New for the dropped and replacement magazines. '
                     'Bows include separate joints for the two limbs and the draw point.',
                     'Записать движение на RGB_Prop под корнем скелета, в том числе без мешей. При перезарядке '
                     'выпавший и новый магазины получат отдельные кости RGB_Magazine и RGB_Magazine_New. '
                     'У лука будут отдельные кости обоих плеч и точки натяжения тетивы.'))
    return box


class CharacterExportDialog(QDialog):
    def __init__(self,kind,parent=None,*,take_folder=None,prop_available=None):
        super().__init__(parent)
        self.setWindowTitle(L('Export Character','Экспорт персонажа'))
        self.take_folder = take_folder
        self.face_profile = None
        self.face_targets = None
        self.face_kind = kind
        self.native_face = False
        if kind=='mixamo' and take_folder is not None:
            from .retarget.face_preview import _native_json
            from pathlib import Path
            # Any native marker, including one needing repair, must not offer
            # a conflicting custom face mapping.
            folder=Path(take_folder)
            self.native_face = ('cc_native_face' in _native_json(folder/'import.json')
                                or 'cc_native_face' in _native_json(folder/'mixamo-rig.json'))
        self.setMinimumWidth(max(440,self.fontMetrics().horizontalAdvance('M')*32))
        layout=QVBoxLayout(self);form=QFormLayout();layout.addLayout(form)
        self.format=QComboBox();self.format.addItem('FBX (.fbx)','fbx')
        if kind=='pmx':self.format.addItem('VMD (.vmd)','vmd')
        form.addRow(L('Format','Формат'),self.format)
        self.position_label = QLabel('Position')
        self.vmd_placement = QComboBox()
        self.vmd_placement.addItem('Keep original position', 'original')
        self.vmd_placement.addItem('Place at origin', 'origin')
        self.vmd_placement.addItem('In Place', 'in-place')
        self.position_label.setBuddy(self.vmd_placement)
        self.vmd_placement.setToolTip('Place at origin centers the first frame and keeps travel. In Place removes horizontal root travel. Both keep height and rotation.')
        form.addRow(self.position_label, self.vmd_placement)
        self.root_motion_label = QLabel('Root Motion Bone')
        self.vmd_root_bone = QComboBox()
        self.vmd_root_bone.addItem('Automatic', 'auto')
        self.vmd_root_bone.addItem('Current root', 'root')
        self.vmd_root_bone.addItem('Center (センター)', 'center')
        self.root_motion_label.setBuddy(self.vmd_root_bone)
        self.vmd_root_bone.setToolTip(
            'Automatic uses Center when Foot IK is enabled and the PMX supports independent foot goals. '
            'Otherwise it uses Current root. Center puts root motion on センター and leaves the master root free for placement.'
        )
        form.addRow(self.root_motion_label, self.vmd_root_bone)
        self.vmd_foot_ik = QCheckBox('Export Foot IK (Experimental)')
        self.vmd_foot_ik.setToolTip('Keep foot IK enabled for the entire take on compatible PMX legs. Check the resulting knee and foot poses after import.')
        form.addRow(self.vmd_foot_ik)
        self.mesh=QCheckBox(L('Include character mesh','Включить меш персонажа'));self.mesh.setChecked(True)
        self.mesh.setToolTip(tr('Checked: save the character mesh and skeleton animation. Unchecked: save only the skeleton and animation.'))
        layout.addWidget(self.mesh)
        self.prop_joint = prop_joint_checkbox()
        self.has_prop = kind=='mixamo' and (has_prop(take_folder) if prop_available is None else prop_available)
        self.prop_joint.setVisible(self.has_prop)
        layout.addWidget(self.prop_joint)
        self.face_export = FaceExportControls(shape_keys=True, pmx_morphs=kind=='pmx')
        if self.native_face:
            combo=self.face_export.format
            combo.setItemText(combo.findData('shape_keys'),L('Native CC bones + correctives · FBX',
                                                             'Кости CC + корректирующие шейпы · FBX'))
        self.face_export.format.activated.connect(self.face_format_chosen)
        layout.addWidget(self.face_export)
        self.map_button = QPushButton(L('Map face channels…','Сопоставить движения лица…'))
        self.map_button.clicked.connect(self.edit_mapping)
        layout.addWidget(self.map_button)
        self.face_export.checkbox.clicked.connect(self.face_clicked)
        self.face_export.checkbox.toggled.connect(self.sync_face)
        self.face_export.format.currentIndexChanged.connect(self.sync_face)
        self.sync_face()
        self.note=QLabel();self.note.setWordWrap(True);layout.addWidget(self.note)
        buttons=QDialogButtonBox(QDialogButtonBox.Save|QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept);buttons.rejected.connect(self.reject);layout.addWidget(buttons)
        self.defaults_button = buttons.addButton(tr('Defaults'), QDialogButtonBox.ResetRole)
        self.defaults_button.clicked.connect(self.reset_defaults)
        self.initial_choices = control_values(self.remembered_controls())
        choices = saved(CHOICES)
        self.kept_choices = apply_choices(self.remembered_controls(), choices)
        self._explicit_face_format = isinstance(choices, dict) and choices.get('face_format') in (
            'txt', 'livelink_csv', 'shape_keys', 'pmx_morphs')
        self.format.currentIndexChanged.connect(self.update_format);self.sync_face();self.update_format()

    def sync_face(self, *_):
        native = self.native_face and self.face_export.checkbox.isChecked() and self.face_export.format.currentData()=='shape_keys'
        self.map_button.setVisible(not self.native_face and self.take_folder is not None and
            self.face_export.checkbox.isChecked() and self.face_export.format.currentData()=='shape_keys')
        if self.native_face:
            if native:
                self.face_export.smooth.setChecked(True)
            self.face_export.smooth.setEnabled(not native)

    def face_clicked(self, enabled):
        if enabled and not self._explicit_face_format and self.format.currentData()=='fbx':
            self.face_export.format.setCurrentIndex(self.face_export.format.findData('shape_keys'))

    def rig_targets(self):
        if self.face_targets is None:
            from .face_rig_dialog import targets
            from PySide6.QtCore import Qt
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                self.face_targets = targets(self.take_folder)
            finally:
                QApplication.restoreOverrideCursor()
        return self.face_targets

    def edit_mapping(self):
        if self.native_face:return
        from .face_rig_dialog import FaceMappingDialog
        try:
            dialog = FaceMappingDialog(*self.rig_targets(), self.face_profile, self)
            if dialog.exec():
                self.face_profile = dialog.result_profile
                count = len(self.face_profile['bindings'])
                self.map_button.setText(L(f'Edit face mapping · {count}', f'Настроить мимику · Назначений {count}'))
            dialog.deleteLater()
        except (OSError,ValueError,RuntimeError,KeyError) as error:
            QMessageBox.warning(self,self.windowTitle(),str(error))

    def accept(self):
        options=self.options()
        if options['export_face'] and options['face_format']=='shape_keys' and not options['include_mesh']:
            QMessageBox.warning(self,'Export Character','Character shape keys need FBX with the character mesh.');return
        if (options['export_face'] and options['face_format']=='shape_keys' and
                not self.native_face and self.take_folder is not None and self.face_profile is None and self.face_kind!='pmx'):
            from .face_rig import auto_profile
            try:
                profile = auto_profile(self.rig_targets()[0])
            except (OSError,ValueError,RuntimeError,KeyError) as error:
                QMessageBox.warning(self,self.windowTitle(),str(error))
                return
            if not profile['bindings']:
                QMessageBox.information(self,self.windowTitle(),L(
                    'No ARKit morphs found. Map existing facial bones or choose Live Link Face CSV.',
                    'Морфы ARKit не найдены. Назначьте кости лица вручную или выберите Live Link Face CSV.'))
                return
            self.face_profile = profile
        try:
            # Native's required smoothing must not overwrite remembered ordinary settings.
            if not self.native_face:remember(self.remembered_controls(),CHOICES,self.kept_choices)
        except (OSError,ValueError) as error:
            log=getattr(self.parent(),'log',None)
            if log is not None:log.append('Cannot save export options: '+str(error))
        super().accept()

    def face_format_chosen(self):
        self._explicit_face_format = True

    def reset_defaults(self):
        self._explicit_face_format = False
        self.prop_joint.setChecked(False)
        self.face_profile = None
        self.map_button.setText(L('Map face channels…','Сопоставить движения лица…'))
        apply_choices(self.remembered_controls(), self.initial_choices)
        self.kept_choices.clear()
        self.update_format()

    def remembered_controls(self):
        return dict(format=self.format, include_mesh=self.mesh, vmd_placement=self.vmd_placement,
                    vmd_root_bone=self.vmd_root_bone, vmd_foot_ik=self.vmd_foot_ik, **self.face_export.controls())

    def update_format(self):
        vmd=self.format.currentData()=='vmd';self.mesh.setVisible(not vmd)
        self.position_label.setVisible(vmd)
        self.vmd_placement.setVisible(vmd)
        self.root_motion_label.setVisible(vmd)
        self.vmd_root_bone.setVisible(vmd)
        self.vmd_foot_ik.setVisible(vmd)
        face_format = self.face_export.format
        for value, enabled in (('shape_keys', not vmd), ('pmx_morphs', vmd)):
            index = face_format.findData(value)
            if index >= 0:
                face_format.model().item(index).setEnabled(enabled)
        current = face_format.currentData()
        if vmd and (current == 'shape_keys' or (current == 'txt' and not self._explicit_face_format)):
            face_format.setCurrentIndex(face_format.findData('pmx_morphs'))
        elif not vmd and current == 'pmx_morphs':
            face_format.setCurrentIndex(face_format.findData('shape_keys'))
        self.note.setText('Motion only, sampled at 30 fps for the same PMX model. Select Export Face to include mapped facial expressions and eye motion.' if vmd else L('Each take is saved as a separate file.', 'Каждый дубль сохраняется отдельным файлом.'))
        if self.native_face:
            self.note.setText(L('Native CC: FBX with mesh uses the same smoothed source weights as preview. Original facial bones and corrective shapes remain editable. For custom face mapping use Advanced Character Import → CC4 shape-only (Compatibility).',
                                'Нативная мимика CC: FBX с мешем использует те же сглаженные веса, что и предпросмотр. Кости лица и корректирующие шейпы остаются редактируемыми. Для своей карты мимики используйте расширенный импорт CC4: только шейпы (совместимость).'))
        self.sync_face()
        self.layout().activate()
        self.fit_note()
        self.adjustSize()

    def fit_note(self):
        self.note.setMinimumHeight(self.note.heightForWidth(max(1,self.note.width())))

    def resizeEvent(self,event):
        super().resizeEvent(event)
        self.fit_note()

    def options(self):
        fmt = self.format.currentData()
        options = dict(format=fmt, include_mesh=fmt=='fbx' and self.mesh.isChecked(), **self.face_export.options())
        if self.has_prop and self.prop_joint.isChecked() and fmt=='fbx':
            options['prop_joint'] = True
        if options['export_face'] and options['face_format']=='shape_keys':
            if self.native_face:
                options['smooth_face'] = True
            elif self.face_profile is not None:
                options['face_rig'] = self.face_profile
        if fmt == 'vmd':
            options['vmd_placement'] = self.vmd_placement.currentData()
            options['vmd_root_bone'] = self.vmd_root_bone.currentData()
            options['vmd_foot_ik'] = self.vmd_foot_ik.isChecked()
        return options
