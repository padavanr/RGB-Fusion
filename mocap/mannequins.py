"""Local mannequin library. Use ordinary project characters and retarget jobs."""
from pathlib import Path
import uuid
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QInputDialog, QMessageBox
from .language import localized as L
from .paths import ROOT

PRESETS = {
    'manny': 'UE5 · Manny',
    'quinn': 'UE5 · Quinn',
    'ue4': 'UE4 · Mannequin',
    'mixamo': 'Mixamo · Mannequin',
}
LIBRARY = ROOT / 'assets' / 'mannequins'


def menu(w):
    m = w.menuBar().addMenu(L('Mannequins','Манекены'))
    w.mannequin_menu = m
    w.mannequin_actions = {}
    original = m.addAction(L('Original RGB mesh', 'Исходный меш RGB'))
    original.triggered.connect(lambda checked=False: focus_original(w))
    m.addSeparator()
    for key,label in PRESETS.items():
        a = m.addAction(label)
        a.triggered.connect(lambda checked=False,k=key:apply(w,k))
        w.mannequin_actions[key] = a
    m.addSeparator()
    m.addAction(w.easy_action)
    w.solo_mannequin = m.addAction(L('Show only selected character','Показать только выбранного персонажа'))
    w.solo_mannequin.setCheckable(True)
    w.solo_mannequin.toggled.connect(lambda _:w.motion_view.update())
    # Selecting a rod moves focus away from the character row. If two rigs
    # share the same source, remember which one the user came from.
    def remember_target(current, previous):
        key = previous.data(Qt.UserRole) if previous is not None else None
        w._handle_focus = (key.split(':', 1)[1] if current is not None and w.is_object(current)
                           and isinstance(key, str) and key.startswith('character:') else None)
    w.people_list.currentItemChanged.connect(remember_target)
    m.addSeparator()
    m.addAction(w.export_action)
    w.export_group_action = m.addAction(L('Export all characters…', 'Экспорт всех персонажей…'),
                                       lambda: export_all(w))


def solo_id(w):
    if w is None or not hasattr(w,'solo_mannequin') or not w.solo_mannequin.isChecked():
        return None
    c = w.selected_character() or w.selected_handle_character()
    if c and c.get('visible',True):
        return c['id']
    return None


def focus_original(w):
    if w.busy or w.contact_saving:
        return
    for i in range(w.people_list.count()):
        item = w.people_list.item(i)
        if isinstance(item.data(Qt.UserRole), str):
            continue
        item.setCheckState(Qt.Checked)
        w.people_list.setCurrentItem(item)
        w.solo_mannequin.setChecked(True)
        w.update_readiness()
        w.motion_view.update()
        break
    else:
        # A new clip has no actor row until its first capture.
        w.people_list.setCurrentRow(-1)
        w.solo_mannequin.setChecked(True)
        w.update_readiness()
        w.motion_view.update()


def focus(w,c):
    for i in range(w.people_list.count()):
        item = w.people_list.item(i)
        if item.data(Qt.UserRole)=='character:'+c['id']:
            if item.checkState()!=Qt.Checked:
                item.setCheckState(Qt.Checked)
            w.people_list.setCurrentItem(item)
            w.solo_mannequin.setChecked(True)
            w.update_readiness()
            w.motion_view.update()
            break


def apply(w,key):
    if w.busy or w.contact_saving:
        return
    w.sync_characters()
    if w.busy:
        return
    candidates = [c for c in w.characters if c.get('preset')==key]
    existing = next(iter(candidates),None)
    if not existing and len(w.characters)>=8:
        QMessageBox.information(w,PRESETS[key],L('Maximum 8 characters.','В проект можно добавить до 8 персонажей.'))
        return
    sources = w.character_sources()
    source = None
    if len(sources)>1:
        labels = [str(i+1)+' · '+s['name'] for i,s in enumerate(sources)]
        label,ok = QInputDialog.getItem(w,PRESETS[key],L('Motion source','Источник анимации'),labels,0,False)
        if not ok:
            return
        source = sources[labels.index(label)]
    elif sources:
        source = sources[0]
    elif w.project and not existing:
        if QMessageBox.question(w,PRESETS[key],L(
            'No prepared motion. Add a rest pose for now?',
            'Анимация ещё не готова. Добавить манекен в исходной позе?')) != QMessageBox.Yes:
            return
    if len(sources) > 1 and source:
        origin = {Path(t['project']).resolve() for t in source['takes']}
        existing = next((c for c in candidates if not c.get('takes') or
                         any(Path(t['source']).resolve() in origin for t in c['takes'] if t.get('source'))),None)
        if not existing and len(w.characters)>=8:
            QMessageBox.information(w,PRESETS[key],L('Maximum 8 characters.','В проект можно добавить до 8 персонажей.'))
            return
    if existing:
        focus(w,existing)
        if source:
            w.retarget_character(existing,source)
        return
    file = LIBRARY / (key+'.fbx')
    if not file.is_file():
        QMessageBox.warning(w,PRESETS[key],L('Mannequin file not found.','Файл манекена не найден.')+'\n'+str(file))
        return
    ident = uuid.uuid4().hex
    w.start_character_job(dict(mode='import',file=str(file),preset=key,id=ident,
        output=str(w.character_path(ident+'/asset')),easy_source=source))


def export_all(w):
    from PySide6.QtWidgets import QFileDialog, QDialog, QVBoxLayout, QLabel, QCheckBox, QDialogButtonBox
    from .person_names import export_stem
    if w.busy or w.contact_saving:
        return
    ready = [c for c in w.characters if c.get('takes')]
    if not ready:
        return
    if any(c.get('needs_retarget') for c in ready):
        QMessageBox.warning(w,'RGB Fusion',L('Retarget outdated characters before exporting the group.',
                                             'Обновите анимацию персонажей перед общим экспортом.'))
        return
    dialog=QDialog(w)
    dialog.setWindowTitle(L('Export all characters','Экспорт всех персонажей'))
    layout=QVBoxLayout(dialog)
    layout.addWidget(QLabel(L('One FBX per take plus timing.json for synchronization.',
                              'Каждый дубль сохраняется в отдельный FBX. Время начала указано в timing.json.')))
    characters=[]
    for c in ready:
        actor=c.get('source_name','')
        label=QLabel(c['name']+'  ·  '+actor)
        label.setTextFormat(Qt.PlainText)
        layout.addWidget(label)
        characters.append(dict(stem=export_stem(c['name']),source_name=c['name'],actor=actor,
                               animation=str(w.character_path(c['animation'])),takes=c['takes']))
    mesh=QCheckBox(L('Include meshes','Включить меши'))
    mesh.setChecked(True)
    layout.addWidget(mesh)
    from .character_export_dialog import has_prop,prop_joint_checkbox
    joint=prop_joint_checkbox()
    from .fusion_experimental import enabled
    joint.setVisible(enabled(w) and any(has_prop(w.character_path(c['animation'])/take['folder'])
                         for c in ready if c['kind']=='mixamo' for take in c['takes']))
    layout.addWidget(joint)
    buttons=QDialogButtonBox(QDialogButtonBox.Save|QDialogButtonBox.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    accepted=dialog.exec()
    include_mesh=mesh.isChecked()
    if joint.isChecked():
        for row in characters:
            row['prop_joint']=True
    dialog.deleteLater()
    if not accepted:
        return
    dest=QFileDialog.getExistingDirectory(w,L('Choose parent folder','Выберите папку для экспорта'))
    if not dest:
        return
    path=Path(dest)/'RGB Fusion'
    number=1
    while path.exists():
        number+=1
        path=Path(dest)/f'RGB Fusion {number}'
    w.start_character_job(dict(mode='export_group',characters=characters,directory=str(path),
                               include_mesh=include_mesh,output=str(w.character_path('export-'+uuid.uuid4().hex))))
