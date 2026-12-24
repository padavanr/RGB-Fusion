"""RGB Fusion UI. The coordinator always creates a fresh pair of workspaces."""
from datetime import datetime
import json
from pathlib import Path
import uuid
from PySide6.QtWidgets import QCheckBox,QSpinBox,QWidget,QPushButton
from PySide6.QtWidgets import QDialog,QFormLayout,QComboBox,QLabel,QDialogButtonBox,QMessageBox
from .fusion_calibration_dialog import calibrate
from .language import localized as L
from .fusion_experimental import enabled
from .paths import PROJECTS,ROOT
from .motion_fps import original_unavailable


def command(args):
    return [str(ROOT/'runtime/python.exe'),'-I','-X','utf8','-B','-u',str(ROOT/'mocap/fusion_worker.py'),*args]


def _saved_precision(project, video, first, end):
    """Keep calibration local to its source, recorded trim and static camera."""
    if not project:
        return None
    from .fusion_depth import validate_depth
    from .project_storage import manifest, source_video
    path = Path(project) / "rgb_fusion.json"
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if not saved.get("fixed") or saved.get("depth", {}).get("mode") != "precision":
            return None
        state = manifest(project)
        timing = saved["timing"]
        if not timing.get("source_sha256") or any(
            state.get(k) != timing.get(k)
            for k in ("source_sha256", "start", "end", "width", "height", "frames", "fps")
        ):
            return None
        source = Path(video).resolve()
        if source_video(project, state).resolve() != source:
            return None
        stat = source.stat()
        if stat.st_size != state["source"]["bytes"] or stat.st_mtime_ns > path.stat().st_mtime_ns:
            return None
        config = validate_depth(saved["depth"], fixed=True)
        if (config["width"], config["height"]) != (timing["width"], timing["height"]):
            return None
        # Original FPS may snap a trim edge to the nearest source frame.
        tolerance = .5 / float(timing["fps"]) + 1e-6
        if max(abs(first - timing["start"]), abs(end - timing["end"]), abs(first - config["time"])) > tolerance:
            return None
        return config
    except (OSError, ValueError, TypeError, KeyError, AttributeError, ZeroDivisionError):
        return None


def _depth_controls(form, camera, run, video, first, saved):
    """The dialog owns its selection. Cancelling leaves the open project untouched."""
    from .fusion_depth import validate_depth
    dialog = form.parentWidget()
    mode = QComboBox()
    mode.addItem(L('Auto', 'Автоматически'), 'auto')
    mode.addItem(L('Precision', 'По масштабу'), 'precision')
    mode.setCurrentIndex(int(saved is not None and camera.currentData() == "static"))
    form.addRow(L("Depth", "Глубина"), mode)
    hint = QLabel()
    hint.setWordWrap(True)
    form.addRow(hint)
    edit = QPushButton()
    edit.setAutoDefault(False)
    form.addRow(edit)

    def update():
        fixed = camera.currentData() == "static"
        mode.model().item(1).setEnabled(fixed)
        if not fixed:
            mode.setCurrentIndex(0)
        precision = mode.currentData() == "precision"
        edit.setVisible(precision)
        run.setEnabled(not precision or saved is not None)
        if not fixed:
            text = L("Precision needs a fixed camera without zoom.",
                     "Для расчёта по масштабу камера и фокусное расстояние должны оставаться неизменными.")
        elif not precision:
            text = L("Estimate travel automatically from the video.",
                     "Перемещение определяется по движению тела и опорных точек стоп.")
        elif saved is None:
            text = L("Enter height and mark a measured floor segment.",
                     "Укажите рост человека и отметьте на полу отрезок известной длины.")
        else:
            text = L("Height {0:g} cm · Floor segment {1:g} m",
                     "Рост {0:g} см · Отрезок на полу {1:g} м").format(saved["height_m"] * 100, saved["distance_m"])
        hint.setText(text)
        edit.setText(L("Edit calibration…", "Изменить калибровку…") if saved else
                     L("Calibrate…", "Откалибровать…"))
        if dialog.isVisible():
            dialog.adjustSize()

    def configure():
        nonlocal saved
        measurements = calibrate(dialog, video, first, saved)
        if measurements is None:
            return
        try:
            saved = validate_depth(dict(measurements, mode="precision"), fixed=True)
        except ValueError as exc:
            QMessageBox.warning(dialog, "Precision", str(exc))
        update()

    camera.currentIndexChanged.connect(update)
    mode.currentIndexChanged.connect(update)
    edit.clicked.connect(configure)
    update()
    return lambda: saved if mode.currentData() == "precision" else {"mode": "auto"}


def launch(w, *, quick=False):
    if w.busy or w.contact_saving:return
    if not w.video_readable or not w.info or not w.video_path:
        w.choose_video()
        return
    if not Path(w.video_path).is_file():
        QMessageBox.warning(w,'RGB Fusion',L('Open the original video.','Откройте исходное видео.'))
        return
    first,end=w.processing_range()
    if w.workspace_root:
        from .project_workspace import read
        shift=float(read(w.workspace_root).get('time_offset',0.))
        first,end=max(0.,first-shift),end-shift
    people = getattr(w, 'people_root', None) and getattr(w, 'people_state', None)
    if people and not w.checked_people():
        QMessageBox.information(w, 'RGB Fusion', L('Check at least one actor.', 'Отметьте хотя бы одного актёра.'))
        return
    from .fusion_lens_ui import saved_lens, controls as lens_controls
    lens = saved_lens(w.project, w.video_path)
    if quick:
        interval = w.flow_sampling.currentData()
        camera = 'static' if interval == -1 else 'moving'
        # An open take already has a camera. Probe only new clips in automatic mode.
        if interval == 0 and w.project is None and not w.workspace_root and not people:
            camera = 'auto'
        return _queue(w, first, end, 'default', camera, [100]*4, {'mode': 'auto'}, **({'lens': lens} if lens is not None else {}))
    dialog=QDialog(w)
    dialog.setWindowTitle(L('RGB Fusion · Travel and foot contact','RGB Fusion · Перемещение и опора стоп'))
    form=QFormLayout(dialog)
    label=QLabel(L('One person · Adaptive travel, foot lock and jump handling. '
        'Two passes, saved as a new project. Preview before applying additional correction.',
        'Захват движения одного человека. '
        'Результат сохранится в новом проекте. После просмотра можно скорректировать контакты стоп с полом.'))
    if people:
        label.setText(L('The selected actors use the same video timing and camera. Each has a separate track.',
                        'Для всех отмеченных актёров используются общая камера и частота кадров. У каждого актёра своя дорожка.'))
    label.setWordWrap(True)
    label.setMinimumWidth(375)
    form.addRow(label)
    form.addRow(L('Clip','Фрагмент'),QLabel(f'{first:.3f} – {end:.3f}' + L(' s',' с')))
    fps=QComboBox()
    fps.addItem(L('30 FPS', '30 кадр/с'),'default')
    rate=getattr(w,'_rife_source_fps',0)
    if not original_unavailable('flowhmr',rate):
        fps.addItem(L(f'Original FPS ({rate:.2f})', f'Частота исходного видео ({rate:g} кадр/с)'),'original')
    fps.setCurrentIndex(max(0,fps.findData(w.motion_fps.currentData())))
    if people:
        fps.setEnabled(False)
    form.addRow(L('FPS','Частота кадров'),fps)
    camera=QComboBox()
    camera.addItem(L('Static','Неподвижная'),'static')
    camera.addItem(L('Moving / unknown','Подвижная или неизвестно'),'moving')
    if w.model_choice.currentData()=='exmr' and not w.exmr_camera.currentData():camera.setCurrentIndex(1)
    if w.model_choice.currentData()=='flowhmr' and w.flow_sampling.currentData()!=-1:camera.setCurrentIndex(1)
    form.addRow(L('Camera','Камера'),camera)
    get_lens = lens_controls(form, w.video_path, lens)
    capture = QCheckBox(L('Capture facial expressions', 'Захват мимики'))
    capture.setObjectName('fusionCaptureFace')
    capture.setChecked(w.track_face.isChecked())
    capture.setToolTip(L('Track faces with MediaPipe after body motion is ready.',
                         'После расчёта движения тела MediaPipe обработает мимику.'))
    form.addRow(capture)
    buttons=QDialogButtonBox(QDialogButtonBox.Ok|QDialogButtonBox.Cancel)
    run=buttons.button(QDialogButtonBox.Ok)
    get_depth=_depth_controls(form,camera,run,w.video_path,first,
                              _saved_precision(w.project,w.video_path,first,end))
    advanced=QCheckBox(L('Fine-tune upper body','Настроить движения верхней части тела'))
    form.addRow(advanced)
    panel=QWidget()
    controls=QFormLayout(panel)
    levels=[]
    for title in [L('Spine blend','Переход по позвоночнику'), L('Head and neck','Голова и шея'),
                  L('Shoulders and arms','Плечи и руки'), L('Wrists and fingers','Кисти и пальцы')]:
        spin=QSpinBox()
        spin.setRange(0,100)
        spin.setValue(100)
        spin.setSuffix(' %')
        levels.append(spin)
        controls.addRow(title,spin)
    note=QLabel(L('Upper body only. Leg processing is automatic.',
        'Движения ног обрабатываются автоматически.'))
    note.setWordWrap(True)
    controls.addRow(note)
    panel.hide()
    advanced.toggled.connect(panel.setVisible)
    advanced.toggled.connect(dialog.adjustSize)
    form.addRow(panel)
    run.setText(L('Run RGB Fusion','Запустить RGB Fusion'))
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    form.addRow(buttons)
    accepted=dialog.exec()
    depth=get_depth()
    capture_face = capture.isChecked()
    dialog.deleteLater()
    if not accepted or depth is None:return
    _queue(w, first, end, fps.currentData(), camera.currentData(),
           [s.value() if advanced.isChecked() else 100 for s in levels], depth, capture_face=capture_face,
           **({'lens': get_lens()} if get_lens() is not None else {}))


def _queue(w, first, end, fps_mode, camera_mode, levels, depth, *, capture_face=None, lens=None):
    rate = getattr(w, '_rife_source_fps', 0)
    folder=PROJECTS/('Fusion_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
    rife=fps_mode=='default' and w.rife_interpolation.isChecked() and 0<rate<30
    extra = []
    if getattr(w, 'people_root', None) and getattr(w, 'people_state', None):
        ids = [row['id'] for row in w.checked_people()]
        if not ids or (len(ids)>1 and depth['mode']!='auto'):
            QMessageBox.information(w, 'RGB Fusion', L('Select actors and use automatic depth for groups.',
                'Отметьте актёров. Для группы используйте автоматическую оценку глубины.'))
            return
        from .project_storage import manifest
        source = manifest(w.people_root)
        fps_mode = source.get('fps_mode', 'default')
        rife = bool(source.get('interpolation'))
        selection = dict(root=str(w.people_root), ids=ids)
        if 'fingerprint' in w.people_state:
            selection['fingerprint'] = w.people_state['fingerprint']
        extra.append(json.dumps(selection, separators=(',', ':')))
    if lens is not None:
        extra.extend(('--lens-json', json.dumps(lens, allow_nan=False, separators=(',', ':'))))
    if capture_face is None:
        capture_face = hasattr(w, 'track_face') and w.track_face.isChecked()
    # The new body project has no saved face options. Keep the requested settings
    # until that project is loaded, without changing the open take.
    w._fusion_capture_face = bool(capture_face)
    w._fusion_face_options = w.selected_face_options() if capture_face else None
    w.stop_playback()
    w.start_jobs([('rgb_fusion',[str(w.video_path),str(folder),str(first),str(end),
                                fps_mode,camera_mode,str(int(rife)),
                                *map(str, levels),
                                json.dumps(depth,separators=(',',':')),*extra])])


def required_files(w):
    from .models import STAGE_REQUIREMENTS
    from .motion_tools import MOTION_TOOLS
    required = set()
    for model in ('exmr', 'flowhmr'):
        for stage in MOTION_TOOLS[model].stages():
            if stage == 'flow_camera' and w.flow_sampling.currentData() == -1:
                continue
            if stage == 'export' and model == 'flowhmr':
                stage = 'flow_export'
            required.update(STAGE_REQUIREMENTS.get(stage, ()))
    return required


def open_cameras(w):
    from PySide6.QtWidgets import QFileDialog
    if w.busy or w.contact_saving or w.mamma_pending:
        return
    names, _ = QFileDialog.getOpenFileNames(w, L('Synchronized camera videos', 'Синхронные видео'),
                                            '', 'Videos (*.mp4 *.mov *.avi *.mkv *.webm)')
    if not names:
        return
    if len(names) < 2:
        QMessageBox.information(w, 'RGB Fusion', L('Choose at least two synchronized camera videos.',
                                                   'Выберите хотя бы два синхронных ракурса.'))
        return
    # Decode and check common timing before leaving the open workspace.
    if w.load_mamma_videos(names):
        w._fusion_pending_cameras = w.mamma_tokens['videos']


def build_sidebar(w, side, file_menu):
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QFrame
    from PySide6.QtCore import Qt
    from .theme import ui_px
    # Keep the original result readers and specialist settings available to old projects.
    # No user-facing engine selector, even when the editing tools are open.
    file_menu.insertSeparator(w.open_actions[1])
    multi = file_menu.addAction(L('Open synchronized cameras…', 'Открыть синхронные ракурсы…'),
                                lambda: open_cameras(w))
    file_menu.insertAction(w.open_actions[1], multi)
    w.open_actions.append(multi)
    people = file_menu.addAction(L('Find actors in video…', 'Найти актёров на видео…'), w.find_people)
    file_menu.insertAction(w.open_actions[1], people)
    w.fusion_people_action = people
    box = QFrame()
    box.setObjectName('modelActions')
    column = QVBoxLayout(box)
    column.setContentsMargins(10, 12, 10, 12)
    column.setSpacing(8)
    header = QHBoxLayout()
    icon = QLabel()
    icon.setPixmap(QPixmap(str(ROOT/'assets/rgbmocap-icon.png')).scaledToWidth(ui_px(36), Qt.SmoothTransformation))
    header.addWidget(icon)
    title = QLabel('RGB Fusion')
    title.setObjectName('brand')
    header.addWidget(title, 1)
    column.addLayout(header)
    w.fusion_open = QPushButton(L('Open video…', 'Открыть видео…'))
    w.fusion_open.clicked.connect(w.choose_video)
    column.addWidget(w.fusion_open)
    column.addWidget(w.run_button)
    w.fusion_summary = QLabel()
    w.fusion_summary.setWordWrap(True)
    w.fusion_summary.setObjectName('muted')
    column.addWidget(w.fusion_summary)
    w.fusion_character = QPushButton(L('Choose character', 'Выбрать персонажа'))
    w.fusion_character.setMenu(w.mannequin_menu)
    column.addWidget(w.fusion_character)
    from .prop_capture import open_props
    w.fusion_props = QPushButton(L('Props…', 'Реквизит…'))
    w.fusion_props.setToolTip(L('Attach an object to the hands of a captured character',
                                'Привязать предмет к рукам персонажа с захватом движения'))
    w.fusion_props.clicked.connect(lambda: open_props(w))
    w.fusion_props.setVisible(enabled(w))
    column.addWidget(w.fusion_props)
    from .keyframe_ui import open_capture
    w.fusion_keyframes = QPushButton(L('Edit animation', 'Править анимацию'))
    w.fusion_keyframes.clicked.connect(lambda: open_capture(w))
    w.fusion_keyframes.hide()
    column.addWidget(w.fusion_keyframes)
    w.fusion_layers_notice = QLabel(L(
        'Saved layers and props are off in preview and FBX. Enable them in Help → Experimental.',
        'Слои и реквизит отключены в просмотре и FBX. Включить их можно в меню «Справка → Experimental».'))
    w.fusion_layers_notice.setWordWrap(True)
    w.fusion_layers_notice.setObjectName('muted')
    w.fusion_layers_notice.hide()
    column.addWidget(w.fusion_layers_notice)
    w.fusion_export = QPushButton()
    w.fusion_export.clicked.connect(lambda: w.save_fbx(quick=plain_fbx(w)))
    column.addWidget(w.fusion_export)
    w.fusion_export_all = QPushButton(w.export_group_action.text())
    w.fusion_export_all.clicked.connect(w.export_group_action.trigger)
    column.addWidget(w.fusion_export_all)
    side.insertWidget(0, box)
    w.fusion_tools = QPushButton(L('More tools', 'Другие инструменты'))
    w.fusion_tools.setCheckable(True)
    w.fusion_tools.toggled.connect(lambda _: w.update_readiness())
    side.insertWidget(1, w.fusion_tools)
    w.fusion_space = QWidget()
    w.fusion_advanced = QPushButton(L('Capture settings…', 'Параметры захвата…'))
    w.fusion_advanced.clicked.connect(lambda: launch(w))
    side.insertWidget(2, w.fusion_advanced)
    side.insertWidget(3, w.fusion_space, 1)


def plain_fbx(w):
    # The File menu always keeps the complete export dialog and saved choices.
    if (w.fusion_tools.isChecked() or w.model_choice.currentData() != 'flowhmr'
            or w.track_face.isChecked()):
        return False
    if w.people_state is not None:
        actors = w.people_state.get('people', [])
        if (len(actors) != 1 or len(w.checked_people()) != 1
                or len(actors[0].get('takes', [])) > 1):
            return False
    character = w.selected_character()
    return character is None or (
        len(character.get('takes', [])) == 1 and character.get('kind') != 'pmx'
    )


def refresh(w):
    if not hasattr(w, 'fusion_tools'):
        return
    model = w.model_choice.currentData()
    multi = model == 'mamma'
    tools = w.fusion_tools.isChecked() or multi
    idle = not (w.busy or w.contact_saving or w.mamma_pending)
    w.fusion_open.setEnabled(idle)
    w.fusion_advanced.setVisible(tools and not multi)
    w.fusion_advanced.setEnabled(idle and w.video_readable)
    w.fusion_character.setEnabled(idle and w.mannequin_menu.isEnabled())
    experimental = enabled(w)
    w.fusion_props.setVisible(experimental)
    w.fusion_props.setEnabled(idle and experimental)
    w.fusion_layers_notice.setVisible(not experimental and any(
        data['asset'].get('layers_paused') for data in w.character_assets.values()))
    selected = w.selected_character()
    from .keyframe_ui import capture_options
    keyframes=experimental and bool(capture_options(w))
    w.fusion_keyframes.setVisible(keyframes)
    w.fusion_keyframes.setEnabled(idle and keyframes)
    w.fusion_keyframes.setToolTip(L(
        'Open Keyframe Mode for the transferred character. Changes are saved as separate layers.',
        'Открыть редактор для перенесённой анимации. Правки сохраняются отдельными слоями.'))
    name = selected['name'] if selected and selected.get('visible', True) else ''
    if name:
        from PySide6.QtCore import Qt
        from .theme import ui_px
        label = w.fusion_character.fontMetrics().elidedText(name, Qt.ElideMiddle, ui_px(205))
        w.fusion_character.setText(label.replace('&', '&&'))
    else:
        w.fusion_character.setText(L('Choose character', 'Выбрать персонажа'))
    w.fusion_character.setToolTip((name + '\n' if name else '') + L(
        'Choose a character before or after opening a video. Fusion applies the motion automatically for one actor.',
        'Можно выбрать персонажа до или после открытия видео. Если актёр один, Fusion перенесёт движение автоматически.'))
    quick = plain_fbx(w)
    w.fusion_export.setText(L('Export FBX…', 'Экспорт FBX…') if quick else w.export_action.text())
    w.fusion_export.setToolTip(L(
        'Save the current animation as FBX. File → Export opens all options.',
        'Сохранить текущую анимацию в FBX. Все параметры доступны в меню «Файл → Экспорт».'
    ) if quick else w.export_action.toolTip())
    w.fusion_export.setEnabled(w.export_action.isEnabled())
    multiple = sum(bool(c.get('takes')) for c in w.characters) > 1
    w.export_group_action.setVisible(multiple)
    w.export_group_action.setEnabled(idle and multiple)
    w.fusion_export_all.setVisible(multiple)
    w.fusion_export_all.setEnabled(idle)
    result = bool(w.export_action.isEnabled() or w.characters or w.project is not None)
    w.fusion_character.setVisible(True)
    w.fusion_export.setVisible(result)
    if multiple and w.selected_character() and not quick:
        w.fusion_export.setText(L('Export selected…','Экспорт выбранного…'))
    w.fusion_tools.setVisible(not multi)
    w.fusion_space.setVisible(not tools)
    w.settings_scroll.setVisible(tools)
    w.model_pages.setVisible(tools and model not in ('gvhmr', 'flowhmr'))
    w.movie_footer.setVisible(tools)
    w.people_tracker.hide()
    w.find_person_button.setText(L('Find actors', 'Найти актёров'))
    w.find_person_button.setVisible(model == 'flowhmr' and tools)
    w.fusion_people_action.setEnabled(model == 'flowhmr' and idle and w.video_readable)
    w.motion_fps.setVisible(tools and model=='flowhmr')
    w.track_object_button.setVisible(not multi)
    w.rife_interpolation.setVisible(not multi)
    w.model_actions.setVisible(tools or w.busy)
    w.mesh_button.setVisible(tools)
    w.cancel_button.setVisible(w.busy)
    if multi:
        w.run_button.setText(L('Run multi-camera capture', 'Обработать ракурсы'))
        w.fusion_summary.setText(L('Multi-camera · MAMMA', 'Несколько камер · MAMMA'))
        return
    w.run_button.setToolTip(L('Create a new Fusion take without changing the open project.',
                              'Создать новую анимацию Fusion и сохранить текущий проект.'))
    w.run_button.setEnabled(idle and w.video_readable and bool(w.info))
    w.run_button.setText(L('Run RGB Fusion', 'Запустить RGB Fusion'))
    if w.people_root and w.people_state:
        text = L('Selected actors', 'Выбрано актёров') + ' · ' + str(len(w.checked_people()))
    elif w.project is not None and not getattr(w, '_fusion_take', False):
        text = L('Saved motion · Run to create a new Fusion take.',
                 'Открыт старый проект. Запуск создаст новую анимацию Fusion.')
    elif w.project is not None and w.info:
        text = L('Motion', 'Анимация') + f"  ·  {w.info['fps']:g}" + L(' fps', ' кадр/с')
    elif w.video_readable:
        text = L('30 fps  ·  Auto', '30 кадр/с  ·  Автоматически')
    else:
        text = L('Open a video or drop it here.', 'Откройте видео или перетащите его в окно.')
    w.fusion_summary.setText(text)
