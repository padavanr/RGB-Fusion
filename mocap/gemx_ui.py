"""Settings and launch for the optional GEM-X worker."""
from .language import localized, tr

import json
import uuid

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QGroupBox, QInputDialog, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget

from .gemx_runtime import configuration


class GemXWorkspace:

    def build_gemx_settings(self):
        from .gemx_options import SMOOTHING, SMOOTHING_HELP
        from .tooltips import tooltip_text
        from .workspace_ui import WrappedLabel

        page = QWidget()
        page.setProperty('motion_tool', 'gemx')
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        layout.setAlignment(Qt.AlignTop)
        group = QGroupBox('GEM-X Settings')
        box = QVBoxLayout(group)
        box.setSpacing(7)
        layout.addWidget(group)
        box.addWidget(QLabel('Smoothing'))
        self.gemx_smoothing = QComboBox()
        for key, label in SMOOTHING.items():
            self.gemx_smoothing.addItem(label, key)
        self.gemx_smoothing.setToolTip(tooltip_text(SMOOTHING_HELP))
        self.gemx_smoothing.currentIndexChanged.connect(self.gemx_settings_changed)
        box.addWidget(self.gemx_smoothing)
        box.addWidget(QLabel(localized('Person','Актёр')))
        self.gemx_actor_mode = QComboBox()
        self.gemx_actor_mode.addItem(localized('Automatic (YOLOX)','Автоматически (YOLOX)'), 'auto')
        self.gemx_actor_mode.addItem(localized('Saved SAM 3.1 actor','Сохранённый актёр SAM 3.1'), 'sam31')
        box.addWidget(self.gemx_actor_mode)
        self._gemx_actor_ref = None
        self.gemx_actor_button = QPushButton(localized('Choose saved actor…','Выбрать сохранённого актёра…'))
        self.gemx_actor_button.clicked.connect(self.choose_gemx_actor)
        box.addWidget(self.gemx_actor_button)
        self.gemx_actor_label = WrappedLabel()
        self.gemx_actor_label.setObjectName('muted')
        self.gemx_actor_label.hide()
        box.addWidget(self.gemx_actor_label)
        self.gemx_actor_mode.currentIndexChanged.connect(self.gemx_settings_changed)
        self.gemx_notice = WrappedLabel()
        self.gemx_notice.setObjectName('muted')
        self.gemx_notice.hide()
        box.addWidget(self.gemx_notice)
        self.model_pages.addWidget(page)

    def gemx_options(self):
        from .gemx_options import options
        value = {'smoothing': self.gemx_smoothing.currentData()}
        if self.gemx_actor_mode.currentData() == 'sam31' and self._gemx_actor_ref is not None:
            value['sam31'] = dict(self._gemx_actor_ref)
        return options(value)

    def restore_gemx_options(self, value):
        from .gemx_options import options
        # A corrupt saved selection must not silently become Auto. Require a
        # new explicit actor choice instead.
        selected = isinstance(value,dict) and value.get('sam31') is not None
        try:
            value = options(value)
        except ValueError:
            value = options()
        self.gemx_smoothing.blockSignals(True)
        self.gemx_actor_mode.blockSignals(True)
        try:
            self.gemx_smoothing.setCurrentIndex(self.gemx_smoothing.findData(value['smoothing']))
            self._gemx_actor_ref = value.get('sam31')
            self.gemx_actor_mode.setCurrentIndex(self.gemx_actor_mode.findData('sam31' if selected else 'auto'))
        finally:
            self.gemx_smoothing.blockSignals(False)
            self.gemx_actor_mode.blockSignals(False)
        self.sync_gemx_actor_controls()

    def gemx_settings_changed(self, *_):
        self.sync_gemx_actor_controls()
        if hasattr(self, 'readiness'):
            self.update_readiness()

    def sync_gemx_actor_controls(self):
        selected = self.gemx_actor_mode.currentData() == 'sam31'
        self.gemx_actor_label.setVisible(selected)
        ref = self._gemx_actor_ref
        if selected and ref is not None:
            self.gemx_actor_label.setText(localized(
                f"Person #{ref['person']} · {ref['project']}",
                f"Актёр №{ref['person']} · {ref['project']}"))
        elif selected:
            self.gemx_actor_label.setText(localized(
                'Choose one saved SAM 3.1 actor for this video and trim.',
                'Выберите одного сохранённого актёра SAM 3.1 для этого видео и диапазона.'))

    def choose_gemx_actor(self):
        if self.busy or self.contact_saving:
            return
        if not self.info or not self.video_path:
            self.show_gemx_start_error(localized('Open a video first.','Сначала откройте видео.'))
            return
        from .gemx_selection_ui import saved_choices
        from .offline_jobs import single_root
        try:
            root = self.workspace_root or single_root(self.video_path,self.info)
            first,last = self.processing_range()
            choices = saved_choices(root,self.video_path,first,last,self.selected_interpolation())
            if not choices:
                # The user asked for a chosen actor, so leave a visible
                # unresolved SAM selection rather than silently running Auto.
                self._gemx_actor_ref = None
                self.gemx_actor_mode.setCurrentIndex(self.gemx_actor_mode.findData('sam31'))
                self.gemx_settings_changed()
                message = localized(
                    'No compatible saved SAM 3.1 person. In this workspace, use ExMR, FlowHMR or GVHMR with 30 fps '
                    'and Find person (SAM 3.1). Then return to GEM-X with the same trim and interpolation.',
                    'Нет подходящего сохранённого актёра SAM 3.1. В этом проекте выберите ExMR, FlowHMR или GVHMR, '
                    '30 кадров/с и Найти человека (SAM 3.1). Затем вернитесь в GEM-X с тем же диапазоном и интерполяцией.')
                self.status.setText(message)
                QMessageBox.information(self,'SAM 3.1',message)
                return
            index = next((i for i,(_,ref) in enumerate(choices) if ref==self._gemx_actor_ref),0)
            name,ok=QInputDialog.getItem(self,localized('Choose actor','Выберите актёра'),
                localized('Saved SAM 3.1 people in the current clip:','Сохранённые актёры SAM 3.1 для текущего клипа:'),
                [label for label,_ in choices],index,False)
            if ok:
                self._gemx_actor_ref = dict(next(ref for label,ref in choices if label==name))
                self.gemx_actor_mode.setCurrentIndex(self.gemx_actor_mode.findData('sam31'))
                self.gemx_settings_changed()
        except (OSError,ValueError,RuntimeError) as error:
            self.show_gemx_start_error(str(error))

    def sync_gemx_controls(self):
        self.gemx_smoothing.setEnabled(not self.busy)
        self.gemx_actor_mode.setEnabled(not self.busy and not self.contact_saving)
        self.gemx_actor_button.setEnabled(not self.busy and not self.contact_saving)
        self.sync_gemx_actor_controls()
        if self.model_choice.currentData() != 'gemx':
            return
        message = ''
        if self.project is not None:
            try:
                state = json.loads((self.project / 'project.json').read_text(encoding='utf-8'))
                from .gemx_options import options
                if (state.get('pipeline', {}).get('model') == 'gemx'
                        and options(state.get('gemx_options')) != self.gemx_options()):
                    message = 'Reconstruct 3D to apply GEM-X settings.'
            except (OSError, ValueError, AttributeError):
                pass
        self.gemx_notice.setText(message)
        self.gemx_notice.setVisible(bool(message))
        self.find_person_button.hide()
        self.people_help_dialog.setText(localized(
            'GEM-X automatically reconstructs one primary person by default. To choose another actor, '
            'find people with SAM 3.1 in ExMR, FlowHMR or GVHMR in the same 30 fps workspace/trim, '
            'then choose the saved actor in GEM-X Settings.',
            'По умолчанию GEM-X реконструирует одного основного актёра. Чтобы выбрать другого, '
            'найдите актёров с SAM 3.1 в ExMR, FlowHMR или GVHMR в том же проекте и диапазоне 30 кадров/с, '
            'затем выберите сохранённого актёра в настройках GEM-X.'))
        self.run_button.setToolTip(tr('Reconstruct one fixed-camera clip as a native SOMA surface and skeleton.'))
        self.export_action.setToolTip(tr('Export native SOMA as FBX, BVH or a portable Blender bundle. Select a retargeted character to export its motion.'))
        self.run_button.setEnabled(not self.busy and not self.contact_saving)

    def show_gemx_start_error(self, reason):
        message = 'Cannot start GEM-X: ' + reason
        self.status.setText(message)
        self.log.append(message)
        QMessageBox.warning(self, 'GEM-X', reason)

    def run_gemx(self):
        if self.busy or self.contact_saving:
            return
        if not self.info or not self.video_path:
            self.show_gemx_start_error('Open a video before reconstructing.')
            return
        from .models import BY_KEY, missing, ready
        from .gemx_models import reconstruction_keys
        from .gemx_tracking import resolve_track
        from .offline_jobs import single_root, write_jobs

        try:
            value = self.gemx_options()
            ref = value.get('sam31')
            actor_mode = getattr(self,'gemx_actor_mode',None)
            if actor_mode is not None and actor_mode.currentData() == 'sam31' and ref is None:
                raise ValueError(localized('Choose a saved SAM 3.1 actor first.','Сначала выберите сохранённого актёра SAM 3.1.'))
            interpolation = self.selected_interpolation()
            if not self.ready_for_interpolation(interpolation):
                return
            start, end = self.processing_range()
            if end - start > 60.001 or round((end - start) * 30) < 4:
                raise ValueError('Trim to 4–1,800 frames at 30 fps (up to 60 seconds).')
            root = self.workspace_root or single_root(self.video_path, self.info)
            if ref is not None:
                # Reject stale fingerprint, changed trim/pixels or missing
                # actor before queuing work. The worker repeats this guard.
                resolve_track(root,ref,self.video_path,start,end,interpolation)
                unavailable = [BY_KEY[key] for key in reconstruction_keys(True) if not ready(BY_KEY[key])]
            else:
                unavailable = missing('gemx_assets')
            configuration()
            if unavailable:
                self.status.setText(tr('Prepare the missing GEM-X files in Model Manager.'))
                self.open_model_manager()
                return
            request = dict(root=str(root), video=str(self.video_path),
                           start=start, end=end, interpolation=interpolation,
                           correct=self.motion_correction.isChecked(), correction=self.selected_correction_options(),
                           gemx_options=value)
            if ref is not None:
                request['sam31'] = ref
            _, jobs = write_jobs('gemx', request)
            self.start_jobs(jobs)
        except (OSError, ValueError, RuntimeError) as error:
            self.show_gemx_start_error(str(error))
