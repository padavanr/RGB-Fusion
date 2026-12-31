"""Opt-in CPU Lite dialog; no ML imports or changes to the main motion workspace."""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QComboBox, QDialog, QFileDialog, QFormLayout,
                               QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit,
                               QProgressBar, QPushButton, QSpinBox, QVBoxLayout)

from .device_capabilities import MAX_FRAMES, MODEL_SIZE, MODEL_URL, existing_cpu_overlay
from .language import localized as L
from .paths import HOME, ROOT


def _interpreter(root,home):
    # Source-candidate QA can use the existing managed data root, while a
    # normal installation uses the interpreter beside its source files.
    for folder in dict.fromkeys((root,home)):
        python=folder/'runtime_exmr'/'python.exe'
        if python.is_file(): return python
    return root/'runtime_exmr'/'python.exe'


def _publish(source,destination):
    if not source.is_file() or source.is_symlink() or source.stat().st_size==0:
        raise ValueError('Worker did not produce the expected output.')
    # Atomic no-clobber publication in the output directory, even if another
    # process creates the destination while a worker is running.
    os.link(source,destination)


class CpuCaptureDialog(QDialog):
    def __init__(self,parent=None,*,root=ROOT,home=HOME):
        super().__init__(parent)
        self.root=Path(root).resolve(); self.home=Path(home).resolve()
        self.python=_interpreter(self.root,self.home)
        self.worker=None; self.stage=None; self.scratch=None
        self.cancelled=False; self.close_pending=False
        self.output=None; self.raw_output=None; self.result=None; self.capture_result=None
        self.stdout=b''; self.stderr=b''
        self.setWindowTitle(L('CPU Lite · Body Capture','CPU Lite · Захват тела'))
        self.setMinimumWidth(570)
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        layout=QVBoxLayout(self)
        self.notice=QLabel(L(
            'No NVIDIA card required. Experimental CPU body tracking, lower quality than Fusion: '
            '15-joint BVH, hips fixed in place, no finger/face capture or foot contact. Missing or '
            'low-confidence frames are not invented. Use footage with one fully visible person.',
            'Видеокарта NVIDIA не нужна. Экспериментальный захват тела на CPU, качество ниже Fusion: '
            'BVH из 15 суставов, таз на месте, без пальцев, лица и фиксации стоп. Пропущенные и '
            'ненадёжные кадры не додумываются. Снимайте одного человека в полный рост.'))
        self.notice.setWordWrap(True); layout.addWidget(self.notice)
        form=QFormLayout(); layout.addLayout(form)
        self.mode=QComboBox()
        self.mode.addItem(L('Video → NPZ + BVH','Видео → NPZ + BVH'),'capture')
        self.mode.addItem(L('Existing NPZ → BVH','Готовый NPZ → BVH'),'export')
        form.addRow(L('Mode','Режим'),self.mode)
        self.source,self.source_button=self._path_row(form,L('Input','Источник'),self._pick_source)
        self.model,self.model_button=self._path_row(form,L('Model (.task)','Модель (.task)'),self._pick_model)
        default=self.home/'models'/'cpu-lite'/'pose_landmarker_lite.task'
        self.model.setText(str(default))
        download=QPushButton(L('Get official Lite model (5.5 MiB)','Скачать официальную Lite-модель (5,5 МиБ)'))
        self.download_button=download
        download.clicked.connect(lambda:QDesktopServices.openUrl(QUrl(MODEL_URL)))
        self.model_info=QLabel(); self.model_info.setWordWrap(True)
        form.addRow('',download); form.addRow('',self.model_info)
        self.runtime_info=QLabel(); self.runtime_info.setWordWrap(True)
        form.addRow('',self.runtime_info)
        self.output_edit,self.output_button=self._path_row(form,L('New BVH file','Новый файл BVH'),self._pick_output)
        self.start_frame=QSpinBox(); self.start_frame.setRange(0,MAX_FRAMES-1)
        self.start_frame.setToolTip(L('First frame in the saved capture, zero based.','Первый кадр готового захвата, отсчёт с нуля.'))
        form.addRow(L('First frame (NPZ export)','Первый кадр (из NPZ)'),self.start_frame)
        self.frame_count=QSpinBox(); self.frame_count.setRange(0,MAX_FRAMES)
        self.frame_count.setSpecialValueText(L('All (up to 3600)','Все (до 3600)'))
        form.addRow(L('Frame count','Число кадров'),self.frame_count)
        self.status=QLabel(L('Select a video and a verified model.','Выберите видео и проверенную модель.'))
        self.status.setWordWrap(True); layout.addWidget(self.status)
        self.progress=QProgressBar(); self.progress.setRange(0,100); layout.addWidget(self.progress)
        self.log=QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumHeight(115)
        layout.addWidget(self.log)
        buttons=QHBoxLayout(); layout.addLayout(buttons)
        self.start_button=QPushButton(L('Capture and export','Захват и экспорт'))
        self.start_button.clicked.connect(self.begin); buttons.addWidget(self.start_button)
        self.cancel_button=QPushButton(L('Cancel','Отмена')); self.cancel_button.clicked.connect(self.cancel)
        buttons.addWidget(self.cancel_button)
        self.folder_button=QPushButton(L('Open output folder','Открыть папку результата'))
        self.folder_button.clicked.connect(self._open_output); self.folder_button.setEnabled(False); buttons.addWidget(self.folder_button)
        self.close_button=QPushButton(L('Close','Закрыть')); self.close_button.clicked.connect(self.reject); buttons.addWidget(self.close_button)
        self.inputs=(self.mode,self.source,self.source_button,self.model,self.model_button,download,
                     self.output_edit,self.output_button,self.start_frame,self.frame_count)
        self.mode.currentIndexChanged.connect(self._change_mode)
        self.source.editingFinished.connect(self._suggest_output)
        self.model.textChanged.connect(self._refresh)
        self.source.textChanged.connect(self._refresh)
        self.output_edit.textChanged.connect(self._refresh)
        if parent is not None and getattr(parent,'video_path',None):
            self.source.setText(str(parent.video_path)); self._suggest_output()
        self._refresh()

    def _path_row(self,form,title,choose):
        row=QHBoxLayout(); edit=QLineEdit(); button=QPushButton('…')
        button.setFixedWidth(44); button.clicked.connect(choose)
        row.addWidget(edit); row.addWidget(button); form.addRow(title,row)
        return edit,button

    def _change_mode(self):
        self.source.clear(); self.output_edit.clear(); self.start_frame.setValue(0)
        self.progress.setValue(0); self.log.clear(); self._refresh()

    def _pick_source(self):
        filt=L('Video files (*.mp4 *.mov *.avi *.mkv *.webm);;All files (*)',
               'Видео (*.mp4 *.mov *.avi *.mkv *.webm);;Все файлы (*)') if self.mode.currentData()=='capture' else 'CPU capture (*.npz)'
        path,_=QFileDialog.getOpenFileName(self,L('Select input','Выберите источник'),self.source.text(),filt)
        if path: self.source.setText(path); self._suggest_output()

    def _pick_model(self):
        path,_=QFileDialog.getOpenFileName(self,L('Select official Pose Landmarker Lite','Выберите официальный Pose Landmarker Lite'),
                                          self.model.text(),'Pose Landmarker (*.task)')
        if path: self.model.setText(path)

    def _pick_output(self):
        path,_=QFileDialog.getSaveFileName(self,L('Choose NEW BVH file','Выберите НОВЫЙ файл BVH'),
                                          self.output_edit.text(),'BVH (*.bvh)')
        if path: self.output_edit.setText(str(Path(path).with_suffix('.bvh')))

    def _suggest_output(self):
        if self.source.text().strip() and not self.output_edit.text().strip():
            path=Path(self.source.text())
            self.output_edit.setText(str(path.with_name(path.stem+'_CPU_Lite.bvh')))

    def _refresh(self):
        busy=self.worker is not None or self.scratch is not None
        capture=self.mode.currentData()=='capture'
        for control in self.inputs: control.setEnabled(not busy)
        for control in (self.model,self.model_button,self.download_button): control.setEnabled(not busy and capture)
        self.start_frame.setEnabled(not busy and not capture)
        self.cancel_button.setEnabled(busy and not self.cancelled)
        self.start_button.setText(L('Capture and export','Захват и экспорт') if capture else L('Export BVH','Экспорт BVH'))
        valid_model=False
        try:
            model=Path(self.model.text())
            valid_model=model.is_file() and model.stat().st_size==MODEL_SIZE
        except OSError: pass
        self.model_info.setText((L('Model file found. SHA256 is checked by the worker before capture.',
                                     'Файл модели найден. SHA256 проверяется рабочим процессом до захвата.')
                                  if valid_model else
                                  L('Choose the exact official v1 Lite .task. No automatic download.',
                                    'Выберите точный официальный Lite .task версии 1. Автоскачивания нет.'))
                                 if capture else L('No model is needed for BVH export.','Для экспорта BVH модель не нужна.'))
        self.start_button.setEnabled(not busy and self.python.is_file() and bool(self.source.text().strip())
                                     and bool(self.output_edit.text().strip()) and (valid_model or not capture))
        if not self.python.is_file():
            self.status.setText(L('CPU worker runtime is missing. Repair the standard Fusion installation first.',
                                  'Не найден CPU-рантайм. Сначала восстановите стандартную установку Fusion.'))
        if capture:
            try: overlay=existing_cpu_overlay(self.root,self.home)
            except OSError: overlay=None
            self.runtime_info.setText(L('CPU runtime files found; worker checks imports.',
                                        'Файлы CPU-рантайма найдены; импорт проверит рабочий процесс.') if overlay else
                                      L('Managed MediaPipe files not found. Use the complete offline build, or prepare the optional Face Tracking runtime. Nothing will install automatically.',
                                        'Файлы MediaPipe не найдены. Используйте полную офлайн-сборку или подготовьте дополнительный рантайм Face Tracking. Автоустановки нет.'))
        else:
            self.runtime_info.setText('')
        self.runtime_info.setVisible(capture)

    def begin(self):
        if self.worker is not None or self.scratch is not None: return
        self.result=None; self.capture_result=None; self.cancelled=False; self.close_pending=False
        self.folder_button.setEnabled(False); self.log.clear(); self.progress.setRange(0,100); self.progress.setValue(0)
        try:
            source=Path(self.source.text()).resolve(strict=True)
            self.output=Path(self.output_edit.text()).absolute()
            capture=self.mode.currentData()=='capture'
            self.raw_output=self.output.with_suffix('.npz') if capture else None
            if not source.is_file(): raise ValueError('Input file is missing.')
            if self.output.suffix.lower()!='.bvh' or not self.output.parent.is_dir():
                raise ValueError('Choose a new BVH file in an existing folder.')
            for dest in (self.output,self.raw_output):
                if dest is not None and (dest.exists() or dest.is_symlink()):
                    raise ValueError('An output already exists. Choose a different filename.')
            if not self.python.is_file(): raise ValueError('Managed CPU worker interpreter is missing.')
            if capture:
                model=Path(self.model.text()).resolve(strict=True)
                if not model.is_file() or model.stat().st_size!=MODEL_SIZE:
                    raise ValueError('Select the official pinned version-1 Lite model.')
            self.scratch=TemporaryDirectory(prefix='.cpu-lite-',dir=self.output.parent)
            self.scratch_path=Path(self.scratch.name)
            self._source=source; self._frames=self.frame_count.value(); self._start=self.start_frame.value()
            if capture:
                args=['--video',str(source),'--model',str(model),'--out',str(self.scratch_path/'pose.npz')]
                if self._frames: args+=['--frames',str(self._frames)]
                self._launch('capture',args)
            else:
                self._launch_export(source,selected=True)
        except (ValueError,OSError) as exc:
            self._finish_job(L('Could not start.','Не удалось запустить.'),str(exc))

    def _launch_export(self,source,*,selected):
        args=['--export-bvh',str(source),'--out',str(self.scratch_path/'proxy.bvh')]
        if selected:
            args+=['--start-frame',str(self._start)]
            if self._frames: args+=['--frames',str(self._frames)]
        self._launch('export',args)

    def _launch(self,stage,args):
        self.stage=stage; self.stdout=b''; self.stderr=b''; self.result=None
        process=QProcess(self); self.worker=process
        env=QProcessEnvironment.systemEnvironment()
        for key in ('PYTHONHOME','PYTHONPATH'): env.remove(key)
        for key,value in {'RGB_MOCAP_DATA':str(self.home),'CUDA_VISIBLE_DEVICES':'-1',
                          'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2',
                          'PYTHONUTF8':'1','PYTHONDONTWRITEBYTECODE':'1'}.items(): env.insert(key,value)
        process.setProcessEnvironment(env); process.setWorkingDirectory(str(self.root))
        process.setProgram(str(self.python))
        process.setArguments(['-B','-s','-X','utf8','-u','-m','mocap.device_capabilities',
                              *args,'--json-progress'])
        process.readyReadStandardOutput.connect(lambda:self._read_stdout(process))
        process.readyReadStandardError.connect(lambda:self._read_stderr(process))
        process.finished.connect(lambda code,status:self._worker_done(process,code,status))
        process.errorOccurred.connect(lambda error:self._worker_error(process,error))
        self.status.setText(L('Starting CPU worker…','Запускается рабочий процесс CPU…'))
        self.progress.setRange(0,0); self._refresh(); process.start()

    def _read_stdout(self,proc):
        if proc is not self.worker: return
        self.stdout+=bytes(proc.readAllStandardOutput())
        while b'\n' in self.stdout:
            line,self.stdout=self.stdout.split(b'\n',1)
            try: message=json.loads(line)
            except (ValueError,UnicodeError): continue
            if not isinstance(message,dict) or self.cancelled: continue
            if message.get('event')=='result':
                self.result=message.get('result')
            elif message.get('event')=='progress':
                phase=message.get('phase'); current=message.get('current',0); total=message.get('total',0)
                if not isinstance(current,int) or not isinstance(total,int): continue
                label={'verify':L('Verifying model','Проверка модели'),
                       'capture':L('Capturing body landmarks','Захват точек тела'),
                       'bvh':L('Solving BVH skeleton','Расчёт скелета BVH')}.get(phase,'CPU Lite')
                self.status.setText(f'{label}: {current}/{total or "?"}')
                self.progress.setRange(0,total if total>0 else 0)
                if total>0: self.progress.setValue(min(total,max(0,current)))
        if len(self.stdout)>65536: self.stdout=b''

    def _read_stderr(self,proc):
        if proc is self.worker: self.stderr=(self.stderr+bytes(proc.readAllStandardError()))[-12000:]

    def _worker_error(self,proc,error):
        if proc is self.worker and error==QProcess.ProcessError.FailedToStart:
            self.stderr=proc.errorString().encode('utf-8','replace')
            self._worker_done(proc,-1,QProcess.ExitStatus.CrashExit)

    def _worker_done(self,proc,code,status):
        if proc is not self.worker: return
        self._read_stdout(proc); self._read_stderr(proc)
        self.worker=None; proc.deleteLater()
        if self.cancelled:
            self._finish_job(L('Cancelled. No new files published.','Отменено. Новые файлы не сохранены.'))
            return
        success=code==0 and status==QProcess.ExitStatus.NormalExit and isinstance(self.result,dict)
        error=self.stderr.decode('utf-8','replace').strip()
        if self.stage=='capture' and success:
            self.capture_result=self.result
            if (self.scratch_path/'pose.npz').is_file():
                self._launch_export(self.scratch_path/'pose.npz',selected=False)
                return
            success=False
        kept=[]
        try:
            if self.raw_output is not None and self.capture_result and (self.scratch_path/'pose.npz').is_file():
                _publish(self.scratch_path/'pose.npz',self.raw_output); kept.append(str(self.raw_output))
            if self.stage=='export' and success:
                _publish(self.scratch_path/'proxy.bvh',self.output); kept.append(str(self.output))
        except (ValueError,OSError) as exc:
            success=False; error=str(exc)
        if success and self.stage=='export':
            n=self.result.get('frames','?')
            self._finish_job(L(f'BVH ready: {n} frames.',f'BVH готов: {n} кадров.'),'\n'.join(kept),published=bool(kept),success=True)
        elif kept:
            self._finish_job(L('Raw NPZ saved. BVH refused; try a clear continuous frame range.',
                               'NPZ сохранён. BVH не создан; выберите непрерывный участок без пропусков.'),
                             '\n'.join(kept+[error]),published=True)
        else:
            self._finish_job(L('CPU Lite failed; no new output saved.','Ошибка CPU Lite; новые файлы не сохранены.'),
                             error or L('Worker did not produce a valid result.','Рабочий процесс не вернул результат.'))

    def _finish_job(self,message,detail='',*,published=False,success=False):
        if self.scratch is not None:
            try: self.scratch.cleanup()
            except OSError as exc: detail+='\n'+str(exc)
            self.scratch=None
        self.status.setText(message); self.log.setPlainText(detail[-12000:])
        self.progress.setRange(0,100); self.progress.setValue(100 if success else 0)
        self.folder_button.setEnabled(published)
        self.stage=None
        close=self.close_pending; self.close_pending=False
        self._refresh()
        if close: super().reject()

    def _open_output(self):
        if self.output is not None: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output.parent)))

    def cancel(self):
        if self.worker is not None and not self.cancelled:
            self.cancelled=True
            self.status.setText(L('Cancelling CPU worker…','Остановка рабочего процесса CPU…'))
            self.cancel_button.setEnabled(False)
            self.worker.kill()

    def reject(self):
        if self.worker is not None:
            self.close_pending=True; self.cancel()
        else: super().reject()

    def closeEvent(self,event):
        if self.worker is not None:
            self.close_pending=True; self.cancel(); event.ignore()
        else: super().closeEvent(event)


def attach(window):
    """One visible, independent menu entry. Main Fusion selection is unchanged."""
    menu=window.menuBar().addMenu('CPU Lite')
    action=menu.addAction(L('Capture body without NVIDIA…','Захват тела без NVIDIA…'))
    action.setToolTip(L('Experimental independent CPU pose/BVH mode.','Отдельный экспериментальный CPU-режим NPZ/BVH.'))
    menu.aboutToShow.connect(lambda:action.setEnabled(not getattr(window,'busy',False)))
    def show():
        if getattr(window,'busy',False): return
        dialog=getattr(window,'cpu_lite_dialog',None)
        if dialog is None:
            dialog=CpuCaptureDialog(window)
            window.cpu_lite_dialog=dialog
        dialog.open(); dialog.raise_(); dialog.activateWindow()
    action.triggered.connect(show)
    window.cpu_lite_action=action
