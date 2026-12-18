"""Interruptible static prop import."""
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QDialog, QLabel, QPushButton, QProgressBar, QVBoxLayout

from .language import localized as L


class _Work(QThread):
    progress = Signal(str,int,int)

    def __init__(self,parent,job):
        super().__init__(parent)
        self.job,self.value,self.error = job,None,''

    def advance(self,step,done,total):
        if self.isInterruptionRequested():
            raise InterruptedError()
        self.progress.emit(step,done,total)

    def run(self):
        try:
            self.value = self.job(self.advance,self.isInterruptionRequested)
        except InterruptedError:
            pass
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class Task(QDialog):
    def __init__(self,owner,job):
        super().__init__(owner)
        self.setWindowTitle(L('Props and grip','Реквизит и хват'))
        self.setMinimumWidth(420)
        self.cancelled = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22,18,22,18)
        layout.setSpacing(14)
        self.label = QLabel()
        self.bar = QProgressBar()
        self.skip = QPushButton(L('Cancel','Отмена'))
        self.skip.clicked.connect(self.reject)
        self.skip.setAutoDefault(False)
        for widget in (self.label,self.bar,self.skip):
            layout.addWidget(widget)
        self.update_status('import',0,0)
        self.worker = _Work(self,job)
        self.worker.progress.connect(self.update_status)
        self.worker.finished.connect(self.finished_work)

    def update_status(self,step,done,total):
        if self.cancelled:
            return
        self.label.setText(L('Reading the model…','Загружаю модель…'))
        self.bar.setRange(0,total)
        self.bar.setValue(done)

    def reject(self):
        self.cancelled = True
        if self.worker.isRunning():
            self.worker.requestInterruption()
            self.skip.setEnabled(False)
            self.label.setText(L('Cancelling…','Отменяю…'))
        else:
            super().reject()

    def finished_work(self):
        if self.cancelled:
            super().reject()
        else:
            self.accept()

    def perform(self):
        self.worker.start()
        try:
            if self.exec() and not self.cancelled:
                return self.worker.value,self.worker.error
            return None,''
        finally:
            self.worker.requestInterruption()
            self.worker.wait()
            self.deleteLater()


def read(owner,path):
    from .prop_import import read_mesh
    from .retarget.prop_custom import pack
    return Task(owner,lambda progress,cancel:pack(*read_mesh(path,cancel))).perform()
