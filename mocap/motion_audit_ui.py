"""Cancellable, non-destructive motion review in Keyframe Mode."""
from queue import Empty, SimpleQueue
from threading import Event, Thread

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QHBoxLayout, QHeaderView, QLabel,
                               QProgressBar, QPushButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout)

from .language import localized as L


_METRICS = {
    'noise_mm': ('Wrist jitter · RMS', 'Дрожание кистей · RMS'),
    'noise_deg': ('Wrist rotation · RMS', 'Поворот кистей · RMS'),
    'jitter': ('Wrist jitter', 'Дрожание кисти'),
    'wobble': ('Wrist rotation jitter', 'Дрожание поворота кисти'),
    'reversal': ('Abrupt reversal', 'Резкая смена направления'),
    'turn': ('Rotation snap', 'Рывок поворота'),
    'support': ('Foot target error', 'Отклонение стопы от цели'),
    'grip': ('Hand target error', 'Отклонение кисти от цели'),
    'reach': ('IK target error', 'Отклонение от цели IK'),
}
_REASONS = {
    'busy': ('No quiet interval outside grips and fast motion.',
             'Нет спокойного участка вне хвата и быстрых движений.'),
    'smooth': ('No measurable improvement in quiet sections.',
               'На спокойных участках нет заметного улучшения.'),
    'size': ('The extra keys would exceed the file size limit.',
             'С дополнительными ключами файл превысит допустимый размер.'),
    'noise': ('Another type of jitter increased.', 'Усилилось другое дрожание.'),
    'peak': ('A flagged deviation increased.', 'Усилилось отклонение от допуска.'),
    'contact': ('A contact or IK target shifted.', 'Сместилась опора, хват или цель IK.'),
    'pose': ('The pose changed by over 12 mm.', 'Поза изменилась более чем на 12 мм.'),
    'accent': ('A fast motion or stop changed.', 'Изменился быстрый жест или остановка.'),
}


def _value(key, value):
    if value is None:
        return '—'
    suffix = '°' if key in ('noise_deg','wobble','turn') else L(' mm',' мм')
    return f'{value:.3f}'+suffix


def describe(peak):
    key = peak['key']
    return (f"#{peak['frame']+1}   {peak['role']}   "+L(*_METRICS[key])+
            '   '+_value(key,peak['value'])+'  /  '+_value(key,peak['limit']))


def _work(folder, profile, fps, queue, stop):
    # No references to Qt objects or the editor's mapped files in this thread.
    try:
        from .motion_audit import analyse
        last = -1

        def progress(p):
            nonlocal last
            if p != last:
                last = p
                queue.put(('progress',p))

        result = analyse(folder, profile, fps, smooth=True, progress=progress, cancel=stop)
        queue.put(('done', result))
    except Exception as exc:
        if not stop.is_set():
            queue.put(('error', str(exc)))


def _table(titles):
    table = QTreeWidget()
    table.setHeaderLabels(titles)
    table.setRootIsDecorated(False)
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.setUniformRowHeights(True)
    table.header().setStretchLastSection(False)
    table.header().setSectionResizeMode(QHeaderView.ResizeToContents)
    table.header().setSectionResizeMode(0, QHeaderView.Stretch)
    return table


class AuditDialog(QDialog):
    def __init__(self, editor):
        super().__init__(editor)
        self.setWindowTitle(L('Motion Audit · Pulse','Проверка движения · Pulse'))
        self.setStyleSheet("""
            QDialog { background: #101725; color: #e4edff; }
            QLabel { color: #bdd2ec; }
            QLabel#headline { color: #63decf; font-size: 15px; font-weight: 700; }
            QTreeWidget { color: #dceaff; background: #172235; border: 1px solid #30445e; }
            QTreeWidget::item { padding: 3px 6px; }
            QTreeWidget::item:selected { background: #2f5076; }
            QHeaderView::section { color: #bed6ec; background: #21304a; padding: 4px 8px; border: none; }
            QPushButton { background: #23324b; color: #ddeaff; border: 1px solid #384e6f;
                          border-radius: 5px; padding: 6px 12px; }
            QPushButton:hover { background: #314868; }
            QPushButton#apply:enabled { color: #102037; background: #5bd6c7; font-weight: 600; }
            QPushButton:disabled { color: #7488a3; background: #172235; }
            QProgressBar { background: #19273e; color: #d8ecff; border: none; }
            QProgressBar::chunk { background: #31817f; }
        """)
        self.resize(728, min(646,self.screen().availableGeometry().height()-76))
        self.stop = Event()
        self.messages = SimpleQueue()
        self.result = self.peak = None
        self.apply_layer = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(17,14,17,14)
        self.head = QLabel(L('Checking poses and contacts…', 'Проверяем позы и контакты…'))
        self.head.setObjectName('headline')
        layout.addWidget(self.head)
        self.progress = QProgressBar()
        layout.addWidget(self.progress)
        self.metrics = _table([L('Motion', 'Движение'), L('Current','Сейчас'), L('With Pulse','С Pulse')])
        self.metrics.setSelectionMode(QAbstractItemView.NoSelection)
        layout.addWidget(self.metrics, 3)
        self.status = QLabel(L('Pulse tests arm smoothing away from strikes, stops and grips.',
                                'Pulse проверяет сглаживание рук вне ударов, остановок и хвата.'))
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.PlainText)
        layout.addWidget(self.status)
        self.peaks = _table([L('Current peaks', 'Пики до правки'), L('Joint', 'Кость'),
                             L('Frame','Кадр'), L('Value', 'Значение'), L('Threshold','Порог')])
        layout.addWidget(self.peaks, 2)
        self.guide = QLabel(L(
            'Orange and red marks on the timeline are review suggestions. Click to inspect a peak. '
            'RMS measures rapid variation in slow wrist motion. A dash means no sample.',
            'Оранжевые и красные метки на шкале отмечают места для просмотра. Щёлкните для перехода к пику. '
            'RMS показывает среднеквадратичное дрожание кистей в медленных фазах. Прочерк означает отсутствие замера.'))
        self.guide.setWordWrap(True)
        layout.addWidget(self.guide)
        row = QHBoxLayout()
        layout.addLayout(row)
        self.jump = QPushButton(L('Go to peak', 'К пику'))
        self.apply = QPushButton(L('Add Pulse layer', 'Добавить слой Pulse'))
        self.apply.setObjectName('apply')
        self.close_btn = QPushButton(L('Cancel','Отмена'))
        for b in (self.jump, self.close_btn, self.apply):
            b.setAutoDefault(False)
            row.addWidget(b)
            if b is self.jump:
                row.addStretch()
            b.setEnabled(b is self.close_btn)
        self.peaks.itemDoubleClicked.connect(lambda *_: self.goto())
        self.jump.clicked.connect(self.goto)
        self.apply.clicked.connect(self.commit)
        self.close_btn.clicked.connect(self.reject)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(45)
        self.finished.connect(self.shutdown)
        snapshot = editor.snapshot()
        profile = dict(editor.profile, layers=snapshot[0], contacts=snapshot[4])
        Thread(target=_work, args=(editor.anchors['folder'],profile,editor.fps,self.messages,self.stop),
               daemon=True, name='MotionAudit').start()

    def shutdown(self, *_):
        self.stop.set()
        self.timer.stop()

    def poll(self):
        while True:
            try:
                kind, data = self.messages.get_nowait()
            except Empty:
                return
            if kind == 'progress':
                self.progress.setValue(data)
                if data >= 40:
                    self.head.setText(L('Pulse · checking candidate layers…', 'Pulse · сравниваем варианты сглаживания…'))
            else:
                self.timer.stop()
                self.progress.hide()
                self.close_btn.setText(L('Close','Закрыть'))
                if kind == 'error':
                    self.head.setText(L('Could not check the motion','Не удалось проверить движение'))
                    self.status.setText(data)
                else:
                    self.present(data)
                return

    def present(self, result):
        self.result = result
        first, last = result['before'], result['after']
        self.head.setText(L('Motion Audit   ·   Frames to review   ', 'Проверка движения   ·   Кадров для просмотра   ')+
                          str(first['affected'])+' / '+str(len(first['risk'])))
        for key in ('noise_mm','noise_deg','reversal','turn','grip','support','reach'):
            a, b = first['metrics'][key], last['metrics'][key] if last else None
            item = QTreeWidgetItem([L(*_METRICS[key]),_value(key,a),_value(key,b)])
            if b is not None and a is not None and b < a-.0005:
                item.setForeground(2,QColor('#62e6c6'))
            self.metrics.addTopLevelItem(item)
        if last:
            self.apply.setEnabled(True)
            self.status.setText(result['layer']['name']+L(
                '   ·   Frames to review after smoothing   ', '   ·   Кадров для просмотра после сглаживания   ')+
                str(last['affected'])+L('. Mute the new layer to compare.', '. Выключите новый слой для сравнения.'))
        else:
            self.status.setText(L('No layer proposed. ', 'Слой не предложен. ')+L(*_REASONS[result['reason']]))
        for peak in first['peaks'][:300]:
            key = peak['key']
            item = QTreeWidgetItem([L(*_METRICS[key]),peak['role'],str(peak['frame']+1),
                                    _value(key,peak['value']),_value(key,peak['limit'])])
            item.setForeground(3,QColor('#ff837d' if peak['risk']>1.5 else '#ffba59'))
            self.peaks.addTopLevelItem(item)
        if first['peaks']:
            self.peaks.setCurrentItem(self.peaks.topLevelItem(0))
            self.jump.setEnabled(True)
        self.close_btn.setText(L('Show timeline', 'На шкалу'))

    def goto(self):
        index = self.peaks.currentIndex().row()
        if index >= 0:
            self.peak = self.result['before']['peaks'][index]
            self.accept()

    def commit(self):
        self.apply_layer = True
        self.accept()
