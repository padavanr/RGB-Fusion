"""Credits shared by the developer checkout and the offline installation."""
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QDialog, QFrame, QHBoxLayout, QLabel, QMenu, QPushButton, QVBoxLayout

from .fusion_updates import VERSION
from .language import localized as L
from .paths import ROOT


def credits():
    return (
        ('RGB MoCap', 'Toyxyz', L('Original motion capture project', 'Автор оригинального проекта захвата движения')),
        ('RGB Fusion', 'Igor Rykov', L('Creator of RGB Fusion and its animation tools',
                                     'Автор RGB Fusion и инструментов анимации')),
        ('AnimForge', 'Kirill Batashov', L('Motion cleanup, grip and animation review methods',
                                          'Методы чистки движений, настройки хвата и проверки анимации')),
    )


def dialog(window):
    box = QDialog(window)
    box.setWindowTitle(L('About the authors', 'Об авторах'))
    box.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
    layout = QVBoxLayout(box)
    layout.setContentsMargins(22, 18, 22, 16)
    layout.setSpacing(12)
    header = QHBoxLayout()
    icon = QLabel()
    icon.setPixmap(QPixmap(str(ROOT/'assets/rgbmocap-icon.png')).scaledToWidth(42, Qt.SmoothTransformation))
    header.addWidget(icon)
    header.addSpacing(6)
    header.addWidget(QLabel('<span style="font-size:17pt"><b>RGB Fusion</b></span>'), 1)
    header.addWidget(QLabel('v'+VERSION))
    layout.addLayout(header)
    for project, person, contribution in credits():
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        layout.addWidget(line)
        title = QHBoxLayout()
        title.addWidget(QLabel('<b>'+project+'</b>'), 1)
        author = QLabel('<b>'+person+'</b>')
        author.setTextInteractionFlags(Qt.TextSelectableByMouse)
        title.addWidget(author)
        layout.addLayout(title)
        layout.addWidget(QLabel(contribution))
    close = QPushButton(L('Close', 'Закрыть'))
    close.setDefault(True)
    close.clicked.connect(box.accept)
    layout.addSpacing(2)
    layout.addWidget(close, 0, Qt.AlignRight)
    return box


def add_credits(window):
    def show():
        about = dialog(window)
        try:
            about.exec()
        finally:
            about.deleteLater()

    for menu in window.menuBar().findChildren(QMenu):
        if window.check_system_action in menu.actions():
            menu.addSeparator()
            window.fusion_about = menu.addAction(L('About the authors…', 'Об авторах…'), show)
            return
