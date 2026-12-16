"""Application language preference and translated GUI strings."""
from PySide6.QtCore import QLibraryInfo, QSettings, QTranslator

from .paths import HOME, ROOT
from .ru_help import RU_HELP
from .ru_strings import RU

_active_language = "en"
OFFLINE_ARCHIVE = (ROOT / ".setup/offline-weights.json").is_file()


def settings():
    return QSettings(str(HOME / "config" / "language.ini"), QSettings.IniFormat)


def preferred_language():
    return "ru" if settings().value("language", "en") == "ru" else "en"


def save_preferred_language(language):
    preferences = settings()
    preferences.setValue("language", language)
    preferences.sync()
    if preferences.status() != QSettings.Status.NoError:
        raise OSError("Could not save language preference")


def install_language(app):
    global _active_language
    _active_language = preferred_language()
    if _active_language == "ru":
        translator = QTranslator(app)
        directory = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
        if translator.load("qtbase_ru", directory):
            app.installTranslator(translator)
            app.ui_language_translator = translator


def tr(text):
    return RU.get(text, RU_HELP.get(text, text)) if _active_language == "ru" else text


def localized(english, russian):
    return russian if _active_language == "ru" else english


def offline_files_notice():
    return localized(
        "Some program files are missing or damaged. Extract the entire RGB Fusion.zip into a new folder.",
        "Некоторые файлы программы отсутствуют или повреждены. Распакуйте весь архив RGB Fusion.zip в новую папку.")


def add_language_menu(window):
    from PySide6.QtGui import QActionGroup
    from PySide6.QtWidgets import QMessageBox

    menu = window.menuBar().addMenu(localized("Language", "Язык"))
    window.language_menu = menu
    choices = QActionGroup(menu)
    choices.setExclusive(True)
    for code, label in (("en", "English"), ("ru", "Русский")):
        action = menu.addAction(label)
        action.setCheckable(True)
        action.setData(code)
        choices.addAction(action)
        action.setChecked(code == preferred_language())

    def change(action):
        try:
            save_preferred_language(action.data())
        except OSError:
            for choice in choices.actions():
                choice.setChecked(choice.data() == preferred_language())
            QMessageBox.warning(window, menu.title(),
                                localized("Could not save language.", "Не удалось сохранить язык."))
            return
        if action.data() != _active_language:
            QMessageBox.information(
                window, menu.title(),
                localized("Restart RGB Fusion to apply the new language.",
                          "Чтобы сменить язык интерфейса, перезапустите RGB Fusion."),
            )

    choices.triggered.connect(change)

