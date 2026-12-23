"""Installation-local opt-in for the 5.1 character post-processing tools."""
from . import resource_safety
from .language import localized as L


KEY = 'fusion_experimental_postprocessing'


def enabled(window):
    return getattr(window, 'experimental_postprocessing', False) is True


def available(window):
    return not (window.busy or window.contact_saving or window.mamma_pending
                or getattr(window, '_preview_export', None) is not None
                or getattr(window, 'character_refresh_queue', None))


def attach(window, help_menu):
    try:
        settings = resource_safety.read_settings(resource_safety.path())
    except (OSError, ValueError):
        settings = {}
    window.experimental_postprocessing = settings.get(KEY) is True
    help_menu.addSeparator()
    menu = help_menu.addMenu('Experimental')
    menu.setToolTipsVisible(True)
    action = menu.addAction(L('5.1 post-processing', 'Постобработка 5.1'))
    window.experimental_action = action
    action.setCheckable(True)
    action.setChecked(enabled(window))
    action.setToolTip(L(
        'Enable adaptive arms, Pulse Auto, props, grips and IK layers. Support height is always available.',
        'Включает адаптацию рук, Pulse Auto, реквизит, хват и слои IK. Высота опоры доступна в обоих режимах.'))

    def change(checked):
        if not available(window):
            action.setChecked(enabled(window))
            return
        try:
            resource_safety.update({KEY: checked})
        except (OSError, ValueError):
            action.setChecked(enabled(window))
            window.status.setText(L('Cannot save Experimental settings.',
                                    'Не удалось сохранить настройки Experimental.'))
            return
        window.experimental_postprocessing = checked
        window.stop_playback()
        window.character_loader.reset(postprocessing=checked)
        window.character_assets.clear()
        window.motion_view.clear_characters()
        window.update_foot_contacts()
        window.update_readiness()
        window.motion_view.update()
        window.status.setText(L(
            '5.1 post-processing on. Retarget again for automatic cleanup.',
            'Постобработка 5.1 включена. Для автоматической чистки повторите перенос на персонажа.')
            if checked else L(
            '5.1 layers and props paused. Retarget again to replace previously baked corrections.',
            'Слои и реквизит 5.1 отключены. Для замены запечённых правок повторите перенос на персонажа.'))

    action.triggered.connect(change)
    menu.aboutToShow.connect(lambda: action.setEnabled(available(window)))
    menu.addSeparator()
    details = menu.addAction(L('What changes?', 'Что изменится?'))

    def explain():
        from PySide6.QtWidgets import QMessageBox
        QMessageBox.information(window, 'Experimental', L(
            '5.1 post-processing enables\n\n'
            '• Adaptive arms, Character Creator motion corrections and Pulse Auto on a new transfer\n'
            '• Props, grips, handoffs, drops and throws\n'
            '• IK layers, pivots, weights and contact keys\n\n'
            'When off, saved layers and props are kept but excluded from preview and FBX. '
            'Retarget again to change baked motion. Support height works in both modes.',
            'С постобработкой 5.1 доступны\n\n'
            '• Адаптация рук, коррекция движений Character Creator и Pulse Auto при новом переносе\n'
            '• Реквизит, хват, перехваты, падения и броски\n'
            '• Слои IK, пивоты, веса и ключи контактов\n\n'
            'При отключении слои и реквизит остаются в проекте, но не попадают в просмотр и FBX. '
            'Чтобы изменить запечённое движение, повторите перенос. Высота опоры работает в обоих режимах.'))

    details.triggered.connect(explain)
