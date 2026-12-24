# RGB Fusion 5.1.5

[Download the Windows updater](https://github.com/padavanr/RGB-Fusion/releases/download/v5.1.5/RGB.Fusion.Update.exe) · [Update and recovery guide](FUSION_UPDATES.md#for-users) · [Русский](#русский)

## Standard tools

- **Lens calibration.** Set measured focal length and optical centre (source-image pixels) in **More tools → Capture settings → Lens**. Auto stays the default. The lens setting is not a replacement for moving-camera tracking.
- **Direct Unreal FBX import.** Automatic recognition of compatible UE4 Mannequin, UE5 Manny and Quinn skeletons. Existing Mixamo import stays available. Custom rigs with different hierarchies can use Easy Mode.
- **Split view and viewport performance.** Two synchronized views of the same take, independent camera controls and less repeated rendering work. The extra view is for inspection and does not change the FBX.
- **MAMMA frame timing.** Correct frame selection on verified constant-rate inputs (24/25/30/50/60 fps). Variable-rate and unsupported inputs retain the original path. This does not automatically synchronize recordings.
- **Safer editing and project loading.** Check support-height boundaries and detect jumps in the existing foot target. Validate saved takes before opening incomplete or invalid data. The check does not create contacts or modify the animation.

## Updates

The installed Windows build now checks a small signed manifest at startup without blocking capture. If a newer package is available, choose **Update now** or **Later**. Later postpones the same package until a startup check after 24 hours; Esc and closing the offer also postpone it. No patch is downloaded or installed after postponing. Manual checking is available at any time.

Save your work, finish processing, and use **File → New Project** before installing if a project is open. Fusion closes for the installation; reopen it afterward. The patch preserves existing models, projects, runtimes and settings.

**Upgrading from 5.1.3 or an earlier build?** Install 5.1.5 through your existing updater. The new startup prompt takes effect after installation. There is no need to download the full offline archive again.

## Русский

### Основные инструменты

- **Калибровка объектива.** В **Другие инструменты → Параметры захвата → Объектив** можно задать измеренное фокусное расстояние и оптический центр в пикселях исходного кадра. По умолчанию остаётся **Авто**. Настройка не заменяет расчёт движения камеры.
- **Прямой импорт Unreal FBX.** Автоматическое распознавание совместимых скелетов UE4 Mannequin, UE5 Manny и Quinn. Импорт Mixamo сохранён, для нестандартных иерархий доступен Easy Mode.
- **Два вида и оптимизация вьюпорта.** Одна анимация и таймлайн, два независимых ракурса; меньше повторной обработки при отображении. Дополнительный вид предназначен для проверки и не изменяет FBX.
- **Синхронизация кадров MAMMA.** Исправлен выбор кадров для проверенных записей с постоянной частотой 24/25/30/50/60 FPS. Это не автоматическая синхронизация разных камер; для других частот и VFR сохраняется прежний путь обработки.
- **Безопасность проекта.** Проверка границ участка высоты опоры выявляет резкие перепады цели стопы, а проверка сохранённых дублей предотвращает открытие некорректных или незавершённых данных. Проверка границ не добавляет контакты и не меняет анимацию.

### Обновления

Программа проверяет подписанный манифест в фоне при запуске. Если есть новая версия, появляется окно **«Обновить сейчас» / «Отложить»**. При отсрочке обновление не скачивается и не устанавливается; повторное предложение того же пакета возможно при запуске не раньше чем через сутки. Esc и закрытие окна также откладывают установку. Ручная проверка в меню **Справка** доступна всегда.

Перед установкой завершите обработку и сохраните проект. Если проект открыт, выберите **Файл → Новый проект** и снова проверьте обновления. Fusion закрывается на время установки, после неё откройте программу снова. Модели, проекты, рабочие среды и настройки сохраняются.

**Если у вас 5.1.3 или более ранняя версия:** установите 5.1.5 обычным способом. Новое окно начнёт работать уже в обновлённой версии. Повторно скачивать большой архив не нужно.
