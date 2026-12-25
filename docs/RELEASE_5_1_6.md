# RGB Fusion 5.1.6

[Windows updater](https://github.com/padavanr/RGB-Fusion/releases/download/v5.1.6/RGB.Fusion.Update.exe) · [Update guide](FUSION_UPDATES.md#for-users) · [Русский](#русский)

## Character Creator and face tracking

- Fresh compatible CC4 FBX characters can be imported directly through **Choose character**, without an extra mapping step. Authored jaw/eye bones and raw corrective targets are used only when the original expression metadata and rig pass validation. Existing projects retain their saved mode; the shape-only compatibility option is available in Advanced Character Import.
- Short face takes and interrupted visibility no longer break eye smoothing. Frames before the first successfully detected face remain neutral. Existing post-detection gap behavior remains available; motion of an invisible face cannot be recovered reliably.
- In unboxed footage with clearly ambiguous multiple faces, avoid arbitrary face selection and wait for a reliable unique face. An explicitly tracked person keeps the previous selection behavior. This is a conservative safety guard, not biometric identity recognition.
- Optional separate neutral calibration for mouth and eyelids preserves unrelated expressions. Ordinary face capture still needs no extra dialog.

## Stability

- Reject malformed face archives and unsafe crop dimensions; preserve the real partial face track instead of inventing an expression before the first observation.
- Character FBX export correctly completes when a MetaHuman CSV or ARKit TXT is written. If a face track is completely unavailable or damaged, report the face error, keep the exported body and do not publish a misleading empty sidecar.
- Improved handling of damaged/old preview caches, opening and saving projects, export destinations, and recovery after worker/startup errors. Failed jobs leave an existing usable workspace intact and controls available.

## Retargeting

- A crouched or elevated first animated frame is not used as the static reference pose for the supported Native77 path; the stock UE5 FBX exporter preserves static defaults separately from animated curves.

## Русский

### Character Creator и мимика

- Совместимый CC4 FBX теперь можно импортировать через **Выбрать персонажа**, без ручного сопоставления костей. Если оригинальная JSON-метаинформация выражений и риг проходят проверку, используются настоящие кости челюсти и глаз вместе с исходными корректирующими морфами. При несовместимости сохраняется совместимый режим шейпов. Ранее сохранённые проекты автоматически не меняются.
- Исправлены крайние случаи коротких клипов и моргания. До первого обнаружения лица сохраняется нейтральная мимика, а не случайная будущая гримаса. Программа не обещает восстановить мимику, если лицо скрыто от камеры.
- Если в видео без выбранного персонажа явно обнаружено несколько лиц, программа не переключается на произвольное лицо и ждёт надёжного однозначного обнаружения. Для явно выбранного персонажа прежний режим сохраняется. Это защита от ошибок, а не биометрическое распознавание личности.
- Дополнительно можно откалибровать только рот или веки, не сбрасывая остальные выражения; для обычного захвата никаких дополнительных действий не требуется.

### Стабильность

- Некорректные архивы лица и небезопасные размеры области захвата отклоняются. Частичный трек сохраняет реальные наблюдения; до первого обнаружения остаётся нейтральное лицо.
- Исправлено завершение экспорта персонажа с MetaHuman CSV и ARKit TXT. Если лицо недоступно или трек повреждён, сохраняется FBX тела, выводится предупреждение и не создаётся пустой лицевой файл под видом успешного захвата.
- Улучшено восстановление кеша, открытие и сохранение проектов, экспорт файлов и возврат кнопок после ошибки запуска/обработки. Неудачная операция не должна заменять рабочий проект.

### Ретаргет

- Первый кадр с приседом или в воздухе больше не задаёт высоту нейтрального скелета на поддерживаемом пути Native77. Экспорт стандартных UE5 FBX хранит статическую позу отдельно от кривых движения.

Для обновления используется тот же накопительный подписанный пакет, без повторного скачивания моделей. Сохраните проект и завершите обработку перед установкой.
