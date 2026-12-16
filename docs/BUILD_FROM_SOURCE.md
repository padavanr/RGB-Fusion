# RGB Fusion

[English](#source-zip-or-git) · [Русский](#сборка-из-исходного-кода)

## Source ZIP or Git

This section applies only to the source tree and `RGB Fusion - Source.zip`. They exclude trained weights, restricted model files and the Xbot FBX. Setup requires internet access.

Extract the source ZIP or clone the repository into a short, writable path on a local NTFS drive. Run `install.cmd` from the repository root. It installs the base runtimes, Blender and FFmpeg and builds `RGB Fusion.exe` locally. Start this executable in the same folder. If only the launcher build failed, use `RGBMoCap.cmd`.

### Model files

1. Open **Help → Check System** to check the installation.
2. Open **Editing tools → Model Manager**. Visit both the **FlowHMR** and **ExMR** tabs. Use **Download All** for public files. For rows marked for manual download, choose **Manual Download**, obtain the file from the provider, then use **Import** on that row. Some providers require an account or approval.
3. If a model file is missing, see [FlowHMR](models/FLOWHMR.md) and [ExMR](models/EXMR.md). FlowHMR needs the neutral SMPL+H model for AMASS with 16 shape coefficients. ExMR needs neutral SMPL-X v1.1 and the right-hand MANO model. Include the shared tracking files. A moving or unknown camera also needs VGGT-Omega.

For multi-camera capture, follow the [MAMMA setup guide](MAMMA.md#before-installing). The source build fetches MediaPipe components on first use of face tracking.

### Preparing Xbot

To add the Xbot preset to a source build, use an authorized, rigged Xbot source named `mixamo.glb`. Put it in a `Rigs` folder beside the repository folder. After installation, open Command Prompt in the repository root and run the following command.

```cmd
runtime_character\blender.exe -b --factory-startup --disable-autoexec --python-exit-code 1 -P tools\prepare_fusion_presets.py -- ..\Rigs mixamo
```

The tool writes `assets/mannequins/mixamo.fbx` and refuses to overwrite an existing file.

### Other processing tools

The base installer also prepares the GVHMR runtime, FFmpeg, Blender and native motion correction. Close RGB Fusion before running a separate setup script. Check each component’s license and hardware requirements. The model pages list the files each workflow uses.

| Workflow | Source build |
|---|---|
| Synchronized cameras | [MAMMA](MAMMA.md#install-the-runtime) uses `Setup_MAMMA.cmd` and requires CUDA build tools. |
| Group reconstruction | [PromptHMR](models/PROMPTHMR.md#install-the-separate-runtime) uses `Setup_PromptHMR.cmd` and requires CUDA build tools. |
| Native77 | [GEM-X](models/GEMX.md#setup) uses `Setup_GEMX.cmd` and shares the ExMR Python runtime. |
| Person tracking | [SAM 3.1](models/SAM31.md#setup) uses `Setup_SAM31.cmd`. Load the weights through Model Manager. |
| Object tracking | [Track Object](USER_GUIDE.md#object-tracking) uses SAM 3.1 and `Setup_MoSE3.cmd`. |
| First-person tracking | [ViDiHand2](FIRST_PERSON_ARMS.md#local-runtime-setup) uses `Setup_ViDiHand2.cmd` and shares the FlowHMR CUDA environment. |

After an update, rerun a component’s setup only if the app requests it. Model Manager may require manual import for some providers.

## Сборка из исходного кода

Этот раздел относится только к репозиторию и архиву `RGB Fusion - Source.zip`. В них нет весов нейросетей, файлов моделей с ограниченным доступом и FBX для Xbot. Для установки нужен интернет.

Распакуйте архив с исходным кодом или клонируйте репозиторий в доступную для записи папку с коротким путём на локальном диске NTFS. Запустите `install.cmd` в корне репозитория. Установщик подготовит основные рабочие среды, Blender и FFmpeg, затем соберёт `RGB Fusion.exe`. Запустите этот файл из той же папки. Если компоненты установлены, но программа запуска не собралась, используйте `RGBMoCap.cmd`.

### Файлы моделей

1. Откройте **Справка → Проверить систему**.
2. Откройте **Редактирование → Менеджер моделей**. Проверьте обе вкладки, **FlowHMR** и **ExMR**. На каждой нажмите **Скачать всё** для загрузки общедоступных файлов. Если в строке указана **Ручная загрузка**, скачайте файл на сайте поставщика и нажмите **Импорт** в той же строке. Некоторые поставщики требуют регистрации или одобрения заявки.
3. Если программа сообщает об отсутствии файла, проверьте списки для [FlowHMR](models/FLOWHMR.md) и [ExMR](models/EXMR.md). Для FlowHMR нужна нейтральная модель SMPL+H для AMASS с 16 коэффициентами формы тела. Для ExMR нужны нейтральная SMPL-X v1.1 и MANO для правой кисти. Установите и общие файлы отслеживания. Для подвижной камеры или неизвестного типа съёмки дополнительно нужна VGGT-Omega.

Для съёмки с нескольких камер выполните [установку MAMMA](MAMMA.md#before-installing). При сборке из исходного кода компоненты MediaPipe загружаются при первом запуске захвата мимики.

### Подготовка Xbot

Чтобы добавить пресет Xbot в сборку из исходного кода, подготовьте копию Xbot со скелетом, которую вам разрешено использовать. Назовите файл `mixamo.glb` и поместите его в папку `Rigs` рядом с папкой репозитория. После установки откройте командную строку в корне репозитория и выполните команду.

```cmd
runtime_character\blender.exe -b --factory-startup --disable-autoexec --python-exit-code 1 -P tools\prepare_fusion_presets.py -- ..\Rigs mixamo
```

Скрипт создаст `assets/mannequins/mixamo.fbx`. Если файл уже существует, скрипт остановится без перезаписи.

### Дополнительные инструменты

Базовая установка также подготавливает рабочую среду GVHMR, FFmpeg, Blender и средства коррекции движения. Перед запуском отдельного сценария закройте RGB Fusion. Проверьте лицензию компонента и его требования к оборудованию. Файлы для каждого режима перечислены на странице соответствующей модели.

| Режим | Сборка из исходного кода |
|---|---|
| Синхронная съёмка с нескольких камер | Для [MAMMA](MAMMA.md#install-the-runtime) запустите `Setup_MAMMA.cmd`. Потребуются средства сборки CUDA. |
| Реконструкция группы | Для [PromptHMR](models/PROMPTHMR.md#install-the-separate-runtime) запустите `Setup_PromptHMR.cmd`. Потребуются средства сборки CUDA. |
| Native77 | Для [GEM-X](models/GEMX.md#setup) запустите `Setup_GEMX.cmd`. Используется среда Python для ExMR. |
| Отслеживание актёров | Для [SAM 3.1](models/SAM31.md#setup) запустите `Setup_SAM31.cmd`. Загрузите веса через менеджер моделей. |
| Отслеживание объектов | Для [отслеживания объектов](USER_GUIDE.md#object-tracking) нужны SAM 3.1 и `Setup_MoSE3.cmd`. |
| Съёмка от первого лица | Для [ViDiHand2](FIRST_PERSON_ARMS.md#local-runtime-setup) запустите `Setup_ViDiHand2.cmd`. Используется среда CUDA для FlowHMR. |

После обновления повторно запускайте сценарий для компонента, только если этого требует программа. Для некоторых поставщиков может потребоваться ручной импорт файлов.
