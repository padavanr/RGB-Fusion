# RGB Fusion for Windows

[Home](../README.md) · [Русский](FUSION_RU.md) · [Test results](TESTS.md)

<a id="install"></a>

## First launch

Use **RGB Fusion.zip** for the ready-to-run Windows build. You need Windows x64, an NVIDIA GPU with a current driver and OpenGL 4.3 support. The extracted folder occupies about **80 GB**. We recommend **100 GB of free space** in addition to the ZIP. Allow extra space for large projects.

[Download RGB Fusion for Windows](https://github.com/padavanr/RGB-Fusion/releases/download/v5.0.0/RGB.Fusion.Download.exe) and choose **Save ZIP**. The download tool saves one **RGB Fusion.zip** (68.36 GB) and checks it automatically. To resume an interrupted transfer, select the same folder and file name. If you already have the ZIP, start below.

### Offline Windows ZIP

1. Extract the **entire archive** to a short, writable path on a local NTFS drive, such as `D:\Tools`. Use a new folder if you already have another version.
2. Open `RGB Fusion` and read `Start here.txt`. Leave the `App` folder beside `RGB Fusion.exe`.
3. Double-click `RGB Fusion.exe`. On first launch, Fusion checks the included model files and updates local paths for this folder. Let the check finish. All files for the included workflows are already in the archive.

RGB Fusion starts in English. To use Russian, choose **Language → Русский** and restart the app. Your choice is saved in this copy of RGB Fusion.

To move the application, close it and move the entire `RGB Fusion` folder. Start the same executable at the new location. Fusion detects the path change.

The [release notes](PUBLIC_BETA.md#components-and-use) describe the included components. The [MIT license](../LICENSE) covers original contributions. Third-party files retain their [own terms](../THIRD_PARTY_NOTICES.md). Inclusion in the ZIP does not grant permission to redistribute them separately.

### First take

Click **Open video**, then **Run RGB Fusion**. The default is 30 fps. Travel and foot contacts are automatic. For new clips up to 15 seconds long, Fusion checks the background for a stationary camera. Longer or ambiguous shots use camera tracking. When the take is ready, click **Export FBX** and choose a file name. Use **Choose character** first if you want to apply the animation to another skeleton. Single-character FBX export includes the mesh by default. **File → Export** opens the full set of options. [See the workspace](media/workspace.png).

### Startup checks

Open **Help → Check System** to inspect the runtimes. After the first check, `App\.setup\offline-status.json` records the folder, number of model files and MAMMA status. If the launcher reports a missing file or a checksum error, check the ZIP against `SHA256SUMS.txt` and extract it again to a fresh folder. Keep your existing projects.

If `mamma_verified` is `false`, see `App\.setup\offline-mamma.log` and [Synchronized cameras](#synchronized-cameras). A failed MAMMA check leaves single-camera capture available.

## Recording and travel

Keep both shoes and the floor in view. For a constant-rate clip such as 60 fps, open **More tools → Capture settings**, choose **Original FPS** and start the run from that dialog. Supported source rates go up to 120 fps. For variable-rate footage use 30 fps. For a moving camera choose **Moving / unknown**.

**Auto** estimates travel from the motion and foot contacts. For a fixed camera without zoom, try **Precision**. In **More tools → Capture settings** choose **Static** and **Precision**, enter the performer's height and mark both ends of a measured line on the floor. Keep the line on the same plane as the feet. This can improve scale. Single-camera depth still has [measurable errors](TESTS.md#single-camera-travel).

Turn off **Follow Actor** and enable **Motion Path** to inspect travel against the grid. These controls affect only the preview. Check heel lift, toe contact and pivots, especially where one leg hides the other.

## Jumps and hands

New takes use the corrections automatically. Opening a saved project preserves its motion. To apply updated tracking, process the original footage again. To apply character corrections, retarget the take again and inspect it on the target mesh.

- **Jumps.** Use a fixed camera and include the floor, takeoff and landing. The estimated [jump height](TESTS.md#jump-height) can change with frame rate. Check the second foot during [landing](TESTS.md#landings).
- **Fingers.** Leave a few clear frames before a hand passes behind the body. Fusion can hold the last reliable finger pose while the wrist moves. The pose updates once the new grip is visible.
- **Contact.** Corrections depend on the target geometry. Check palm support, crossed fingers and loose sleeves in slow motion. Hands and sleeves can still intersect in the [dance test](TESTS.md#contacts-and-occlusion).

## Characters

In the offline build, **Choose character** offers the reconstructed RGB surface, UE5 Manny, UE5 Quinn, the UE4 Mannequin and Mixamo Xbot. The body files needed to display the RGB surface are included. See the [character terms](../assets/mannequins/NOTICE.md).

### Custom FBX

Open **Mannequins → Easy Mode** for a skinned FBX with one armature. Automatic mapping recognizes common UE, Mixamo, Character Creator / iClone and Unity / Godot / VRM Humanoid bone names. These profiles match bones in the character you provide.

Check [the mapping](media/mapping.png). To correct a match, select a role, then click a bone in the hierarchy on the right. Assign all 22 body roles. The 30 finger segments are optional. Inspect the rest pose and play a few frames with bent elbows and visible hands. Select the character and export animation alone or include its mesh. For native VRM and PMX files use the character importer.

### Mixamo

Select Mixamo Xbot to preview a take immediately in the offline build. For another Mixamo character, load its FBX in [Easy Mode](#custom-fbx).

## Several performers

For one camera, set the time range and sample rate before choosing **File → Find actors in video**. Choose the performers and run Fusion. The tracking pass fixes the range and rate. Groups use automatic depth. Assign a character to each actor. You can apply one preset to different actors. The scene supports up to eight characters.

Select a character to export a single performance. **Export all characters** saves one FBX per assigned take and a shared `timing.json` in a new folder. Use the start times when assembling the files in an editor. Use individual export for facial settings.

### Synchronized cameras

Multi-camera capture uses MAMMA. The bundled native modules support GPUs with **NVIDIA compute capability 12.0**. On a different GPU architecture, you can still process single-camera video. See [Startup checks](#startup-checks) to check MAMMA readiness.

Use at least two fixed cameras recording the same action at the same time. Keep one video per camera. An edit that cuts from one angle to another cannot provide simultaneous views.

Choose **File → Open synchronized cameras**. Load the matching calibration or select automatic estimation, then choose **Run multi-camera capture**. The shared timeline runs at 30 fps. Our [four-camera test](TESTS.md#face-groups-and-cameras) used supplied calibration. Automatic calibration still needs validation.

## Face

1. Enable **More tools → Capture settings → Capture facial expressions** for a new take. On an existing take with prepared video use **More tools → Track Face**. MediaPipe runs on the CPU and is included in the offline ZIP. **Face landmarks** controls viewport drawing.
2. If the face is small or turned, try **Sensitive Detection**. Check a relaxed, eyes-open frame before setting neutral.
3. Select a character and enable **Export face**. **ARKit / Custom rig · FBX** can use named relative blendshapes or a custom mapping. Open **Map face channels** to choose a region, channel and target. For a facial bone specify the local axis and signed amount in degrees or metres. Unmapped expressions are skipped. The character needs actual facial shapes or independent, undriven bones. Save a JSON profile for reuse.
4. **MetaHuman · Live Link Face CSV** writes a sidecar for import. There is no direct DNA or Control Rig bake. Head and eye rotation fields and the unsupported tongue channel are zero. **ARKit · TXT** includes timing and tracking status. Inspect missed frames before delivery.

A test character retained its jaw animation and facial shapes after FBX export and reimport. MetaHuman playback still needs testing in Unreal Editor.
