# RGB Fusion for Windows

[Home](../README.md) · [Русский](FUSION_RU.md) · [Test results](TESTS.md)

## Standard workflow

**Open video → Choose character → Run RGB Fusion → Export FBX**

Start here for ordinary capture and character transfer. The standard settings include [retargeting](#retargeting-a-saved-character), [support height](#support-height), Character Creator face mapping and Easy FBX export checks.

**File → New Project** (`Ctrl+N`) clears the active workspace without restarting. Saved files and recent projects are kept. To retain unsaved work, cancel and use **Save Project As** first.

### Experimental post-processing

In 5.1.5, **Help → Experimental → 5.1 post-processing** starts **off**. Select **What changes?** in the same menu for a summary. Wait for any processing or export to finish before changing the setting. Fusion remembers the choice for this installation across projects and restarts.

| With the checkbox on | With the checkbox off |
|---|---|
| New transfers can use [adaptive arms and Pulse Auto](#automatic-motion-cleanup). | New transfers use the standard retargeting and contact corrections. |
| Edit [props and grips](#props), [IK layers](#ik-pivot-correction-layers), pivots, influence and contact keys. | The additional editing controls are hidden. |
| Saved layers and props contribute to the preview and character FBX. | The files stay in the project. Preview and character FBX skip those layers and props. |

**Opening a 5.1.0–5.1.2 project?** Enable the checkbox before previewing or exporting earlier edits. The switch leaves previously baked motion in place. To change the bake, right-click the character, choose **Retarget** and select the source performer again. You can reuse the prepared capture.

### Support height

In **Multi Level**, enable foot correction and click **Apply Correction** to create contact intervals. Go to the landing, open **Support height…** below the timeline and choose the foot or both feet. Enter the frame range, including the last frame, and the absolute **World Y** in metres. For a 30 cm step above a floor at Y = 0, enter **0.30 m**. Click **Apply Correction** again.

This adjusts existing RGB Fusion or FlowHMR foot contacts in both modes. Frames in the air stay free. Place range boundaries between contacts to avoid a sudden change. Use **Clear override for this range** in the same dialog to remove a height. **Reset Locks** resets contact timing and keeps height overrides.

For the FlowHMR **Initial** result in **Multi Level**, click **Check boundaries** before accepting the height. It reads the last applied correction; if the result is out of date, apply the correction first and check again. It reports newly introduced large steps in the target World Y where a foot is marked locked on both sides of the boundary. This is not a prediction of pelvis or foot motion or proof of a real contact with the floor. A boundary without exact archived samples is not checked. Clearing restores automatic goals, but the original values may not be available separately to predict a step. The check saves nothing and does not change the animation.

<a id="install"></a>

## First launch

Use **RGB Fusion.zip** for the ready-to-run Windows build. You need Windows x64, an NVIDIA GPU with a current driver and OpenGL 4.3 support. The extracted folder occupies about **80 GB**. We recommend **100 GB of free space** in addition to the ZIP. Allow extra space for large projects.

Already on **5.1.3** (package 5.1.4) or **5.1.5**? Choose **Help → Check for updates…**. Save your work and install the update when prompted.

Already running **5.1.0–5.1.2**? Choose **Help → RGB Fusion updates → Check for updates…**. Save your project, install the update and restart Fusion.

[Download RGB.Fusion.Update.exe](https://github.com/padavanr/RGB-Fusion/releases/download/v5.1.5/RGB.Fusion.Update.exe) for 5.1.5. Check the SHA-256 in the [release notes](https://github.com/padavanr/RGB-Fusion/releases/tag/v5.1.5). If Fusion is already extracted, skip to [updating your copy](#updating-an-extracted-500-installation).

For a first installation, use the ZIP option in the same window and choose **Save ZIP**. It assembles the original 68.36 GB offline archive and verifies it. To resume, choose the same path. If you have the ZIP, use it.

### Offline Windows ZIP

1. Extract the **entire archive** to a short, writable path on a local NTFS drive, such as `D:\Tools`. Use a new folder if you already have another version.
2. Open `RGB Fusion` and read `Start here.txt`. Leave the `App` folder beside `RGB Fusion.exe`.
3. Return to the update window, select the extracted folder and install 5.1.5.
4. Double-click `RGB Fusion.exe`. On first launch, Fusion checks the included model files and updates local paths for this folder. Let the check finish. All files for the included workflows are already in the archive.

RGB Fusion starts in English. To use Russian, choose **Language → Русский** and restart the app. Your choice is saved in this copy of RGB Fusion.

To move the application, close it and move the entire `RGB Fusion` folder. Start the same executable at the new location. Fusion detects the path change.

The [release notes](PUBLIC_BETA.md#components-and-use) describe the included components. The [MIT license](../LICENSE) covers original contributions. Third-party files retain their [own terms](../THIRD_PARTY_NOTICES.md). Inclusion in the ZIP does not grant permission to redistribute them separately.

### Updating an extracted 5.0.0 installation

Close Fusion, run [RGB.Fusion.Update.exe](https://github.com/padavanr/RGB-Fusion/releases/download/v5.1.5/RGB.Fusion.Update.exe) and drop the folder that contains `RGB Fusion.exe` and `App` into the window. Check the counts and select **Install 5.1.5**. The first update is manual. It needs no additional download. Backups go to `App\.setup`. If interrupted, rerun the same patch. If a file differs from a known version, preserve your edits and check the folder.

After installing 5.1.5, **Help → RGB Fusion updates → Check for updates at startup** (on by default) checks a signed manifest in the background. When a newer package is available, choose **Update now** or **Later**. Later, Esc and closing the offer postpone this package until a startup check after 24 hours. Fusion does not download the patch until you choose Update now.

Manual checking is always available via **Help → Check for updates…**. Finish processing, save your project and use **File → New Project** before installation if a project is open. Reopen Fusion afterward. Older clients use their existing updater until 5.1.5 has been installed.

When running from a Windows source checkout, the manual command only checks the published version. Update the source using Git. [Update and recovery guide](FUSION_UPDATES.md#for-users)

### First take

In the updated version, start with **Choose character** or **Open video**. Check the name on the character button and click **Run RGB Fusion**. With one performer selected, Fusion applies the motion to your character automatically when processing finishes. Opening a new clip in this session keeps the selected model and its bone mapping. Opening a saved project restores its own characters. You can also choose a character after processing.

The default is 30 fps. Travel and foot contacts are automatic. For new clips up to 15 seconds long, Fusion checks the background for a stationary camera. Longer or ambiguous shots use camera tracking. When the take is ready, click **Export FBX** and choose a file name. Single-character FBX export includes the mesh by default. **File → Export** opens the full set of options. [See the workspace](media/workspace.png).

### Startup checks

Open **Help → Check System** to inspect the runtimes. After the first check, `App\.setup\offline-status.json` records the folder, number of model files and MAMMA status. If the launcher reports a missing file or a checksum error, check the ZIP against `SHA256SUMS.txt` and extract it again to a fresh folder. Keep your existing projects.

If `mamma_verified` is `false`, see `App\.setup\offline-mamma.log` and [Synchronized cameras](#synchronized-cameras). A failed MAMMA check leaves single-camera capture available.

## Recording and travel

Keep both shoes and the floor in view. For a constant-rate clip such as 60 fps, open **More tools → Capture settings**, choose **Original FPS** and start the run from that dialog. Supported source rates go up to 120 fps. For variable-rate footage use 30 fps. For a moving camera choose **Moving / unknown**.

**Auto** estimates travel from the motion and foot contacts. For a fixed camera without zoom, try **Precision**. In **More tools → Capture settings** choose **Static** and **Precision**, enter the performer's height and mark both ends of a measured line on the floor. Keep the line on the same plane as the feet. This can improve scale. Single-camera depth still has [measurable errors](TESTS.md#single-camera-travel).

Turn off **Follow Actor** and enable **Motion Path** to inspect travel against the grid. These controls affect only the preview. Check heel lift, toe contact and pivots, especially where one leg hides the other.

### Lens calibration

Open **More tools → Capture settings → Lens** and enable **Use measured lens parameters**. Enter the focal length and optical centre X/Y in pixels of the oriented source image (not millimetres or viewport pixels). Keep **Auto** for an unknown lens or changing zoom. These values do not override moving-camera tracking.

### Review motion from two views

In the **3D Viewport** header, select **Front** in the view-direction list, then enable **Split view**. The second pane opens from **Right**; if the main view is already **Right** or **Left**, the new pane starts from **Front**. The main view keeps its selected direction. Both are perspective cameras, not orthographic projections.

Use the axis widget to select another viewing direction in either pane. Drag with the left mouse button to orbit, middle/right button to pan, and scroll to zoom independently. Double-click a pane to fit the motion in that view. The header view-direction list and **Frame All** act on the main pane. Both views share the same playback, frame, selected motion and overlay settings. Use the second pane for inspection; editing takes place in the main view and the existing editors. Selecting **Camera Preview** temporarily hides both 3D views; return to a 3D viewing direction to continue split review.

No new capture or correction runs when you turn this on, and animation/FBX data is unchanged. **Export Preview** (MP4) still records the source video next to the main 3D pane at its actual size; turn **Split view** off before exporting if you want the usual full-width 3D preview. The second pane is not included in that MP4.

## Jumps and hands

Standard jump and hand corrections run on new Fusion takes in both modes. Opening a saved project preserves the baked motion. To apply updated tracking, process the original footage again. To apply character corrections, retarget the take again and inspect it on the target mesh.

- **Jumps.** Use a fixed camera and include the floor, takeoff and landing. The estimated [jump height](TESTS.md#jump-height) can change with frame rate. Check the second foot during [landing](TESTS.md#landings).
- **Fingers.** Leave a few clear frames before a hand passes behind the body. Fusion can hold the last reliable finger pose while the wrist moves. The pose updates once the new grip is visible.
- **Contact.** Corrections depend on the target geometry. Check palm support, crossed fingers and loose sleeves in slow motion. Hands and sleeves can still intersect in the [dance test](TESTS.md#contacts-and-occlusion).

### Manual tracking of a straight handle

**Experimental** — Enable [5.1 post-processing](#experimental-post-processing) for handle profiles and automatic finger fitting. For a separately loaded prop, use [automatic grip fitting](#props). The steps below cover optional tracking of a Rod object.

1. After processing the take, click **Track Object** and choose **Rod**. Mark the grip first, then the far tip and track the object.
2. Right-click the object in the list. Enable **Fit Rod to Hand** on just one rod per performer. For multiple performers, choose the correct person under **Contact**.
3. For a uniform handle, choose **Handle diameter…**. Enter **12–70 mm** or **0** to estimate the diameter from the object's dimensions. Confirming this setting clears any variable profile.
4. For a handle that varies in thickness, right-click **Rod** and choose **Handle profile…**. Enter three diameters from **12 to 70 mm** along the object's local axis, in order from **Start (−Y)** through **Middle** to **End (+Y)**. For example, **24 / 36 / 24 mm** gives the handle a thicker middle. The diameter changes linearly between these points.

**Automatic grip.** Select the object and check both hand tracks on the timeline. Fusion marks intervals where the left hand, right hand or both hands hold the rod. When both contacts are reliable, it aligns the shaft to both palms. With mapped finger bones, Fusion adjusts the fingers of each hand independently. As a hand slides along a variable profile, Fusion uses the widest section within 55 mm on either side of the palm centre. A steep taper can leave a small gap under some fingers.

During a hand change, Fusion opens a gap between the thumb and the other fingers to let the handle pass. This requires three mapped bones per digit, a character mesh and a continuous object track. Check the start and end of the grip, especially if the object left the camera's view.

**Manual adjustment.** Drag across an empty part of a hand track to add an interval. Drag an edge to resize it or the middle to move it. **Delete** removes the selected interval. Overlap the two intervals for a shared grip. During a hand change, keep only the supporting hand active until the other returns. To restore automatic timing for one hand, right-click its track and choose **Reset This Track to Automatic**.

The profile also applies to intervals you set manually on the **Rod** tracks. If the project has manual finger curl curves in `fusion_polish.json`, Fusion keeps those poses and skips automatic grip fitting for that take.

Wait for the character to update after an edit. If needed, choose **Update character grip** from the object's menu. Check the fingers and shaft in slow motion, especially where one hand hides the other. Use **Export Object FBX…** to export the rod separately.

## Characters

In the offline build, **Choose character** offers the reconstructed RGB surface, UE5 Manny, UE5 Quinn, the UE4 Mannequin and Mixamo Xbot. The body files needed to display the RGB surface are included. See the [character terms](../assets/mannequins/NOTICE.md).

### Retargeting a saved character

Right-click a character already in the project, choose **Retarget** and select the source performer. Fusion reuses the saved rig and the captured movement. Opening a project preserves the existing animation. Retargeting again replaces the baked movement.

For the automatic corrections used in 5.1.2, enable **Help → Experimental → 5.1 post-processing** before retargeting.

Fusion uses the elbow-to-wrist direction to align the forearm. The wrist shares the forearm’s initial alignment and keeps its own captured rotation. The bind pose, hierarchy and bone lengths stay intact. Check the [bone mapping](#custom-fbx) on custom rigs and review the elbows and wrists where the hands pass close together.

### Automatic motion cleanup

**Experimental** — Enable [5.1 post-processing](#experimental-post-processing) before transferring the motion.

When retargeting the original Fusion capture to a mannequin or mapped FBX, Fusion compares elbow and wrist paths with the recording, accounting for the character's arm lengths and shoulder width. It adjusts a free arm only when both paths become more accurate and stay smooth. Wrist orientation and contact intervals are preserved.

For a new take, **Pulse** checks for wrist and body jitter. Fusion checks foot support and adds a **Pulse Auto** layer only if it measures an improvement. Existing layer stacks are preserved.

### Custom FBX

**CC4:** a compatible original FBX can be imported with **Choose character**. Keep the matching original CC Expression JSON beside it for validated native jaw/eye animation; existing saved characters keep their previous mode. Use the shape-only compatibility option in Advanced Character Import if needed.

**Choose character** supports direct FBX import of compatible UE4 Mannequin and UE5 Manny/Quinn skeletons as well as Mixamo. For unusual rigs or ambiguous bone names, use Easy Mode below and check the mapping.

Open **Mannequins → Easy Mode** for a skinned FBX with one armature. Automatic mapping recognizes common UE, Mixamo, Character Creator / iClone and Unity / Godot / VRM Humanoid bone names. These profiles match bones in the character you provide.

Check [the mapping](media/mapping.png). To correct a match, select a role, then click a bone in the hierarchy on the right. Assign all 22 body roles. The 30 finger segments are optional. Inspect the rest pose and play a few frames with bent elbows and visible hands. Select the character and export animation alone or include its mesh. For native VRM and PMX files use the character importer.

### Character Creator and iClone

Both automatic mapping and **Character Creator / iClone** recognize the middle fingers `CC_Base_L_Mid1…3` and `CC_Base_R_Mid1…3` on standard CC skeletons. If a previous project saved only 24 of 30 finger assignments, add the FBX with a fresh mapping and retarget it. The original mapping stays in the project.

Keep the texture folders next to the FBX or embed the textures. The viewport uses the Eye color or the same side's Cornea color, hides the auxiliary EyeOcclusion and TearLine layers and reads separate lash opacity maps. This simplification applies only to the preview.

### Mixamo

Select Mixamo Xbot to preview a take immediately in the offline build. For another Mixamo character, load its FBX in [Easy Mode](#custom-fbx).

## Props

**Experimental** — Enable [5.1 post-processing](#experimental-post-processing) before mapping an embedded prop or editing a grip. This setting also controls whether props appear in the preview and character FBX.

- To change the visible orientation of a separately loaded rigid prop, open **Edit grip**, enable **Rotate model only**, then drag a rotation ring (E) or enter XYZ angles. The hand pose and contact sockets stay fixed. The angle is saved with the take and carried into FBX. Use regular **Model** placement if the hands should follow the change.
- To use a prop already skinned in a character FBX, map **Prop root** and one or both **grip bones** under it during FBX import. The socket's local Y points towards the thumb. In **Props**, select **Use rig prop**. It uses the authored grip frames and bakes the motion back to the original prop bone without creating another mesh or bone. One rigid prop is supported; the root must be unconnected and the grip bones are static markers under it.


1. Select the character, open **Props** and choose **Load FBX / OBJ…**. Fusion suggests a grip from the recorded hands. Each take supports one prop. New captures skip the video search for objects.
2. Click **Play** to review. Choose **Edit grip** to change the holding hand or use both hands. **Whole clip** replaces all handoffs. **From this frame** applies until the next handoff. Map the finger bones during character import for a more accurate fit.
3. Press **E** and drag a ring around the selected hand. The red, green and blue rings rotate about local X, Y and Z. The outer ring rotates in the screen plane. Hold **Ctrl** for 15° steps or enter an exact angle in degrees.
4. Click **Apply** to save. **Cancel** leaves the take unchanged. To clear a prop, click **Remove prop** and apply the change.

### Grip controls

- **Q** selects without moving. **W** moves along an axis or in the screen plane. **F** frames the prop. Hold **Alt** and drag with the left, middle or right button to orbit, pan or zoom.
- Tap **D** to toggle hand linking or hold it during a drag to switch temporarily. With linking on, the prop moves with the holding hands. Turn it off to position one palm independently. Select **Model** to adjust mesh placement and scale. These offsets apply to the entire take.
- **Esc** cancels a drag. **Ctrl+Z** undoes a change. **Ctrl+Y** restores it.

<a id="new-projects-and-prop-release"></a>

### Releasing a prop

- Props are optional and are added after retargeting. An imported FBX or OBJ starts with a single leading hand. Add an explicit second-hand grip or a handoff only on the relevant timeline intervals. This does not change saved grip keys in older takes.
- In the grip editor for a separately added prop, go to the **first frame without a hold**, choose **Set down** or **Drop**, then **Release both hands here**. Later grip keys remain stored for undo or **Remove release**, but they no longer influence the released item. **Reduce staff wrist bend** upgrades the solve for eligible older imported staff grips without silently changing existing projects.
- At a manual release, the prop detaches on the selected frame. Locally, the last arm and finger grip correction fades back to the captured pose over about 0.2 s, without dragging the hands after the falling prop. The default **Drop** mode uses floor contact. Choose **Set down** to keep the released item in place.
- **Release from motion (experimental)** is opt-in. It uses the recent held transforms, the prop's estimated inertia and contact with the floor and simplified animated body capsules. There is no body reaction or exact skin collision. Preview and FBX use the same release path.

### Review the motion

In 5.1, Fusion accounts for both wrists when positioning a staff and uses the elbow and wrist to estimate sword tilt. It evaluates a short blade’s direction over the take. Check the grip when the hand is obscured.

Saved takes keep their original grip calculation. Reload the prop to try the new grip. **Apply** replaces previous prop settings and handoff keys. Choose **Cancel** to keep the original take.

Check **Reverse grip** on short blades. Fusion chooses one direction from the palm motion relative to the body. Hands alone cannot always reveal which way the tip points. For knives at least 10 cm long, models with known units retain their size. Fusion estimates the scale of unitless OBJ files. Reload the original model to replace a previously enlarged knife.

A bow follows the holding wrist as a rigid prop. Use a straight string modeled as geometry for shape recognition. For a staff or a long sword, check when hands come together or one lets go. If necessary, set a grip change at that frame.

With 5.1 post-processing enabled, saved takes with video tracks, string deformation or magazine animation still play. Loading a new model starts a hand-driven grip without inheriting those tracks or movements.

### Export to Maya

When exporting your character to FBX, enable **Create prop joint** to bake motion onto a separate `RGB_Prop` joint under the character root. Export the skeleton with the mesh or just the animated skeleton. Check handoffs between frames in Maya.

In both modes, Easy character FBX export uses Blender to reopen the temporary file and check hierarchy, frame rate, key timing, bone transforms and the animated prop if included. A file that fails validation does not replace the target FBX. For credits and version, see **Help → About the authors…**.

## Several performers

For one camera, set the time range and sample rate before choosing **File → Find actors in video**. Choose the performers and run Fusion. The tracking pass fixes the range and rate. Groups use automatic depth. Assign a character to each actor. You can apply one preset to different actors. The scene supports up to eight characters.

Select a character to export a single performance. **Export all characters** saves one FBX per assigned take and a shared `timing.json` in a new folder. Use the start times when assembling the files in an editor. Use individual export for facial settings.

### Synchronized cameras

Multi-camera capture uses MAMMA. Synchronized cameras with verified constant rates of 24, 25, 30, 50 and 60 fps use corrected frame selection. This does not synchronize recordings automatically. The standard MAMMA source setup builds for the detected NVIDIA GPU; RTX 30/40/50 native targets are available. The offline prebuilt modules remain CC 12.0 only: run `Setup_MAMMA.cmd` to build and verify the current device. Single-camera capture is independent of MAMMA. Real RTX 30/40 inference has not yet been hardware-verified. See [Startup checks](#startup-checks) to check MAMMA readiness.

Use at least two fixed cameras recording the same action at the same time. Keep one video per camera. An edit that cuts from one angle to another cannot provide simultaneous views.

Choose **File → Open synchronized cameras**. Load the matching calibration or select automatic estimation, then choose **Run multi-camera capture**. The shared timeline runs at 30 fps. Our [four-camera test](TESTS.md#face-groups-and-cameras) used supplied calibration. Automatic calibration still needs validation.

## Face

1. Enable **More tools → Capture settings → Capture facial expressions** for a new take. On an existing take with prepared video use **More tools → Track Face**. MediaPipe runs on the CPU and is included in the offline ZIP. **Face landmarks** controls viewport drawing.
2. If the face is small or turned, try **Sensitive Detection**. Check a relaxed, eyes-open frame before setting neutral.
3. Select a character and enable **Export face**. **ARKit / Custom rig · FBX** can use named relative blendshapes or a custom mapping. Open **Map face channels** to choose a region, channel and target. For a facial bone specify the local axis and signed amount in degrees or metres. Unmapped expressions are skipped. The character needs actual facial shapes or independent, undriven bones. Save a JSON profile for reuse.
4. **MetaHuman · Live Link Face CSV** writes a sidecar for import. There is no direct DNA or Control Rig bake. Head and eye rotation fields and the unsupported tongue channel are zero. **ARKit · TXT** includes timing and tracking status. Inspect missed frames before delivery.

A test character retained its jaw animation and facial shapes after FBX export and reimport. MetaHuman playback still needs testing in Unreal Editor.

Fusion recognizes [CC Standard 60+ and Extended 140+](https://www.reallusion.com/character-creator/list-of-standard-and-extended-expression-morphs.pdf) and legacy iClone 7 naming from the FBX morphs. The numbers refer to the character's expression library. Capture supplies up to 52 channels. A single channel can drive several morphs, such as the four areas of the lips. **Match by name** fills unassigned channels and keeps manual bindings. For rigs with separate eye or jaw bones, bind their local axes manually.


## Animation editing

**Experimental** — Enable [5.1 post-processing](#experimental-post-processing) and transfer the take to a supported character. In **Edit animation**, click a wrist or foot lock to key its state at the current frame. The contact lanes show lock and release keys separately. **S** records the pose and the selected contact state. A released wrist eases into a keyed regrip. Rotation keys use the short path across ±180° while preserving intentional full turns.

### IK Pivot correction layers

After retargeting, open **Edit animation** next to **Export FBX** in the main window, then **Advanced → IK Pivot +**. Select a wrist, foot, pelvis, or a supported rigid held prop. Set the pivot offset in local centimetres. For props you can use the origin/axis-end presets or **Pick on prop** and click the desired surface point. Right-click cancels picking.

Use **W** to move the point in world axes and **E** to rotate around it. Edits create position and rotation tracks on the selected layer; **K** keys the current track and **S** keys both. Stack separate pivot layers for different controls. Each layer has an independent weight, mute, undo and timeline. The original captured motion is unchanged. The optional foot preservation keeps other feet on their original animated paths or existing pinned contacts; an explicit pin on the edited point takes precedence. For a held prop, use its pivot instead of trying to edit its gripping wrist independently. The prop is moved as one rigid object and the grip limits excessive reach. Holding and release keys stay in Props.

Supported: standard rigid props in Follow/Video while held, wrists, feet, and pelvis. An already released object, special weapon/gear solvers and props bound to a native rig joint are not editable by this layer. When a supported held prop is edited before release, the existing solver starts the free trajectory from the new held motion. FBX contains baked motion; edit layers again in RGB Fusion, not as separate Maya layers in exported FBX.


### Fast post-capture editing: layer and influence keys

**Edit capture** opens in the simple layout. Add a layer with **+ Layer**, select a joint in the viewport, edit with W/E and press **S** to key the edited channels. Open **Advanced** for numeric XYZ, the IK-pivot setup, contact controls and neural tools. Existing profiles are not migrated and standalone animation keeps its extended layout.

Use **0%** and **100%** to add exact influence keys on this frame, or set a value and press **Key weight**. Once the layer has a weight track, changing the slider keys that frame. The purple **Weight** lane is separate from the pose tracks: drag a diamond to retime it or use **×** beside **Key weight** to remove the current weight key. Values ease between keys and hold before the first and after the last. For a local correction, use **0 → 100 → 0**. At 0% the selected layer contributes nothing: the source motion and all other layers remain. An attached generated correction follows its source's animated weight. **Mute** disables without deleting the keys. FBX contains the resulting motion, not editable Maya weights.
