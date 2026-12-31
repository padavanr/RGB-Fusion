# <img src="assets/rgbmocap-icon.png" width="46" alt=""> RGB Fusion

**Turn a video into character animation.** Choose a rig, capture the performance, review the motion on a floor grid and export an FBX. Processing runs locally on Windows with an NVIDIA GPU.

**[Download the Windows updater · 5.1.7](https://github.com/padavanr/RGB-Fusion/releases/download/v5.1.7/RGB.Fusion.Update.exe)** · [Release notes and SHA-256](https://github.com/padavanr/RGB-Fusion/releases/tag/v5.1.7) · [English guide](docs/FUSION_EN.md) · [Русский](docs/FUSION_RU.md)

[Install or update](#install-or-update) · [First take](#first-take) · [What’s new](#whats-new-in-517) · [⚠️ Experimental](#experimental) · [Props](#props-in-motion) · [Motion samples](#motion-samples) · [Tests](docs/TESTS.md) · [Support](#author-and-support)

## What's new in 5.1.7

- **NVIDIA compatibility** — bounded-memory full-skeleton paths for ExMR and FlowHMR/HandFlow. The current RTX 30/40/50 source setup includes MAMMA native build targets; existing offline prebuilt MAMMA remains CC 12.0 only. Hardware testing of older cards is still pending.
- **Capture and stability** — select an existing SAM 3.1 actor track in GEM-X, preserve source timing and hands, improve project validation and knee handling. The normal CUDA capture retains the full 52-joint skeleton and 30 articulated finger joints.
- **Diagnostics** — isolated DirectML probing and an optional body-only CPU Lite tool are separate from normal GPU capture. Neither constitutes full AMD/Intel GPU support.

[Full release notes · English / Русский](docs/RELEASE_5_1_7.md) · [Update guide](docs/FUSION_UPDATES.md#for-users)

## What's new in 5.1.6

- **Character Creator (CC4)** — Import a compatible FBX with one click. When a matching, validated original expression sidecar is available, Fusion preserves the original corrective shapes and animates the actual jaw and eye bones. Otherwise it keeps the compatible shape-only mode. Existing projects are not automatically converted.
- **Face tracking** — Improved handling of short clips and blinks. Keep the face neutral before the first reliable sample and avoid switching to another person in clearly ambiguous unselected footage. Calibrate only the mouth or eyelids if needed, without resetting unrelated expressions.
- **FBX retargeting** — Keep the static bind pose separate from the first animated frame, including crouched starts. Corrected the Native77 root-height reference and stock UE5 FBX static defaults.
- **Stability** — Face previews no longer borrow a future expression before tracking starts. Damaged captures and oversized face crops fail safely; missing face data no longer fails an otherwise successful character FBX export. Improved project reopening, cache recovery, export destination handling and recovery of UI controls after worker errors.

[Full release notes · English / Русский](docs/RELEASE_5_1_6.md) · [Update guide](docs/FUSION_UPDATES.md#for-users)

## What's new in 5.1.5

**Open video → Choose character → Run RGB Fusion → Export FBX**

- **Lens calibration** — In **More tools → Capture settings → Lens**, use the measured focal length and optical centre in pixels. **Auto** stays on by default.
- **Unreal FBX** — Directly import compatible UE4 Mannequin, UE5 Manny and Quinn skeletons, including custom character meshes. Use Easy Mode to review or map non-standard skeletons.
- **Split view** — Review the same take from the front and side with synchronized playback and independent view cameras. The viewport also reuses more render data.
- **MAMMA** — Corrected frame selection for verified constant-rate recordings at 24, 25, 30, 50 and 60 fps. The cameras must still be synchronized.
- **Project safety** — Check support height boundaries before applying a correction and reject invalid or incomplete saved takes before replacing the current workspace.
- **Update prompt** — After installing 5.1.5, startup checks look for a signed update manifest in the background. Choose **Update now** or **Later**. No installer is downloaded or run without your choice.

[Full release notes · English / Русский](docs/RELEASE_5_1_5.md) · [Update guide](docs/FUSION_UPDATES.md#for-users)

## What's new in 5.1.3

**Open video → Choose character → Run RGB Fusion → Export FBX**

The standard workflow opens by default. **Support height** is available in **Multi Level**. Turn on ⚠️ **Help → Experimental → 5.1 post-processing** for [props, animation layers and extra cleanup](#experimental).

Forearms and wrists use the same alignment as in 5.1.2. To [retarget a take](docs/FUSION_EN.md#retargeting-a-saved-character), select a character you already added. You can reuse the saved rig without importing the FBX again. Fusion preserves the bind pose and bone lengths.

[Full 5.1.3 notes](docs/RELEASE_5_1_3.md)

**⚠️ Experimental · Hand grips** &nbsp; Watch how the fingers adapt to a sword and a rifle.

[![Fingers close around a sword grip and a rifle handguard in RGB Fusion](docs/media/grip.webp)](https://cdn.jsdelivr.net/gh/padavanr/RGB-Fusion@715601b4ff9fa1dc7dd1fca5aa50e57ca1521650/docs/media/grip-en.mp4)

[Watch the full grip demo in English · 24 s · 1080p](https://cdn.jsdelivr.net/gh/padavanr/RGB-Fusion@715601b4ff9fa1dc7dd1fca5aa50e57ca1521650/docs/media/grip-en.mp4) · [Download MP4](https://raw.githubusercontent.com/padavanr/RGB-Fusion/715601b4ff9fa1dc7dd1fca5aa50e57ca1521650/docs/media/grip-en.mp4)

## Install or update

| Starting point | Steps for the current release |
|---|---|
| **5.1.3–5.1.5** (including package 5.1.4) | Choose **Help → Check for updates…**, save your work and reopen Fusion after installation. |
| **First installation** | Run [RGB.Fusion.Update.exe](https://github.com/padavanr/RGB-Fusion/releases/download/v5.1.7/RGB.Fusion.Update.exe) and choose the [base ZIP](docs/PUBLIC_BETA.md#downloads). The downloader assembles and verifies the **68.36 GB** offline package. Choose the same path to resume. Extract it to a new, short path on a local NTFS drive. Select the extracted folder in the updater and click **Install 5.1.7**. |
| **5.0.0** | Close Fusion. Run the updater and drop the folder containing `RGB Fusion.exe` and `App` into its window. Click **Install 5.1.7**. You can reuse the extracted installation. |
| **5.1.0–5.1.2** | Open **Help → RGB Fusion updates → Check for updates…**. Save your work, install the patch and restart Fusion. Your models, projects and settings stay in place. |

The two-button update prompt is available after installing 5.1.5. Earlier versions use their existing updater. In 5.1.5, **Later** postpones the offer for this package until a startup check after 24 hours. Save your work and leave the workspace empty before installing.

Use **Windows x64**, a current NVIDIA driver and OpenGL 4.3. Allow **100 GB of free space** in addition to the ZIP. GitHub’s **Code → Download ZIP** contains only the source files.

## First take

1. Open `RGB Fusion.exe`. Leave `Start here.txt` and `App` beside it.
2. Click **Open video**. Use **Choose character** to select a [built-in or custom rig](docs/FUSION_EN.md#characters).
3. Click **Run RGB Fusion**. The default is **30 fps** with automatic travel and foot contact correction.
4. Play the take. Click **Export FBX** and choose where to save.

For original frame rates or face capture, open **More tools → Capture settings**. [Windows guide](docs/FUSION_EN.md#first-launch) · [Update preferences](docs/FUSION_UPDATES.md#for-users)

![The same dance on Manny, the reconstructed performer and Quinn in RGB Fusion](docs/media/workspace.png)

<a id="experimental"></a>

## ⚠️ Experimental

Enable ⚠️ **Help → Experimental → 5.1 post-processing** to use the tools below. The checkbox starts **off**. Fusion remembers your choice for this installation. Capture, character transfer, support height, face mapping and FBX checks work in both modes.

> [!NOTE]
> **Opening a 5.1 project?** Turn on post-processing to see saved layers and props in the preview and include them in character FBX exports. Turning it off keeps the files. To replace corrections already baked into a take, right-click the character and choose **Retarget** again.

| ⚠️ Experimental tools | What they do |
|---|---|
| [Adaptive arms and Pulse Auto](docs/FUSION_EN.md#automatic-motion-cleanup) | For automatic cleanup as in 5.1.2, enable post-processing before retargeting. Adjust free elbows and wrists for the character’s proportions and refine hand and knee motion on compatible Character Creator rigs. Pulse checks jitter and foot support before adding a cleanup layer to a new take. |
| [Props and grips](#props-in-motion) | Fit an FBX or OBJ to the recorded hands, map an embedded prop, adjust fingers to a [Rod handle](docs/FUSION_EN.md#manual-tracking-of-a-straight-handle) and key handoffs. Release a prop in place or simulate a drop or throw. |
| [IK layers and keys](docs/FUSION_EN.md#ik-pivot-correction-layers) | Adjust a pose around a pivot, animate the layer’s influence, key wrist and foot contacts and control the transition between poses. |

## What's new in 5.1.2

**⚠️ Experimental** · [Full 5.1.2 notes](docs/RELEASE_5_1_2.md)

- **Contact keys** — Click a wrist or foot lock to record its state from that frame. Press **S** to key the pose and the selected contact state. The contact lanes show locked and released keys separately.
- **Two-handed props** — Release either hand while the other hand keeps the prop in place. The free fingers ease back to the captured motion, and the wrist eases into a keyed regrip.
- **Keyframe interpolation** — Rotations take the short path across ±180°. Deliberate full turns stay intact. These fixes work without enabling Neural Transition.

## What's new in 5.1.1

**Standard tools**

- **New project** — Use **File → New Project** or press **Ctrl+N** to start a fresh take without restarting Fusion.
- **Support height** — Set the height of a step or platform for selected foot contacts in **Multi Level**.
- **Character Creator** — Improved eye and mouth morph mapping on compatible rigs.

**⚠️ Experimental tools**

- **Prop release** — Rotate the model independently or map grip bones in the character rig. Use **Release both hands here** on the first frame without a grip. **Release from motion** estimates the flight path.
- **Animation layers** — Open **Edit animation**, add an IK layer, move its pivot and press **S** to set a key. Set the weight to **0%** to see the take without that layer. Undo with **Ctrl+Z**.

[Full 5.1.1 notes](docs/RELEASE_5_1_1.md)

## Props in motion

**⚠️ Experimental** · Watch the support hand as the performer drops to one knee. In **Props**, set the moment a second hand joins the grip or leaves it. Fusion uses the recorded hands to place your FBX or OBJ. Try another model on the same take and export the character and prop together in one FBX.

| Two-handed grip | Bow tilt |
|:---:|:---:|
| [![Recording beside a two-handed grip on Manny](docs/media/rifle.webp)](docs/media/rifle.mp4) | [![Recurve bow in the recording and on Manny](docs/media/recurve-bow.webp)](docs/media/recurve-bow.mp4) |
| [Rifle · 1080p](docs/media/rifle.mp4) | [Recurve bow · 1080p](docs/media/recurve-bow.mp4) |

[![A two-handed sword strike in the recording and on UE5 Manny](docs/media/sword.webp)](docs/media/sword.mp4)

[Sword · 1080p · 30 fps](docs/media/sword.mp4)

In all three clips, Fusion keeps the recording and the character in sync. The Fusion camera stays fixed throughout the shot. The prop models were used as supplied, with no manual grip adjustments.

Press **E** and drag a ring to turn the prop around the hand. **Ctrl** snaps the angle in 15° steps. For Maya, enable **Create prop joint** to carry the movement into the FBX on a separate `RGB_Prop` joint.

[Grip and handoff controls](docs/FUSION_EN.md#props) · [Recordings and credits](docs/REFERENCES.md#props-in-motion) · [FBX checks](docs/TESTS.md#fusion-51)

<sub>The appearance of U.S. Department of War (DoW) visual information does not imply or constitute DoW endorsement.</sub>

## Motion samples

The left column shows the recording. Open a character preview for the full 1080p take. The virtual camera stays fixed so you can follow the performer across the grid. Each pair of previews plays at about 12 fps. Your browser may start the two clips at different times.

| Recording | RGB Fusion · 1080p |
|:---:|:---:|
| [![Ground flip](docs/media/parkour-source.gif)](docs/REFERENCES.md) | [![Ground flip on Manny](docs/media/parkour.gif)](docs/media/parkour.mp4) |
| Ground flip · takeoff and landing | [UE5 Manny · 60 fps](docs/media/parkour.mp4) |
| [![Chui Quan](docs/media/kicks-source.gif)](docs/REFERENCES.md) | [![Chui Quan on Quinn](docs/media/kicks.gif)](docs/media/kicks.mp4) |
| Chui Quan · kicks and recovery | [UE5 Quinn · 30 fps](docs/media/kicks.mp4) |
| [![Burpee](docs/media/burpee-source.gif)](docs/REFERENCES.md) | [![Burpee on Xbot](docs/media/burpee.gif)](docs/media/burpee.mp4) |
| Burpee · palm support | [Mixamo Xbot · 29.97 fps](docs/media/burpee.mp4) |
| [![Boxing recording, first seven seconds](docs/media/boxing-source.gif)](https://github.com/iv4n-ga6l/BoxingWithML/blob/main/video.mp4) | [![Boxing on the UE4 Mannequin](docs/media/boxing.gif)](docs/media/boxing.mp4) |
| Boxing · wrapped hands | [UE4 Mannequin · 60 fps](docs/media/boxing.mp4) |
| [![Ballet](docs/media/ballet-source.gif)](docs/REFERENCES.md) | [![Ballet on Quinn](docs/media/ballet.gif)](docs/media/ballet.mp4) |
| Ballet · turns in a wide shot | [UE5 Quinn · 25 fps](docs/media/ballet.mp4) |
| [![Handheld shuffle](docs/media/shuffle-source.gif)](docs/REFERENCES.md) | [![Shuffle on Xbot](docs/media/shuffle.gif)](docs/media/shuffle.mp4) |
| Shuffle · handheld camera | [Mixamo Xbot · 25 fps](docs/media/shuffle.mp4) |

[Original recordings, timecodes and licenses](docs/REFERENCES.md) · [Test setup](docs/TESTS.md#test-setup)

## Working with a take

- **Characters** — The offline build includes Manny, Quinn, the UE4 Mannequin and Mixamo Xbot. Preview the reconstructed RGB surface or [map a custom skeleton](docs/FUSION_EN.md#custom-fbx). Check the automatic bone matches and assign missing joints by hand.
- **Support height** — Mark the frames where a foot rests on a raised surface. In **Multi Level**, set the height for that contact and click **Apply Correction**.
- **⚠️ Experimental · Motion cleanup** — Fusion checks elbow and wrist movement against the recording and accounts for the proportions of your rig. [Pulse Auto](docs/FUSION_EN.md#automatic-motion-cleanup) checks foot support and adds smoothing when it measures an improvement.
- **Travel** — Turn off **Follow Actor** to inspect the path. For a fixed camera, [Precision mode](docs/FUSION_EN.md#recording-and-travel) uses the performer’s height and a measured floor segment.
- <a id="unreal-engine-metahuman-live-streaming"></a>**Face** — [Transfer facial motion](docs/FUSION_EN.md#face) to compatible blendshapes or facial bones. Export a Live Link Face CSV for a MetaHuman workflow.
- **Several performers** — [Assign characters](docs/FUSION_EN.md#several-performers) to separate tracks and export one or all of them.
- **Several cameras** — [MAMMA](docs/FUSION_EN.md#synchronized-cameras) combines synchronized views. The standard MAMMA source installer builds and verifies the native modules for the detected NVIDIA GPU (including RTX 30/40/50 targets); the bundled offline binaries remain CC 12.0 only. Other NVIDIA cards require compatible CUDA/PyTorch and sufficient memory. [GPU setup](docs/MAMMA.md#nvidia-rtx-304050-compatibility). [Four-camera test](docs/TESTS.md#face-groups-and-cameras)

## Known limitations

- **Capture** — Wrapped or hidden fingers can open during a punch. Hands may intersect a custom mesh. Check fast landings, jump height and travel in depth against the recording.
- **⚠️ Experimental · Props** — Each take supports one prop. Check the direction of a hidden blade and the timing of fast grip changes. When the performer puts a prop down, mark the release frame so it stops following the hand.
- **Export** — The [FBX round trip](docs/TESTS.md#fbx-round-trip) checks how closely a pose survives export and reimport. Compare the motion with the recording to judge the capture itself.

## Author and support

I’m **Igor Rykov**, a 3D animator and the creator of RGB Fusion. I built it on top of [RGB MoCap](https://github.com/toyxyz/toyxyz_RGBMocap). I wanted to see how a take looks on my character while I work on the details, from the moment a heel touches down to the way a hand takes weight.

Questions or feedback? Email me at [padavanr@gmail.com](mailto:padavanr@gmail.com).

If RGB Fusion has saved you time on a shot, you can leave a tip on Boosty. Thanks for supporting my work.

[![Support Igor Rykov on Boosty](assets/support-boosty.svg)](https://boosty.to/3danimator)

## License and credits

The [MIT license](LICENSE) covers original contributions. [ExMR](third_party/ExMR/LICENSE) is limited to educational, research and nonprofit use. Other software, model files, characters and recordings carry [separate terms](THIRD_PARTY_NOTICES.md). Inclusion in the offline ZIP does not grant permission to redistribute individual components.

RGB Fusion opens in English by default. To switch to Russian, choose **Language → Русский** and restart the app. [Russian guide](docs/FUSION_RU.md)
