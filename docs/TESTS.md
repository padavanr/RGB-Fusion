# RGB Fusion · Motion tests

[Home](../README.md) · [Windows setup](FUSION_EN.md) · [Footage credits](REFERENCES.md) · [Contact comparison](media/contacts.mp4)

The most useful places to pause are the hands as the feet leave the ground in the [burpee](media/burpee.mp4) and the second shoe as the performer settles into the [parkour landing](media/parkour.mp4). These tests measure the animated mesh, repeatability and export timing. The filmed performances have no reference joint trajectories or force measurements.

## Fusion 5.1.6

The initial isolated 5.1.6 source candidate ran 1,086 tests: 1,084 passed in the full CPU/Qt suite and the two native body-correction tests passed separately with the existing bundled native binary. No failures or errors; 712 source/test hashes unchanged during verification. Actual four original CC4 rigs were imported and exported with 1,680 body animation frames, native jaw/eyes and original corrective morphs. The 60-frame controlled two-person safety fixture rejected 24 ambiguous frames, did not switch to the bystander, and recovered all 24 genuine selected-person-alone frames; 3,346 independent single/boxed frames were bit-identical. These are controlled geometry, workflow and safety tests, not universal facial-capture accuracy. A separate local Epic MetaHuman Animator comparison was retained as research, not a released replacement backend.

The final stability integration ran 1,113 tests: 1,111 passed in the full CPU/Qt suite, and both skipped native body-correction tests passed separately with the shipped native binary. No failures or errors; all 718 code/test/tool hashes remained unchanged during the final verification.

Additional stability probes: four real standard UE FBX imports (Manny twice, Quinn and UE4) and explicit unsupported native-CC import refusal. Seven genuine 125-frame Manny export jobs covered profile switching and missing, partial and corrupted face files; body export readback matched the bake within 0.012 mm and 0.001°. A corrupt or entirely missing face does not publish an invalid sidecar. Independent Qt tests covered failure recovery and preservation of existing projects/destinations; face capture/preview tests retained measured samples and rejected corrupt archives and oversized crop requests.

## Fusion 5.1.5

The update dialog was exercised in the development Windows runtime with the actual Qt UI, in 48 combinations of Russian and English, light and dark themes, 75/100/125/200% application scaling and 100/125/200% display scaling on a virtual 1920 × 1080 display. After correcting overflow at maximum scaling, all 48 met the geometry, text, scroll and keyboard checks. Enter initially postpones; Tab can reach the actions, and the deliberately selected update action accepts Enter or Space. Esc postpones. The checks instantiate the dialog with a sample version; they do not contact GitHub or run an installer.

The isolated 5.1.5 source candidate ran 1,050 CPU/Qt tests: 1,048 passed; two required the separately shipped native Motion Correction binary. There were no failures. The cumulative signed patch was applied and verified on temporary copies of the original 5.0.0 files and the 5.1.1, 5.1.2, 5.1.3 and 5.1.4 updates. Four previous updater clients verified and launched the same patch through a loopback test; modified application files were refused. These are isolated application-module tests, not a new complete installation of the model archive.

## Fusion 5.1.3

We replayed the same 126-frame take on UE5 Manny in 5.1.0, 5.1.1 and 5.1.2. All three builds produced identical preview animation. The current version matched it with **5.1 post-processing** enabled. On Quinn, Mixamo and Character Creator, Blender also compared twelve mesh FBX exports from 5.1.2 and the current build across a turn and a burpee. Bone matrices and skinned vertex positions matched on all 1,296 exported frames.

With post-processing off, we compared rigs saved before 5.1.3 and added in the original 5.1.3. The five pairs covered Manny, Quinn, Mixamo and Character Creator on a turn, plus Character Creator during a burpee. All **1,188 frames** across the ten transfers matched their paired animation and support intervals. Blender reopened the ten FBX files. Readback differed from the baked transforms by less than **0.013 mm** and **0.003°**. This measures export fidelity. It does not measure pose accuracy against a motion-capture reference.

We applied the cumulative update twice on isolated copies of 5.0.0, the early patch and 5.1.0 through the original 5.1.3. All 402 application modules matched the source. We also checked rollback, interrupted installation, rejection of locally changed modules and English and Russian menus on Windows.

## Fusion 5.1

We replayed 1,611 frames from ten captures on UE5 Manny. The input body motion stayed the same across runs. We recalculated hand contacts, arm poses and prop motion, then exported each take. The input meshes and the grip estimates were left unedited. Maya 2022 and Blender reopened all ten FBX files. These checks cover playback and export fidelity. The recordings provide no independent 3D ground truth.

The review included two short blades, two bows, three long-handle takes and three sword takes. We checked grip changes, the forearm angle at the wrist, blade direction, fast swings and seeking through the scene in both directions. A single view can hide a blade or obscure which hand holds it. Review those frames on the target rig.

For the rifle sample we ran a separate 117-frame take at 30 fps. Both hands stayed on the model throughout the change from standing to kneeling. In a separate test where the performer put a long gun down and ran on, the prop followed an empty hand. Inspect full releases before exporting.

The Windows test run passed **911 tests**. We checked the cumulative patch on 13 isolated sets of application files from the original archive and intermediate builds. All 391 application modules matched after a second installation. Test files in the projects, character library, configuration, model, cache and runtime folders stayed intact. We tested rollback with a locked module and resumed an interrupted transaction. The GUI ran on the test PC using its available runtimes. A complete installation on a second PC remains unverified.

## Follow-up: hand release and fresh foot-support checks

These are local working-copy results, not a released build or a clean-install claim.

- **Full release, `04_Sprint_B`:** a test copy uses display frame 167 as the first free frame. The old result moved the prop about 337 mm after the last hold. The set-down variant retained a fixed world transform in both preview and joint-enabled FBX reimport. On the checked free frames both wrists and index fingers matched the no-prop pose. The mode is a manual timeline event, not new automatic recognition.
- **Held contacts on existing motion:** the CPU correction was repeated independently on copies of shore, dance and parkour. Original video, raw FlowHMR, fused prediction and placed motion hashes stayed unchanged. Contact frames with over 1 cm of solver-measured sole penetration: zero in these three runs. This is measured against each estimated support surface, not an external ground-truth measurement.
- **Fresh GPU capture, box jump:** [source clip by Tima Miroshnichenko](https://www.pexels.com/video/man-doing-jump-box-6389054/), starting 0.9 s into the video, resized to 540 × 960 at 30 fps. A locked-camera Low Memory Fusion run produced 72 frames. Recalculated Flat Ground and Multi Level separately from the same raw results. Both found a gap between the last grounded contacts and the next holds, but the Multi Level anchors before and after the jump were effectively on the same height, although the video shows a raised platform. The low calculated slip and penetration metrics do **not** make this a pass on the platform. Multi Level estimates support from the captured motion, not the height or geometry of occluding objects. Do not change global contact parameters on the strength of this single case.

- **Fresh GPU capture, walking with a moving camera:** [source clip by Midtrack](https://www.pexels.com/video/a-woman-crossing-the-street-11286982/), starting 3.2 s into the video, resized to 960 × 540 at 30 fps. A moving-camera Low Memory Fusion run produced 72 frames. Flat Ground correction reduced the 95th-percentile horizontal velocity of the estimated support material on paired contact frames from 0.05217 m/s to 0.000098 m/s. It detected no flight interval, kept the source artifacts unchanged, and generated a valid corrected preview and BVH. This is measured in the predicted rig's world space, not against independent video annotations. The Multi Level comparison retained more vertical motion on this flat clip; prefer Flat Ground for this use case.
- **Synthetic platform regression:** `tests/test_multilevel_platform.py` checks that Multi Level retains a known 32 cm second support when the reconstruction contains it, leaves flight unpinned, and does not invent a separate height if the source recovers a flat landing.

- **Manual support height follow-up:** on a copy of the captured box-jump take, assigned a demonstration height of +0.30 m to both feet over display frames 32–72. This is a user-entered target, not a measurement of the box. Existing contact intervals and all four source artifacts stayed unchanged. The solver applied the height to 76 foot-contact samples, retained the gap between takeoff and landing, and the corrected preview and BVH passed the source/artifact checks.

## Test setup

We recorded two independent GPU reconstructions for each of 11 cases from 10 videos. The parkour clip appears twice, once at each frame rate. We reused those predictions to compare retargeting changes on identical input motion.

The five targets were UE5 Manny, UE5 Quinn, UE4 Mannequin, a locally prepared Mixamo character and a custom character with long sleeves. The matrix covers **110 skeleton-only FBX files and 20,340 animation frames**. We tested the final changes to hand-to-hand contact separately on both dance runs with the custom character. We also replayed affected kick and ballet cases to compare animation keys. The totals count each case and target once per run.

| Take | Motion rate | Frames per run | What to inspect |
|---|---:|---:|---|
| [Boxing](media/boxing.mp4) | 60 fps | 420 | Wrists leaving the shot, closed hands |
| [Chui Quan](media/kicks.mp4) | 30 fps | 120 | Crossing arms and lateral travel |
| [Parkour](media/parkour.mp4) | 60 and 30 fps | 219 and 110 | Takeoff, inversion and the second foot landing |
| [Burpee](media/burpee.mp4) | 29.97 fps | 90 | Both hands supporting the body |
| [Ballet](media/ballet.mp4) | 25 fps | 150 | Distant performer turning |
| [Shuffle](media/shuffle.mp4) | 25 fps | 85 | Moving camera and first jump |
| Dance | 25 fps | 327 | Fingers crossing, sleeves against sleeves |
| Jumping jacks | 60 fps | 240 | Portrait framing |
| Hoop | 24 fps | 120 | Hip rotation with a moving camera |
| Lunge | 29.97 fps | 153 | Change of support while kneeling |

A frame number here starts at 1. Sample videos are for visual review. The rates above describe the animation, even if a preview plays in slow motion. We then replayed the stored predictions for both runs to check two motion changes. These are targeted checks after the original FBX tests.

### Side steps and foot contact

- **Chui Quan, UE5 Quinn.** Between frames 52 and 92, the tracked pelvis moved 299 pixels to the left on a 1280 × 720 reference. The character moved 34 pixels before the change and 303 pixels after it at the same scale. The solver now uses visible changes in both ankle positions to recover missed side steps in fixed-camera footage.
- **Shuffle, Mixamo Xbot.** A lost contact between short hops triggered an extra jump arc. The solver now checks the height of the pelvis and lower foot before adding lift. After the first hop the gap under the lower shoe dropped from 115 to 14 mm. Two frames later the gap was about 1 mm. The shoe still leaves the floor during the hop.

These checks measure motion in the image and the distance from the animated shoe to the virtual floor. Neither test establishes the true 3D position of a foot hidden in the recording.

## FBX round trip

Blender 4.5 imported all 110 files. We compared the imported pose at each recorded FBX key time with the baked character in Blender. Joint position differences stayed below **0.077 mm** and finger rotation differences below **0.007°**. Key timing differed by less than **0.24 microseconds**. These figures describe the transfer of an existing animation.

For fractional rates, check the timeline before comparing frame numbers. Sampling the imported animation on whole frames of a rounded-rate timeline produced differences of up to **11.2 mm**. Use the actual key times and retain the source rate.

Across 55 pairs of runs, the largest difference at a corresponding mesh vertex was **5.77 mm** on the UE4 burpee. On the custom dance rig, the peak difference between runs fell from **43.33 to 1.91 mm** after the solver started favouring a clearance path that also works with a slightly smaller wrist offset.

An earlier Maya 2022 check imported six skeleton-only files using the FBX 2020.2.3 plug-in. It covered the burpee, shuffle, ballet, jumping jacks, hoop and lunge clips, totalling 838 frames. We checked timing, 398,961 finite keys and transforms for the hips, hands, feet and toes. That check predates these contact changes. The 110-file run used Blender. Import into Unreal Editor remains unverified.

## Contacts and occlusion

### Hands against the floor

In the 90-frame burpee we measured frames 9–74 on the Mixamo character. A hand counted as supported if the heel of the palm and **all four fingertips except the thumb** were within 10 mm of the floor on the same frame. Both runs gave the same counts.

| Supported frames | Before | After |
|---|---:|---:|
| Left hand | 10 of 66 | 66 of 66 |
| Right hand | 12 of 66 | 66 of 66 |

We also evaluated the mesh at one-eighth-frame intervals across the take. The hands stayed above the floor in all 713 samples per run. At frame 40 the character's hips are lower and the elbows bend more than in the source. The far hand is partly obscured in the footage. The test only measures distance to a plane.

### Arms, fingers and clothing

We checked the deformed custom character at every key and every quarter frame. An intersection counts once per sampled pose, even when several triangle pairs cross.

| Kicks and ballet, both runs combined | Before | After |
|---|---:|---:|
| Keyed poses with an arm or hand intersection | 18 of 540 | 0 of 540 |
| Samples with an intersection, including keys | 84 of 2,148 | 0 of 2,148 |

On the same custom character, the **dance** still shows intersections. In each run 51 of 327 keyed poses showed intersections, six between hands and 45 between sleeves. Including quarter-frame samples, we counted 207 affected poses out of 1,305 per run. The fingers clear each other at frame 133. Intersections remain near frames 218 and 280, and the sleeves overlap as the performer folds their arms across the chest. The correction limits wrist displacement to preserve the gesture. Loose clothing has no cloth simulation.

On the [boxing recording](media/boxing.mp4), wraps cover the fingers. During a tracking gap Fusion can hold the last reliable finger pose while the wrist moves. A prior 420-frame check on UE4 found 327 frames with hand intersections against the head or neck before correction and zero after. This check covers those body regions only. The exact finger angles under the wraps are unknown.

## Landings

We measured the lowest point of each shoe, took the higher of the two gaps on each frame and report the largest gap during compression. The windows are frames 81–87 at 30 fps and 161–173 at 60 fps. Each cell gives the worse of the two runs, in millimetres.

| Target | 30 fps before | 30 fps after | 60 fps before | 60 fps after |
|---|---:|---:|---:|---:|
| Manny | 27.94 | 2.41 | 17.94 | 5.23 |
| Quinn | 26.63 | 2.54 | 21.36 | 5.61 |
| UE4 | 21.62 | 3.13 | 18.94 | 4.80 |
| Mixamo | 35.31 | 4.38 | 9.98 | 3.94 |
| Custom | 37.44 | 2.98 | 11.88 | 3.27 |

In Blender we also checked 4,980 positions at one-eighth-frame intervals across the 20 landing sequences. No sole penetrated the floor by more than 0.01 mm in those windows. The correction preserved the pre-landing poses, pelvis path, horizontal foot positions and foot and toe rotations. The performer's shoes partly leave the picture during the squat, so the real heel and toe positions cannot be verified throughout.

## Jump height

An earlier fixed-camera test compared the jump correction on the same ground flip. With Manny at 60 fps, the peak gap under the character during the flip rose from 7.1 to 74.5 cm. The count of frames with the mesh more than 1 cm below the floor fell from 12 to zero.

We compared projected joints with 1,711 elbow, wrist, knee and ankle detections at 1280 × 720. Median error fell from 132.3 to 97.9 pixels overall, but on the first jump it rose from 64.4 to 116.8 pixels. The two frame rates produced a difference of up to 20.7 cm in clearance during the flip. The true height of the jump is unknown. A moving camera, changing floor level or missing takeoff can invalidate the flight estimate.

## Single-camera travel

This synthetic test used a known pelvis path and a fixed camera. We used the clip during development. Precision used a height of 1.717 m and a 3 m segment on the floor. The two shorter clips cover the same first 240 frames. Each resolution had fresh FlowHMR and ExMR runs. The long take reused saved predictions. Within each row both modes shared the same model output. Measurements precede retargeting and manual edits.

| Clip at 60 fps | Floor displacement, m<br>Reference / Auto / Precision | Depth change, mm<br>Reference / Auto / Precision | Median foot drift, mm<br>Auto / Precision |
|---|---|---|---|
| 720p, 840 frames | 1.268 / 1.488 / 1.300 | +459 / +450 / +433 | 18.8 / 20.5 |
| 720p, 240 frames | 1.102 / 0.838 / 1.060 | −414 / −227 / −217 | 25.3 / 23.6 |
| 480p, 240 frames | 1.102 / 0.774 / 1.031 | −414 / −262 / −270 | 24.8 / 25.6 |

Floor displacement is the straight-line distance between the first and last pelvis positions projected onto the floor. Negative depth means movement towards the camera. Precision brought the endpoint closer to the reference in all three cases. Depth error and foot drift sometimes increased.

Foot drift is the median peak movement of a sole patch from the start of each predicted contact. Both modes used identical windows with a contact score above 0.65 for at least 120 ms. The long take had 36 heel or forefoot windows and each short take had 12. A pivot or a mistaken contact can increase the reading.

## Face, groups and cameras

These earlier checks are outside the 110-file comparison.

- **Face.** The CPU tracker detected a face on 327 of 420 boxing frames and on 233 of 240 jumping-jack frames. The latter used Sensitive Detection. The boxing CSV contained 420 rows, including frames without a direct detection. Blender reimported animated jaw rotation, translation and a relative blendshape on a test rig. MetaHuman playback in Unreal Editor remains unverified.
- **Two performers.** A composite clip tested selection and character assignment over 120 frames at 60 fps. Blender imported two synchronized FBX files. Identity tracking during real occlusions still needs testing.
- **Four cameras.** [Pose2Sim's single-person demo](https://github.com/perfanalytics/pose2sim/tree/87f252c81e4e97dd5a5433615bbc01cc3a52f74a/Pose2Sim/Demo_SinglePerson) provided four views and camera calibration. We converted that calibration for undistorted video copies. SAM 2 and SDF passed CUDA checks. MAMMA reconstructed one actor on all 50 frames at 30 fps. Across 200 projections, median silhouette intersection over union was 0.764 against the same masks used for reconstruction. A separate cap track suggested a possible one-frame offset on camera 4. Blender imported the 89-bone Manny FBX. Automatic calibration and absolute 3D accuracy remain unverified.

## Test suite

All 438 tests passed in the development installation. An earlier source-only check passed 436 and skipped two checks requiring the native Motion Correction module.

For the original 5.0 build we also installed the six base environments into a new directory on the same Windows PC, reusing verified package downloads. We ran the installer and checked that the Windows launcher started the app and its worker from that directory. A first test run exposed camera cache tests that read local model files from a development installation. The tests now create temporary model file metadata for those cache comparisons. All **438 tests passed** in the new installation without trained model files.

This installation check did not run a new video capture. A fully uncached installation on a second PC remains unverified.
