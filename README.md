# <img src="assets/rgbmocap-icon.png" width="46" alt=""> RGB Fusion

**[Download RGB Fusion for Windows](https://github.com/padavanr/RGB-Fusion/releases/download/v5.0.0/RGB.Fusion.Download.exe)** · 68.36 GB offline ZIP · [Release files and checksums](https://github.com/padavanr/RGB-Fusion/releases/tag/v5.0.0)

[Windows guide](docs/FUSION_EN.md#first-launch) · [Motion samples](#motion-samples) · [Characters](docs/FUSION_EN.md#characters) · [Test results](docs/TESTS.md) · [Release notes](docs/PUBLIC_BETA.md) · [Author and support](#author-and-support)

Turn a video into an animated character. Review the take on a floor grid, adjust how the hands and feet make contact, then export an FBX. Processing runs locally on Windows with an NVIDIA GPU.

![The same dance on Manny, the reconstructed performer and Quinn in RGB Fusion](docs/media/workspace.png)

## First take

Open **RGB.Fusion.Download.exe** and choose **Save ZIP**. It assembles the GitHub release files into one **RGB Fusion.zip** and checks its SHA-256. To resume, choose the same location and file name. GitHub’s **Code → Download ZIP** gives you the source code only.

Use Windows x64 with an NVIDIA GPU, a current driver and OpenGL 4.3. The archive includes the [models and runtimes for this build](docs/PUBLIC_BETA.md#components-and-use). Capture, face tracking, character preview and FBX export run offline from the same folder. No extra software or accounts are required.

1. Extract the entire ZIP to a short, writable path on a local NTFS drive. The extracted files take about **80 GB**. We recommend **100 GB of free space** in addition to the ZIP.
2. Open **RGB Fusion\RGB Fusion.exe**. Keep `Start here.txt` and `App` beside it. On first launch, Fusion checks the models and updates local paths automatically.
3. Click **Open video**, then **Run RGB Fusion**. The default is **30 fps** with automatic travel and foot contact correction.
4. Click **Export FBX** and choose where to save. To use a different rig, select **Choose character** before export.

For 60 fps footage or face tracking, open **More tools → Capture settings**. For additional export formats and options, use **File → Export**.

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

## Hands and landings

[![Hand and foot contact on Xbot and Manny, before and after correction](docs/media/contacts.webp)](docs/media/contacts.mp4)

[Watch in 1080p · 60 fps](docs/media/contacts.mp4) · [Palm support](docs/TESTS.md#contacts-and-occlusion) · [Landing measurements](docs/TESTS.md#landings)

On frame 56 of the burpee, the base of Xbot’s right palm was 208 mm above the floor. After correction the gap was 4.2 mm. The comparison also shows Manny landing at 30 and 60 fps. Each pair uses the same input motion.

## Working with a take

- **Characters** — The offline build includes Manny, Quinn, the UE4 Mannequin and Mixamo Xbot. Preview the reconstructed RGB surface or [map a custom skeleton](docs/FUSION_EN.md#custom-fbx). Check the automatic bone matches and assign missing joints by hand.
- **Travel** — Turn off **Follow Actor** to inspect the path. For a fixed camera, [Precision mode](docs/FUSION_EN.md#recording-and-travel) uses the performer’s height and a measured floor segment.
- <a id="unreal-engine-metahuman-live-streaming"></a>**Face** — [Transfer facial motion](docs/FUSION_EN.md#face) to compatible blendshapes or facial bones. Export a Live Link Face CSV for a MetaHuman workflow.
- **Several performers** — [Assign characters](docs/FUSION_EN.md#several-performers) to separate tracks and export one or all of them.
- **Several cameras** — [MAMMA](docs/FUSION_EN.md#synchronized-cameras) combines synchronized views. Its bundled GPU modules target NVIDIA compute capability 12.0. On other GPU architectures, this package supports single-camera capture. [Four-camera test](docs/TESTS.md#face-groups-and-cameras)

## Known limitations

Wrapped or hidden fingers can open during a punch. Hands may still intersect a custom mesh. Check fast landings, jump height and travel in depth before using the take. The [FBX round trip](docs/TESTS.md#fbx-round-trip) checks how closely a pose survives export and reimport. Compare the motion with the recording to judge the capture itself.

## Author and support

I’m **Igor Rykov**, a 3D animator and the creator of RGB Fusion. I built it on top of [RGB MoCap](https://github.com/toyxyz/toyxyz_RGBMocap). I wanted to see how a take looks on my character while I work on the details, from the moment a heel touches down to the way a hand takes weight.

Questions or feedback? Email me at [padavanr@gmail.com](mailto:padavanr@gmail.com).

If RGB Fusion has saved you time on a shot, you can leave a tip on Boosty. Thanks for supporting my work.

[![Support Igor Rykov on Boosty](assets/support-boosty.svg)](https://boosty.to/3danimator)

## License and credits

The [MIT license](LICENSE) covers original contributions. [ExMR](third_party/ExMR/LICENSE) is limited to educational, research and nonprofit use. Other software, model files, characters and recordings carry [separate terms](THIRD_PARTY_NOTICES.md). Inclusion in the offline ZIP does not grant permission to redistribute individual components.

RGB Fusion opens in English by default. To switch to Russian, choose **Language → Русский** and restart the app. [Russian guide](docs/FUSION_RU.md)
