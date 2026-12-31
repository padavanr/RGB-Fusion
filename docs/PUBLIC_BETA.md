# RGB Fusion

Windows x64 · NVIDIA GPU with a current driver · OpenGL 4.3

RGB Fusion takes a video through capture, character preview and FBX export on one PC. The default capture combines FlowHMR and ExMR at 30 fps. Use Original FPS for constant-rate recordings such as 60 fps.

<a id="downloads"></a>

## Windows package

**[Install RGB Fusion 5.1.7](https://github.com/padavanr/RGB-Fusion/releases/download/v5.1.7/RGB.Fusion.Update.exe)** · [Release notes and checksums](https://github.com/padavanr/RGB-Fusion/releases/tag/v5.1.7) · [Update guide](FUSION_UPDATES.md#for-users)

If you already extracted 5.0.0, use the update above. The archive and standalone download tool below are the original **5.0.0 base**. New users can download the same base from the update window. After extraction, apply 5.1.7 to that folder.

### Original offline archive

**[Download the 5.0.0 base archive](https://github.com/padavanr/RGB-Fusion/releases/download/v5.0.0/RGB.Fusion.Download.exe)** · [All release files](https://github.com/padavanr/RGB-Fusion/releases/tag/v5.0.0)

Choose **Save ZIP** and pick a local folder. The download can be paused and resumed by choosing the same path. The download tool checks the finished archive automatically. You only need the tool to get the ZIP. RGB Fusion itself runs offline.

| File | Contents |
|---|---|
| [`RGB.Fusion.Download.exe`](https://github.com/padavanr/RGB-Fusion/releases/download/v5.0.0/RGB.Fusion.Download.exe) | Windows download tool. Saves one ZIP and verifies it. |
| `RGB Fusion.zip` | Ready-to-run Windows build with local runtimes, model files and character presets. |
| [`SHA256SUMS.txt`](https://github.com/padavanr/RGB-Fusion/releases/download/v5.0.0/SHA256SUMS.txt) | SHA-256 checksums for the ZIP, download tool and individual parts. |

Both Windows executables are unsigned. The [download tool source](../installer/FusionDownload.cs) is included in this repository.

For a manual download, take all 35 numbered files from the same release and join them in binary order from **.001** through **.035**. The result should be **68,362,342,373 bytes**. Verify the SHA-256 before extraction. GitHub’s source archives contain the code only.

Use a short, writable path on a local NTFS drive. The offline build takes about **80 GB** after extraction. We recommend **100 GB of free space** in addition to the ZIP. Keep earlier installations in separate folders.

Open `RGB Fusion\RGB Fusion.exe` next to `Start here.txt` and `App`. The first launch checks the models and adjusts paths for the extracted folder. This check runs offline.

[First launch](FUSION_EN.md#first-launch) · [Russian guide](FUSION_RU.md)

## What to try

- Switch the same take between UE5 Manny, UE5 Quinn, the UE4 Mannequin and Mixamo Xbot. Load a custom FBX and check the bone assignments.
- Follow the path on the grid, compare the supporting foot during a turn and review a landing frame by frame. Try the [hand and foot comparison](media/contacts.mp4).
- Export one character or a set of synchronized character tracks. Try face tracking with your own blendshapes or facial bones.
- Try [synchronized views](FUSION_EN.md#synchronized-cameras) on a compatible GPU. The four-view test used supplied camera calibration.

## Known issues

The offline package ships MAMMA binaries for CC 12.0. For compatible NVIDIA architectures, use the standard `Setup_MAMMA.cmd` source setup, which builds and verifies the current device. Single-camera capture is independent of MAMMA. Check `App\.setup\offline-status.json` for `mamma_verified` and `App\.setup\offline-mamma.log` for the GPU check.

Hands can open when gloves or wraps obscure the fingers. Hand and sleeve intersections remain on a custom character. Single-camera depth and jump height can drift, especially with moving footage. Check the timeline when importing a fractional-rate FBX.

The [test report](TESTS.md) separates capture tests, mesh measurements and FBX import checks. The samples use earlier GPU captures with updated character solves. The final contact changes received targeted retests. Unreal Editor playback and the offline build on a second PC still need verification.

## Components and use

The Windows ZIP includes the following components for offline use.

- **Body and hands** — FlowHMR, ExMR, GVHMR, GEM-X, SAM 3D Body, SMPL+H, MANO and SMPL-X.
- **Cameras and tracking** — MAMMA, VGGT-Omega, GeoCalib, SAM 3.1, MoSE3 and MediaPipe.
- **Character presets** — UE5 Manny, UE5 Quinn, the UE4 Mannequin and Mixamo Xbot.

The [MIT license](../LICENSE) covers original contributions. Third-party terms still apply to bundled components. [ExMR](../third_party/ExMR/LICENSE) is limited to educational, research and nonprofit use. Inclusion in this build does not grant permission to distribute components separately. See [component terms](../THIRD_PARTY_NOTICES.md), [character notices](../assets/mannequins/NOTICE.md) and [footage credits](REFERENCES.md).

For a reproducible report, include the Windows version, GPU and driver, source frame rate, camera mode, character and affected frame range. Remove local paths and personal material before sharing logs.
