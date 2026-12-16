# RGB Fusion

Windows x64 · NVIDIA GPU with a current driver · OpenGL 4.3

RGB Fusion takes a video through capture, character preview and FBX export on one PC. The default capture combines FlowHMR and ExMR at 30 fps. Use Original FPS for constant-rate recordings such as 60 fps.

<a id="downloads"></a>

## Windows package

| File | Contents |
|---|---|
| `RGB Fusion.zip` | Ready-to-run Windows build with local runtimes, model files and character presets. |
| `SHA256SUMS.txt` | SHA-256 checksum for the Windows ZIP. |

The Windows launcher is unsigned. An optional SHA-256 checksum is provided for file verification.

Use a short, writable path on a local NTFS drive. The offline build takes about **80 GB** after extraction. We recommend **100 GB of free space** in addition to the ZIP. Keep earlier installations in separate folders.

Open `RGB Fusion\RGB Fusion.exe` next to `Start here.txt` and `App`. The first launch checks the models and adjusts paths for the extracted folder. This check runs offline.

[First launch](FUSION_EN.md#first-launch) · [Russian guide](FUSION_RU.md)

## What to try

- Switch the same take between UE5 Manny, UE5 Quinn, the UE4 Mannequin and Mixamo Xbot. Load a custom FBX and check the bone assignments.
- Follow the path on the grid, compare the supporting foot during a turn and review a landing frame by frame. Try the [hand and foot comparison](media/contacts.mp4).
- Export one character or a set of synchronized character tracks. Try face tracking with your own blendshapes or facial bones.
- Try [synchronized views](FUSION_EN.md#synchronized-cameras) on a compatible GPU. The four-view test used supplied camera calibration.

## Known issues

MAMMA ships with native modules for NVIDIA compute capability **12.0**. On other GPU architectures, this package supports single-camera capture. Check `App\.setup\offline-status.json` for `mamma_verified` and `App\.setup\offline-mamma.log` for the GPU check.

Hands can open when gloves or wraps obscure the fingers. Hand and sleeve intersections remain on a custom character. Single-camera depth and jump height can drift, especially with moving footage. Check the timeline when importing a fractional-rate FBX.

The [test report](TESTS.md) separates capture tests, mesh measurements and FBX import checks. The samples use earlier GPU captures with updated character solves. The final contact changes received targeted retests. Unreal Editor playback and the offline build on a second PC still need verification.

## Components and use

The Windows ZIP includes the following components for offline use.

- **Body and hands** — FlowHMR, ExMR, GVHMR, GEM-X, SAM 3D Body, SMPL+H, MANO and SMPL-X.
- **Cameras and tracking** — MAMMA, VGGT-Omega, GeoCalib, SAM 3.1, MoSE3 and MediaPipe.
- **Character presets** — UE5 Manny, UE5 Quinn, the UE4 Mannequin and Mixamo Xbot.

The [MIT license](../LICENSE) covers original contributions. Third-party terms still apply to bundled components. [ExMR](../third_party/ExMR/LICENSE) is limited to educational, research and nonprofit use. Inclusion in this build does not grant permission to distribute components separately. See [component terms](../THIRD_PARTY_NOTICES.md), [character notices](../assets/mannequins/NOTICE.md) and [footage credits](REFERENCES.md).

For a reproducible report, include the Windows version, GPU and driver, source frame rate, camera mode, character and affected frame range. Remove local paths and personal material before sharing logs.
