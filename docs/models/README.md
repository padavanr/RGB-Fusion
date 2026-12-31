# AI model guides

**RGB Fusion** runs FlowHMR and ExMR together for a video. Open a recording and choose **Run RGB Fusion**. The Windows ZIP includes the [models for this release](../PUBLIC_BETA.md#components-and-use). See the [Windows guide](../FUSION_EN.md) for recording, characters and export.

Use **File → Open synchronized cameras** for MAMMA. The standard MAMMA source setup builds for the detected NVIDIA GPU; the offline prebuilt binaries remain CC 12.0 only. See [GPU setup](../MAMMA.md#nvidia-rtx-304050-compatibility). See [Synchronized cameras](../FUSION_EN.md#synchronized-cameras) for recording requirements and hardware limits.

The reference table also describes upstream and command-line workflows. Some of these options are available only in other builds.

| Model | Input and body | Fingers | Detailed guide |
| --- | --- | --- | --- |
| ExMR | One video; SMPL-X | Included | [ExMR](EXMR.md) |
| FlowHMR | One video; SMPL-H | Included | [FlowHMR](FLOWHMR.md) |
| GVHMR | One video; SMPL-X | Optional HandFlow | [GVHMR](GVHMR.md) |
| MAMMA | Two or more synchronized fixed-camera videos; SMPL-X | Included | [MAMMA](../MAMMA.md) |
| PromptHMR | One video; fixed or optional moving camera; jointly reconstructed people; SMPL-X | Not generated | [PromptHMR](PROMPTHMR.md) |
| GEM-X | One fixed-camera video; one primary person; SOMA Native77 | Included | [GEM-X](GEMX.md) |
| ViDiHand2 (experimental) | One first-person video with hands, camera-driven head and optional arm IK | Included | [ViDiHand2](../FIRST_PERSON_ARMS.md) |

One-video input does not mean one-person output. ExMR, FlowHMR and GVHMR can
process checked people independently after **Find person**. Without discovery,
automatic tracking selects one person and may switch identity during overlap.
On Windows, **Find person** also offers [optional SAM 3.1 tracking](SAM31.md)
with text prompts and click selection for those three models. SAM 3.1 uses
more VRAM than the Default tracker. See [measured VRAM](SAM31.md#vram-use).
[Adjust Camera](../USER_GUIDE.md#adjust-the-camera-and-motion-together) can move the
camera and all reconstructed people together in these three models.
MAMMA detects and matches people across views during reconstruction; its
**Find person** button is hidden.
PromptHMR also tracks people during reconstruction. It defaults to two people
and Interaction Prompt on. Its camera list offers optional
[GeoCalib gravity](PROMPTHMR.md#geocalib-gravity-options), and
[FastCam World Correction](PROMPTHMR.md#optional-fastcam-world-correction)
can refine the shared world trajectories after reconstruction.
For manual MAMMA cameras, see the [calibration format and JSON example](../MAMMA.md#manual-cameras).
Automatic MAMMA cameras combine VGGT-Omega placement with GeoCalib background
vertical direction before 3D fitting; both checkpoints appear in its Model Manager.
FlowHMR moving-camera estimation and automatic MAMMA calibration enable
**VGGT-Ω OPT** by default. Both workflows can combine OPT with Low Memory.
[Camera VRAM comparison](../PERFORMANCE.md#vggt-camera-memory-with-opt)
GeoCalib reuses the base Flow support overlay rather than MAMMA's separate runtime.
For real-time tracking, use [RGB MoCap Live](https://github.com/toyxyz/rgbmocap_live).

In this project's subjective tests, ExMR was generally fast with good quality;
FlowHMR was slower with the best overall quality; GVHMR was less consistent
overall but sometimes better for unusual poses such as backflips. These are
not benchmark rankings. PromptHMR could improve relative placement and
interactions for multiple people in one video, but its overall motion quality
was lower than ExMR in our subjective tests, and it has no finger tracking.
GEM-X processed clips quickly, with relatively low overall motion quality in those tests.
MAMMA uses synchronized views in a separate multi-view workflow.

The [Motion FPS selector](../USER_GUIDE.md#motion-fps) defaults to 30 fps.
**Original FPS** is available for constant-frame-rate clips up to 120 fps with
ExMR and FlowHMR, and up to 60 fps with PromptHMR. GVHMR, MAMMA, GEM-X and
ViDiHand2 use 30 fps.

<a id="installation-and-shared-workflow"></a>

## Shared workflow

Open the recording, trim the clip and review the reconstructed motion. In the full-body workflow, foot correction starts enabled and hand correction starts disabled. Edit contact timings and choose **Apply Correction** to update the result without rerunning inference. **File → Export** offers FBX, BVH or a portable Blender project for the displayed motion. MAMMA can export selected bodies and all cameras in one Blender scene. See the [export options](../USER_GUIDE.md#fbx-and-blender).

ViDiHand2 offers camera alignment and optional Arm IK in the desktop. Export its
hands, head and any solved arms as native skeleton FBX. See the
[first-person workflow and export details](../FIRST_PERSON_ARMS.md#arm-ik).

GEM-X uses its native SOMA result for preview, foot and hand correction,
and character retargeting. **File > Export...** offers Native77 FBX and BVH for
the skeleton and a Blender bundle with the evaluated surface and source video.

[Finger Smoothing](../USER_GUIDE.md#finger-smoothing) is available for the
corrected export skeleton of ExMR, MAMMA and GVHMR with HandFlow. FlowHMR's
HaMeR refinement and GEM-X's native body smoothing are applied during
reconstruction.

Model-specific settings affect reconstruction; they are separate from contact
correction and display-only viewport controls. Original and corrected results
are preserved. One project can hold separate results for each model. MAMMA saves
all of its camera videos with **Save Project As**.

Use **Resource Mode > Automatic** initially. **Resource Safety**, default on,
controls low-RAM/Windows headroom stopping and CUDA allocator limits. Off bypasses
these limits; adaptive batching and actual allocation-error handling stay active.
See [Resource Safety](../PERFORMANCE.md#resource-safety). More frames, pixels, people or views can increase work; no setting
guarantees that every clip fits. Automatic selects supported Low Memory paths
when the GPU budget is low; a supported operation can recover once after CUDA
OOM. Low Memory uses CPU loading/offloading and existing bounded image batches,
which can be slower and need more RAM. It does not reduce model precision,
motion frame count or MAMMA view count/iterations. Decisions appear in Console
and the CMD window. PromptHMR keeps its validated one-image batch in both modes;
additional block offloading is not implemented. Low Memory does not guarantee a
smaller PromptHMR footprint.
See [resources](../USER_GUIDE.md#model-and-processing-settings)
and [measured validation scope](../VALIDATION.md).

Low Memory primarily saves **VRAM**, not system RAM. Short paired mode checks
measured ExMR at **5.68 → 3.87 GiB** and FlowHMR at **6.10 → 2.77 GiB** allocated
VRAM; GVHMR's short test had no meaningful whole-job reduction. MAMMA's paired
whole-pipeline VRAM saving was not recorded; only its shared VGGT offload
component has a controlled comparison. See [measured savings and speedups](../PERFORMANCE.md)
for RAM, timing, test scope and numerical differences. These figures are not
minimum requirements or predictions for every clip.

See the [user guide](../USER_GUIDE.md) for shared controls, contacts, retargeting,
FBX/VMD export, storage and cleanup. Model code, weights and body data retain
their own [licenses](../../THIRD_PARTY_NOTICES.md).
