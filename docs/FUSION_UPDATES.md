# RGB Fusion offline updates

## For users

**Already running 5.1.5 or updating from 5.1.3?** Choose **Help → Check for updates…**.
The same command is available in **Help → RGB Fusion updates** alongside
the installed version and automatic update preferences. In **5.1.0–5.1.2**,
open **Help → RGB Fusion updates → Check for updates…** to get 5.1.6.

**Looking for saved layers or props after updating?** In 5.1.3,
**Help → Experimental → 5.1 post-processing** starts off. Enable it to
include those edits in previews and character FBX files. Turning it off
keeps the saved files. To replace baked corrections, retarget the character
again. [Which tools are affected?](FUSION_EN.md#experimental-post-processing)

### Updating the original 5.0.0 archive

The original Windows archive needs a one-time update. Close RGB Fusion, download
[RGB.Fusion.Update.exe](https://github.com/padavanr/RGB-Fusion/releases/download/v5.1.6/RGB.Fusion.Update.exe),
check its SHA-256 against the [5.1.6 release](https://github.com/padavanr/RGB-Fusion/releases/tag/v5.1.6)
and run it. Choose the extracted
folder containing `RGB Fusion.exe` and `App`. Keep the original ZIP. No second
download of the full archive is required. The initial EXE is a bootstrap and
its Windows publisher identity is not certified by the update manifest.

Starting with 5.1, the update window shows how many modules it will add and
replace. Select **Install** to apply the local patch. You can also drop the
extracted folder on the window. Selecting the inner App folder or its parent
containing a single RGB Fusion folder works too. If the patch is already
installed, the window reports zero changes.

The full ZIP button is a separate first-install option. It downloads the
original v5.0.0 offline base. Extract it to a new folder, return to the
update window, and select the extracted folder to finish installing 5.1.6.
Do not extract the base archive over a working copy.

### Automatic updates

In the new Windows offline client, **Help → RGB Fusion updates** lets you
toggle **Check for updates at startup** (on by default). With checks enabled, Fusion asks GitHub for a
small signed version manifest about 2.5 seconds after startup. Checking
does not download an installer or send any project or recording data.
No newer update or no connection? Keep working; no popup appears.

When a newer package is available, Fusion offers two choices:

* **Update now** downloads and verifies the selected package. Save your
  edits and finish any processing first. Installation requires a blank workspace
  and a normal exit. If a project is open, save it, choose **File → New
  Project**, then check again from **Help**. Reopen Fusion after installation.
* **Later**, **Esc** or closing the offer does not download the
  package or install it on exit. The same package can be offered again on
  a startup check after 24 hours. A newer package has its own reminder.
  Use **Help → Check for updates…** at any time to check manually.

Release notes are on the official GitHub page for that package. An update
changes selected application modules only. Your projects, models, runtimes,
character library, caches and configuration stay in place.
The experimental post-processing preference does not affect updates.

**Upgrading from an older client:** the first upgrade uses the updater
already on your PC. Older versions can download updates at startup and
install them on exit. The new two-button prompt takes effect *after* a
build containing it is installed; the old **Install on exit** preference
does not authorize installation in the new flow.

### Windows source checkouts

**Help → Check for updates…** reads the signed release manifest only when
you request a check. It reports the version in the status bar and log.
Source checkouts use Git for updates. Fusion does not download the patch
executable or install it in a source checkout.

The earlier 5.1.3 updater may show **5.1.4** in the installation prompt. This is the numeric update identifier for the revised 5.1.3 build. For that historical micro-update only, the desktop and installer continued to display **5.1.3**. Version 5.1.5 uses the same number in the desktop, installer and manifest.

## Building a release on Windows

Use the isolated managed Python, Windows PowerShell, .NET Framework 4.8 and the
original offline ZIP. The builder checks fixed archive markers and a digest of
the complete original Python module inventory. It reads only the needed ZIP
entries. Preserve the exact bytes of the earlier update and all signed releases.

The first supported transition accepts the original v5.0.0 files and the
previous 18-module offline patch with SHA-256
`492cde8533e011b29e05140b6b87d688252576d196dacf2c22c7dd6ccc13f477`.
Use that EXE as `--previous` for the first signed release. The other paths below
are the extra modules introduced since that patch. Supply any further changed
modules explicitly. The updater module and previously patched paths are
included automatically.

```powershell
& .\runtime\python.exe -B -I -X utf8 tools\package_fusion_update.py `
  --archive 'D:\Releases\RGB Fusion.zip' `
  --previous 'D:\Releases\offline-patch\RGB.Fusion.Update.exe' `
  --release 'D:\Releases\v5.0.1' `
  mocap/character_data.py mocap/handle_grip.py mocap/keyframe_editor.py `
  mocap/keyframe_motion.py mocap/keyframe_timeline.py mocap/keyframe_ui.py `
  mocap/keyframe_view.py mocap/object_tracking_ui.py mocap/object_tracking_worker.py `
  mocap/object_tracks.py mocap/retarget/animation_layers.py mocap/retarget/blender_bake.py `
  mocap/retarget/blender_io.py mocap/retarget/fusion_handle.py mocap/retarget/layer_profile.py `
  mocap/retarget/rod_bake.py mocap/retarget/worker.py
```

The 5.1 builder compiles the update and the optional full downloader together.
Keep installer/FusionDownload.cs, installer/FusionUpdate.cs and the 35 public
part digests in installer/parts.sha256 together. The public ZIP and part hashes
refer to the original base. The signed update contains the changed code. The
full ZIP download is never invoked by --check, --apply or --after-exit.

For subsequent releases, choose a numeric update ID above 5.1.6. Set `__build__` to the new application version for an ordinary release. Update `VERSION` in
[`mocap/fusion_updates.py`](../mocap/fusion_updates.py) and `__version__` in
[`mocap/__init__.py`](../mocap/__init__.py) together. The builder includes both.
Align the project metadata and source manifest, keep the same public key
and pass the latest released EXE as `--previous`. Its signed manifest must be
beside it. Use a fresh output directory. Review every changed module against
the archive and the previous release before shipping. The builder carries all
accepted older hashes forward so one small cumulative EXE can skip intermediate
versions. A client replaces only changed modules. A future return to the
original bytes of a previously patched module is also supported.

The cumulative v5.0.2 build adds Full Body IK and Contact Lock. Given the signed
v5.0.1 build above, include the five new modules explicitly.

```powershell
& .\runtime\python.exe -B -I -X utf8 tools\package_fusion_update.py `
  --archive 'D:\Releases\RGB Fusion.zip' `
  --previous 'D:\Releases\v5.0.1\RGB.Fusion.Update.exe' `
  --release 'D:\Releases\v5.0.2' `
  mocap/keyframe_contacts.py mocap/retarget/contact_lock.py `
  mocap/retarget/full_body_ik.py mocap/retarget/foot_lock.py mocap/retarget/grip_lock.py
```

The cumulative v5.0.3 build adds pose dynamics, new viewport controls and
finger contact with the moving shaft. Include the following additional paths.

```powershell
& .\runtime\python.exe -B -I -X utf8 tools\package_fusion_update.py `
  --archive 'D:\Releases\RGB Fusion.zip' `
  --previous 'D:\Releases\v5.0.2\RGB.Fusion.Update.exe' `
  --release 'D:\Releases\v5.0.3' `
  mocap/keyframe_dynamics.py mocap/keyframe_response.py mocap/retarget/finger_fit.py `
  mocap/retarget/grip_alignment.py mocap/retarget/grip_surface.py
```

For v5.0.4 start from the signed v5.0.3 update. Include the following additional
paths for motion cleanup, grip, props, readback and credits.

```powershell
& .\runtime\python.exe -B -I -X utf8 tools\package_fusion_update.py `
  --archive 'D:\Releases\RGB Fusion.zip' `
  --previous 'D:\Releases\v5.0.3\RGB.Fusion.Update.exe' `
  --release 'D:\Releases\v5.0.4' `
  mocap/fusion_about.py mocap/motion_audit.py mocap/motion_audit_ui.py `
  mocap/motion_filter.py mocap/motion_library.py mocap/object_fbx.py mocap/object_view.py `
  mocap/retarget/adaptive_retarget.py mocap/retarget/fbx_check.py mocap/retarget/grip_opening.py `
  mocap/retarget/grip_subframes.py mocap/retarget/grip_subsurface.py mocap/retarget/selective_fbx.py `
  mocap/prop_ui.py mocap/prop_view.py mocap/viewport.py mocap/retarget/prop_hands.py `
  mocap/retarget/prop_mesh.py mocap/retarget/prop_motion.py mocap/retarget/prop_export.py
```

For v5.0.5 use the signed v5.0.4 executable as the previous patch. Include
`mocap/keyframe_locomotion.py` and `mocap/retarget/gait_export.py`. Check the
linked transition on a standalone take and keep the exported leg subframes.
The step planner runs locally with the existing numeric libraries.

For v5.0.6 start with the signed v5.0.5 executable. Include
`mocap/prop_binding.py`, `mocap/prop_tracking.py`, `mocap/prop_track_ui.py`
and `mocap/retarget/prop_observation.py` along with the updated editor,
grip, mesh and export modules. Check both lead hands, release and recovery,
loss of video tracking, and a mesh FBX round trip with subframes. Only the
editor reads the prepared video. Blender evaluates the saved observations
with NumPy. Keep test videos and private tracking data out of the patch.

For v5.0.10 use the signed v5.0.9 executable as the previous patch. Include
the bow, bow video, longarm and magazine discard modules with the cumulative
changes. Test a single discard and a complete exchange separately. Check a
bow in both FBX paths, with dedicated joints and with animated blend shapes.
Check imported short blades at their original length. Do not ship test assets.

For v5.0.9 use the signed v5.0.8 executable as the previous patch. Include
`prop_reload.py`, `retarget/magazine.py` and `retarget/magazine_hand.py`
along with all cumulative changes. Check preview and the FBX round trip
with three independent joints and meshes, skeleton only and meshes without
prop joints. Leave the source capture and the test character out of the patch.

For v5.0.8 use the signed v5.0.7 executable as the previous patch. Include
the new prop probe, support, separation, set-down, snap and surface modules
along with all cumulative changes. Test both hands with D held and tapped,
check the leading palm during a reload and inspect the released prop joint
in Maya. Keep private captures, reference meshes and development notes out
of the patch.

For v5.0.7 use the signed v5.0.6 executable as the previous patch. Include
the new prop detection, import, placement, retarget, grip and stabilization
modules along with all cumulative changes. Recognition uses the existing
local runtimes. Keep model weights, captures and exported examples outside
the patch. Check automatic fitting on a fresh transfer, an empty-handed
take, custom FBX and OBJ placement, removal, and FBX export with and without
the prop joint in Maya 2022. Keyframe Mode stays hidden in the interface.
Retain modules required by existing takes and the cumulative update chain.

The two small networks ship as frozen weights inside Python modules and run
locally with NumPy. Rebuilding the patch does not require training. For model
development, `tools/train_keyframe_dynamics.py` trains on synthetic trajectories
with PyTorch on CPU and checks the fit against held-out examples. Only
`--write` replaces the embedded response weights.

The patch format supports Python files directly under `mocap`, `mocap/retarget`
or `mocap/first_person`, except `runtime_registry.py`. Removing a module,
changing pinned files, introducing a directory or updating dependencies
requires a separate migration plan. Never issue two different patches with the
same version. `--output` creates an unsigned local test executable only.

## Signing and distribution

The release signing key is protected for the Windows user by
[DPAPI](https://learn.microsoft.com/en-us/windows/win32/api/dpapi/nf-dpapi-cryptprotectdata)
in `%LOCALAPPDATA%\RGBFusionSigning\release.p256.dpapi`. Keep it outside Git,
the source manifest, the build directory and all release assets. Restrict
access to that Windows account and maintain a secure recovery plan for its
DPAPI keys. Copying the encrypted file alone may not allow recovery elsewhere.
Do not regenerate an existing channel's key. For an independent new channel,
`--init-key` creates a key once and prints only its public CNG blob. A new
trust anchor requires a trusted migration for users of the old key.

The release builder signs the canonical JSON fields (sorted ASCII keys,
compact separators, final LF, excluding `signature`) with ECDSA P-256 and
SHA-256. The installed updater uses
[Windows CNG](https://learn.microsoft.com/en-us/windows/win32/api/bcrypt/nf-bcrypt-bcryptverifysignature)
and a pinned public key to verify product, schema, version, byte count and
SHA-256 before accepting an executable. The client never follows a URL from a
manifest. It accepts a newer 5.x.y version only, over HTTPS and approved GitHub
hosts. The signed installer limit is 16 MiB. The manifest limit is 4 KiB.

After independent verification and release approval, attach exactly
`RGB.Fusion.Update.json` and `RGB.Fusion.Update.exe` as the update assets of the
same stable GitHub Release, tagged `v` plus the exact version. Set it as latest.
The [latest asset link](https://docs.github.com/en/repositories/releasing-projects-on-github/linking-to-releases)
must resolve to the signed manifest. The EXE URL uses the verified version's
specific tag. A draft or prerelease is not sufficient. Do not remove the
original v5.0.0 multipart assets. The builder performs no publication.

## Test and recovery

Run `tests/test_fusion_update.py` and `tests/test_fusion_updates.py` under
the GUI runtime. They use isolated installations, disposable test keys and
loopback HTTP. Test each real release on isolated extractions of the original
archive, the older 18-module patch and the previous signed version. With all
instances closed, use `RGB.Fusion.Update.exe --check <folder>`, then
`--apply <folder>` and repeat both. Verify the resulting module hashes, GUI
startup, offline operation, an interrupted transaction and modified-file refusal.

After you approve the update, the client retains the verified download in memory until the requested normal exit. It
then creates a private staging folder under `App/.setup/fusion-update-*` and
rechecks the signature and EXE bytes while denying file replacement during
launch. The updater waits for the GUI process and takes the bootstrap and
application locks. It saves original modules in `App/.setup/fusion-backup-*`
and journals their exact revisions in `App/.setup/git-sync.pending`.
If interrupted, close the app and rerun **the exact same verified update**
from its staging folder or the same official release. Only a matching journal
can resume. Preserve any unrelated pending marker. If a changed file or
backup fails verification, investigate before retrying.
