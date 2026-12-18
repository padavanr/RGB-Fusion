# RGB Fusion 5.1.0

[Download the Windows update](https://github.com/padavanr/RGB-Fusion/releases/download/v5.1.0/RGB.Fusion.Update.exe) · [Motion samples](../README.md#props-in-motion) · [Windows guide](FUSION_EN.md) · [Русский](FUSION_RU.md)

## Updating from 5.0.0

Close Fusion and run **RGB.Fusion.Update.exe**. Drop the extracted folder containing `RGB Fusion.exe` and `App` into the window. Review the file counts and click **Install 5.1.0**. Start Fusion from the same shortcut.

- **Existing installation** — The 644,608-byte update contains all the new code. A standard 5.0.0 installation adds 73 modules and replaces 33. Running it again on 5.1.0 shows zero changes.
- **First installation** — Use the ZIP option in the same window. Extract the original 68.36 GB offline package to a new folder. Select that folder in the update window and install 5.1.0.
- **Your work** — The updater leaves your projects, character library, models, runtimes, settings and caches in place. It keeps copies of the files it replaces under `App\.setup`. If installation is interrupted, close Fusion and run the same update again.

This EXE has no Windows Authenticode signature. Verify its SHA-256 before the first installation.

```text
2e952c780f3dd248f18d3af7f51746a98b0c327baa420df720a8d6a4916b8dca  RGB.Fusion.Update.exe
```

## From a recording to your character

Choose your character before capture. With one performer, Fusion transfers the motion to that rig as soon as processing finishes. Open another recording in the same session to keep the character and bone mapping. Saved projects still open with their own characters.

When two people cross, Fusion can bridge a short gap in the selected performer’s track. During retargeting it checks the elbows and wrists against the recording, allowing for the character’s arm length and shoulder width. **Pulse Auto** adds a cleanup layer only when the motion checks show an improvement. The checks include foot support.

## Working with props

Load your own FBX or OBJ after capture. Fusion uses the recorded hands to place the prop. You can try another model on the same take without processing the video again.

| In the shot | In Fusion |
|---|---|
| A hand lets go and returns | Choose one or both hands. Set a change **From this frame** and keep the following handoffs. |
| A long handle turns between two hands | Both wrists influence the grip. A sword also takes its tilt from the elbow and wrist. |
| A short blade moves across the body | Fusion estimates direction across the take. Use **Reverse grip** if the blade points the wrong way. |
| An archer raises a bow | The bow follows the holding wrist. The other hand keeps its recorded movement. |

Press **W** to move or **E** to rotate. Drag a local axis or the outer screen ring. Hold **Ctrl** for 15° steps. **D** links or separates the hands for placement. **F** frames the prop, **Esc** cancels a drag and **Ctrl+Z** undoes an edit.

For a tracked **Rod**, set a diameter or a three-point thickness profile and edit each hand’s contact interval on the timeline. Characters with mapped fingers adapt their grip to the handle.

## Characters, face and FBX

- Character Creator and iClone rigs now map the middle fingers correctly. The preview handles eye color, transparent lashes and auxiliary eye layers. Re-map rigs saved with missing finger assignments.
- Face mapping recognizes CC Standard, Extended and legacy iClone 7 names. One captured channel can drive several facial shapes. Existing manual choices are preserved.
- Enable **Create prop joint** to bake the prop onto `RGB_Prop` under the character root. The character and prop use the same timeline in Maya.
- For Easy character FBX export, Blender reopens a temporary file to check the skeleton, frame rate, key timing, transforms and prop motion before replacing the destination file.

## Saved takes and future updates

Saved grips keep their original calculation. To try the new grip on an old take, reload the prop on a copy. **Apply** replaces previous prop settings and handoff keys. **Cancel** keeps them. New takes support one hand-driven prop. Check fast handoffs, concealed blades and finger contact on your own mesh. When both hands let go, a prop can keep following an empty hand.

After this first manual update, **Help → RGB Fusion updates** shows the installed version. Checking for a new patch at startup and installing it on normal exit are enabled by default. You can turn either option off. Capture, editing and export work offline.

[Validation notes](TESTS.md#fusion-51) · [Update and recovery guide](FUSION_UPDATES.md) · [Base package and component terms](PUBLIC_BETA.md#components-and-use)
