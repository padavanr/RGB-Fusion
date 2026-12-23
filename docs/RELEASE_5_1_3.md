# RGB Fusion 5.1.3

[Download the Windows updater](https://github.com/padavanr/RGB-Fusion/releases/download/v5.1.3/RGB.Fusion.Update.exe) · [Release and SHA-256](https://github.com/padavanr/RGB-Fusion/releases/tag/v5.1.3) · [Update and recovery guide](FUSION_UPDATES.md#for-users)

## Standard workflow

**Open video → Choose character → Run RGB Fusion → Export FBX**

The standard workflow is the default. **Support height** in **Multi Level**, **File → New Project** (Ctrl+N), Character Creator face mapping and Easy FBX export checks remain available.

Before retargeting a Fusion take, the solver automatically aligns the character’s arms to a T-pose reference using rotation offsets. The original bind pose, bone hierarchy and lengths stay intact. This runs in both modes. Check custom bone assignments and arm twist on your rig. For more accurate palm alignment, import the character again with the index, middle, ring and little fingers mapped. Without those landmarks the wrist follows the forearm.

## ⚠️ Experimental

Turn on **Help → Experimental → 5.1 post-processing** to use the following tools. Fusion remembers the setting for this installation.

- Adaptive elbow and wrist corrections, Character Creator hand and knee adjustments and Pulse Auto on eligible new transfers.
- Props, Rod grips, handoffs, drops and throws.
- IK layers, pivots, animated layer weights, wrist and foot contact keys and rotation interpolation.

**Opening an existing project?** The checkbox starts off. Enable it to see saved layers and props in the preview and include them in character FBX exports. Turning it off keeps the files and leaves previously baked motion in place. To apply the new alignment or replace baked corrections, right-click your character, choose **Retarget** and select the source performer again.

## Updating

In 5.1.0–5.1.2, open **Help → RGB Fusion updates → Check for updates…**. Save your work, install the update and restart Fusion. For the original 5.0.0 archive, close Fusion and run the Windows updater on the extracted folder. Existing installations can reuse their models and runtimes.

In 5.1.3, **Help → Check for updates…** is also available directly. Automatic update preferences remain under **Help → RGB Fusion updates**. Windows source checkouts support a manual version check only and use Git for updates.
