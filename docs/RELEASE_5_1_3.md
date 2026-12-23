# RGB Fusion 5.1.3

[Download the Windows updater](https://github.com/padavanr/RGB-Fusion/releases/download/v5.1.4/RGB.Fusion.Update.exe) · [Update and recovery guide](FUSION_UPDATES.md#for-users)

## Character transfer

Fusion uses the 5.1.2 wrist and forearm alignment. The same character now follows the same motion regardless of when you imported the rig. The original bind pose and bone lengths stay intact.

To update an existing take, right-click the saved character, choose **Retarget** and select the performer. You can reuse the saved capture and character.

## Updating

- **5.1.3** · Choose **Help → Check for updates…**. The update prompt may show the numeric package ID 5.1.4. After installation, Fusion displays 5.1.3.
- **5.1.0–5.1.2** · Choose **Help → RGB Fusion updates → Check for updates…**.
- **5.0.0** · Close Fusion and run the Windows updater on the extracted folder.

Save your work, install the update and restart Fusion. Keep your existing models, projects and runtimes. You do not need to download the full archive again.

## ⚠️ Experimental

For automatic arm cleanup and Pulse Auto as in 5.1.2, enable **Help → Experimental → 5.1 post-processing** before retargeting. This option also enables props, grips and IK layers. It starts off and preserves your saved setting when you update.

Support height, **File → New Project** (Ctrl+N), Character Creator face mapping and Easy FBX export checks remain available in both modes.
