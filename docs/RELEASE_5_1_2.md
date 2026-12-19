# RGB Fusion 5.1.2

- Click wrist or foot lock badges in Keyframe Mode to key the contact state at the current frame. The Set Key button and S also record the selected contact state. The contact lanes show locked and released keys independently of pose keys.
- Release one hand from a two-handed prop without shifting the other hand or the prop. The free arm starts from its held pose, tracks the source with a local offset, and its fingers ease back to source motion unless explicitly keyed.
- For a two-handed regrip, the free wrist eases back before the keyed contact. Ordinary rotation keys take the short path across the Euler wrap; intentional spins are preserved. No neural transition is required.
- Existing projects, models and preferences stay in place when updating through **Help → RGB Fusion updates**.

[Update and recovery guide](FUSION_UPDATES.md)
