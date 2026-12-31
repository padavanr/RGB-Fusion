# RGB Fusion 5.1.7

## What's new

- Low-memory ExMR retries on CUDA OOM use smaller batches rather than dropping the hand stage or reducing input resolution. FlowHMR/HandFlow memory handling retains full articulated motion. Older NVIDIA cards require compatible CUDA/PyTorch builds and enough memory; their complete hardware inference has not been validated.
- GEM-X can select an existing SAM 3.1 people track. Project loading now validates the saved take before replacing the workspace; improved handling of damaged or incomplete manifests, tracking gaps, knee correction and saved selections.
- MAMMA source setup includes RTX 30/40/50 native compilation targets. The original offline MAMMA binaries still target CC 12.0 only. Use the matching 5.1.7 source release for updated setup scripts; the signed cumulative offline updater changes Python modules only. There is no claim of real RTX 30/40 multi-camera inference verification.
- GPU diagnostics and full-motion acceptance tools distinguish device visibility, actual inference and all 30 moving finger joints. DirectML probing is not full AMD/Intel support. Optional CPU Lite is a separate experimental body-only utility, never an automatic replacement for full GPU capture.

## Проверка и изменения

- ExMR: при нехватке видеопамяти уменьшает объём батчей, не отключая пальцы и не уменьшая разрешение. FlowHMR/HandFlow: управление памятью с сохранением полного скелета.
- GEM-X: выбор уже сохранённого актёра SAM 3.1. Улучшена проверка проектов, обработка проблемных треков и коррекция коленей.
- MAMMA: обычная сборка из исходников для архитектур RTX 30/40/50. Для RTX 30/40 используйте обновлённый исходный комплект 5.1.7: старые готовые офлайн-библиотеки рассчитаны только на CC 12.0. Малый подписанный апдейт меняет только Python-модули.
- Реальные тесты полного захвата на RTX 5080: 52 сустава, 30 анимированных суставов пальцев, FBX/BVH. На RTX 30/40, GTX и AMD/Intel полная аппаратная проверка ещё нужна. Диагностика DirectML и отдельный экспериментальный CPU Lite не заменяют полный GPU-захват.

[Update guide](FUSION_UPDATES.md#for-users)
