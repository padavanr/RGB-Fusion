# Dataset preparation

> Adapted for the RGB Fusion distribution of VGGT-Omega.

## Convert and validate

Check the dataset provider’s license and download the original files. Keep the downloads,
converted data and reports in separate directories outside the source checkout. Convert RGB
images, depth maps and camera metadata to the [unified format](../README.md#2-data-format).
The converted directory must be accessible through Python’s file APIs. Test representative
scenes with the [training loader](../data/datasets/unified.py) before processing the full set.

## Check the data

Review image quality, valid depth ranges and camera parameters. Compare suspect samples
against ordinary frames in the same scene. Store any scene allowlist and invalid-depth masks
separately so you can test them without changing the original files. Check for overlap with
evaluation datasets when those are available.

## Inspect samples

The [visualization template](visualize_dataset_template.py) can export a static review site
with RGB, depth, camera metadata and 3D views. From this directory, test the viewer with
a synthetic sample in a new output directory.

```sh
python visualize_dataset_template.py --demo --output review-demo
python -m http.server 8000 --bind 127.0.0.1 --directory review-demo
```

Open [the local viewer](http://127.0.0.1:8000/). To review real samples, implement
`iter_samples` in a working copy of the template using the dataset loader, then run it
without `--demo`. Export review labels as JSON. The `possible_view_discontinuity` label
flags a sample for review and leaves the training selection unchanged.
