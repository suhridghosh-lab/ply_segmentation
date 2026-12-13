# ply_segmentation

Use 3D segmented `.ply` files (LimeSeg convention) to pull out the matching voxels from a multichannel `.tif` hyperstack, one cell at a time, and measure them.

## Status: partial code drop

This repository currently contains only part of the pipeline:

| File | Role | Included |
|---|---|---|
| `step1_combine_ply.py` | Step 1 – merge `.ply` files into one colour-coded `.ply` | yes |
| `diagnose_pipeline.py` | Step 0 – check PLY / mask / TIF coordinate alignment | yes |
| `master_gui_mac.py` | PySide6 GUI (current, macOS) | yes |
| `master_gui.py` | PySide6 GUI (older, see below) | yes |
| `step2_voxelise.py` | Step 2 – PLY → voxel mask `.npz` | **no** |
| `step3_extract_tifs.py` | Step 3 – masked per-channel TIF export | **no** |
| `step4_measure.py` | Step 4 – volume / intensity CSV | **no** |

The GUI imports steps 2–4 lazily, so it launches without them, but running those steps will fail with `ModuleNotFoundError` until the files are added. Step 1 and Step 0 (Step 0 also needs the outputs of steps 2–3) are runnable.

## Install

Python 3.9+ recommended.

```bash
pip install -r requirements.txt
```

## Run

GUI:

```bash
python master_gui_mac.py
```

Step 1 from the command line:

```bash
python step1_combine_ply.py combined.ply folderA folderB --colors 220,50,50 50,100,220
```

Step 0 from the command line:

```bash
python diagnose_pipeline.py --ply cell.ply --mask cell.npz --source stack.tif \
    --output cell_ch1.tif --channel 0 --xy-pixel 0.162 --z-step 1.0 --save diagnosis.png
```

## Pipeline

1. **Combine PLYs** – recursively collects `.ply` files from one or more folders and concatenates them into a single mesh. Each input folder gets its own vertex colour so cells can be traced back to their origin.
2. **Voxelise cells** – converts each cell mesh to a boolean voxel mask on the hyperstack grid and saves it as `.npz` (cropped mask plus `bbox_lo_zyx` offset and voxel-size metadata).
3. **Extract TIFs** – writes one TIF per channel per cell, full source dimensions, non-cell voxels set to zero.
4. **Measure** – CSV with `cell_name`, `volume_voxels`, `volume_um3`, `{ch}_mean_intensity`, `{ch}_total_intensity`.
0. **Diagnose** (optional, run on a single cell) – produces a 3×3 PNG of XY/XZ/YZ max-projections comparing the PLY bounding box, the mask and the output TIF against the source image. Run it before processing a full dataset.

## Coordinate convention (important)

PLY files from LimeSeg use:

- `x`, `y` – pixel indices (column, row)
- `z` – **XY-pixel units**, not µm and not slices

So `z_slice = ply_z / ZScale`, where `ZScale = z_step_um / xy_pixel_um`. With 0.162 µm pixels and 1.0 µm steps, `ZScale ≈ 6.17`, so `ply_z = 63` is slice ≈ 10. Use the same two values in Steps 0, 2 and 4, otherwise masks and volumes will be wrong. Volume: `voxel_um3 = xy_pixel² × z_step`.

## Notes

- `master_gui_mac.py` is the up-to-date GUI: Step 1 accepts multiple folders with per-folder colours. `master_gui.py` is an older single-folder variant whose Step 1 passes `input_folder`, which `combine_plys` does not accept (it expects `input_folders`), so Step 1 fails there. Use the `_mac` file; despite the name, nothing in it is macOS-specific other than the `Menlo` log font.
- The GUI's Step 0 panel defines an XY pixel size field but never adds it to the layout, so it always uses the default 0.162 µm. Change the default in code, or use the CLI, if your pixel size differs.
- Step 0 needs `matplotlib`, which was missing from the original requirements and has been added.
- Requires TIFFs interpretable as C/Z/Y/X (a T axis, if present, uses the first timepoint).
