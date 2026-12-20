# ply_segmentation

Use 3D segmented `.ply` files (LimeSeg convention) to pull out the matching voxels from a multichannel `.tif` hyperstack, one cell at a time, and measure them.

## Files

| File | Role |
|---|---|
| `master_gui.py` | PySide6 GUI that drives all steps |
| `step1_combine_ply.py` | Step 1 – merge `.ply` files into one colour-coded `.ply` |
| `step2_voxelise.py` | Step 2 – per-cell `.ply` → filled voxel mask `.npz` |
| `step3_extract_tifs.py` | Step 3 – masked per-channel TIFs per cell |
| `step4_measure.py` | Step 4 – volume / intensity CSV |
| `diagnose_pipeline.py` | Step 0 – check PLY / mask / TIF coordinate alignment |

## Versions

The files above are the original pipeline. A newer, self-contained version (mesh slicing for Step 2, automatic scale detection) is in [`versions/v3_meshslice`](versions/v3_meshslice); see [`versions/README.md`](versions/README.md) for how it differs.

## Install

Python 3.9+ recommended.

```bash
pip install -r requirements.txt
```

## Run

GUI:

```bash
python master_gui.py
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

- Step 2 voxelises **every** `.ply` under its input folder (recursively). Do not point it at a folder containing the combined `.ply` from Step 1, or the combined mesh will be treated as one giant cell. Step 1 output is for viewing only.
- Step 2 writes `<cell_name>_mask.npz`; Steps 3 and 4 look for `*_mask.npz`.
- Steps 3 and 4 require the number of channel names to equal the image's channel count (the GUI's auto-detect fills this in).
- Step 3 loads the whole hyperstack into RAM; Step 4 reads only each cell's bounding box from disk.
- The GUI log uses the `Menlo` font (macOS). On other systems Qt substitutes another font automatically.
- Step 0 needs `matplotlib`, which was missing from the original requirements and has been added.
- Requires TIFFs interpretable as C/Z/Y/X (a T axis, if present, uses the first timepoint).
