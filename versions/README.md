# Pipeline versions

The top-level files in this repository are the original pipeline. Folders here are later, self-contained versions: each has its own scripts, `requirements.txt` and GUI.

## v3_meshslice

Setup and run (from the repository root):

```bash
pip install -r versions/v3_meshslice/requirements.txt
python versions/v3_meshslice/master_gui.py
```

If the GUI does not open, run `python versions/v3_meshslice/debug_startup.py`. It writes `debug_startup.log` next to itself, recording each launch stage.

### Differences from the top-level version

| Area | Top-level | v3_meshslice |
|---|---|---|
| Step 2 method | open3d surface voxels, then cv2 contour fill per slice | Mesh cut with the plane `z = k × ZScale` for each slice `k`, cross-section filled by even-odd scanline at pixel centres. No open3d, no hole-filling heuristics |
| Scale (ZScale, µm sizes) | Entered manually | Auto-detected by default (`scale_utils.py`): ZScale from `LimeSegParams.xml` next to the PLYs (or up to 5 parent folders), else from TIFF calibration, else defaults 0.162 / 1.0 µm with a warning. Manual entry still possible |
| Mask `.npz` | — | Adds a `zscale` key. Step 0 compares it with the current scale and reports a mismatch |
| Step 1 | Several folders, one colour per folder | One root folder, no colouring |
| Step 4 | Reads only each cell's bounding box from disk | Loads the whole hyperstack into RAM |
| open3d | Required by Steps 0 and 2 | Only Step 0; the GUI opens even if open3d is missing or broken |

Steps 3 and 4 read the same `.npz` keys in both versions, so the masks are interchangeable, but do not mix masks made with different ZScale values.
