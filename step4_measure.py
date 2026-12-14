"""
step4_measure.py — Measure per-cell intensity and volume.

Memory strategy
───────────────
Opens TIFF once, reads only the bbox Z-slice range per cell per channel.
RAM usage per cell ≈ bbox_nz × bbox_ny × bbox_nx × dtype — never the full image.

Output CSV columns:
  cell_name | volume_voxels | volume_um3 |
  {ch}_mean_intensity | {ch}_total_intensity  (per channel)

Dependencies: numpy, tifffile, pandas
"""
from __future__ import annotations
import argparse
from pathlib import Path
from typing import Callable
import numpy as np
import tifffile
import pandas as pd


class _LazyTiff:
    """Page-by-page access to a multi-channel Z-stack TIFF."""
    def __init__(self, path: Path):
        self._tif  = tifffile.TiffFile(str(path))
        series     = self._tif.series[0]
        self.axes  = series.axes.upper()
        self.shape = series.shape
        self.dtype = series.dtype
        m = dict(zip(self.axes, self.shape))
        self.C = int(m.get("C", 1))
        self.Z = int(m.get("Z", 1))
        self.Y = int(m.get("Y", self.shape[-2]))
        self.X = int(m.get("X", self.shape[-1]))
        ax = self.axes.replace("T", "")
        if "C" in ax and "Z" in ax:
            if ax.index("Z") < ax.index("C"):
                self._page = lambda z, c: z * self.C + c
            else:
                self._page = lambda z, c: c * self.Z + z
        else:
            self._page = lambda z, c: z

    def read_bbox(self, c: int, zmin: int, z_end: int,
                  ymin: int, y_end: int, xmin: int, x_end: int) -> np.ndarray:
        """Read a bbox region, returning (nz, ny, nx) array."""
        planes = []
        for z in range(zmin, z_end):
            plane = self._tif.pages[self._page(z, c)].asarray()
            planes.append(plane[ymin:y_end, xmin:x_end])
        return np.stack(planes, axis=0) if planes else np.empty((0,0,0))

    def close(self): self._tif.close()
    def __enter__(self): return self
    def __exit__(self, *_): self.close()


def measure_cells(
    mask_folder: str | Path,
    image_path: str | Path,
    output_csv: str | Path,
    channel_names: list[str],
    xy_pixel_um: float | None = None,
    z_step_um: float | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> Path:
    mask_folder = Path(mask_folder).expanduser().resolve()
    image_path  = Path(image_path).expanduser().resolve()
    output_csv  = Path(output_csv).expanduser().resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    mask_files = sorted(mask_folder.rglob("*_mask.npz"))
    if not mask_files:
        raise FileNotFoundError(f"No *_mask.npz files under: {mask_folder}")

    def _log(msg):
        print(msg)
        if progress_callback:
            progress_callback(0, 0, msg)

    # Resolve voxel size
    first = np.load(str(mask_files[0]))
    _xy = xy_pixel_um if xy_pixel_um is not None \
          else float(first["xy_pixel_um"]) if "xy_pixel_um" in first else 0.162
    _z  = z_step_um   if z_step_um   is not None \
          else float(first["z_step_um"])   if "z_step_um"   in first else 1.0
    voxel_vol = (_xy ** 2) * _z
    _log(f"Voxel: XY={_xy} um  Z={_z} um  vol={voxel_vol:.6f} um3")

    if progress_callback:
        progress_callback(0, len(mask_files), "Opening image (page-by-page mode)...")

    with _LazyTiff(image_path) as img:
        C, Z, Y, X = img.C, img.Z, img.Y, img.X
        _log(f"Image: C={C} Z={Z} Y={Y} X={X}  (lazy mode)")

        if len(channel_names) != C:
            raise ValueError(
                f"{len(channel_names)} channel names but image has {C} channels."
            )

        records = []
        for i, npz_path in enumerate(mask_files):
            cell_name = npz_path.stem.replace("_mask", "")
            if progress_callback:
                progress_callback(i, len(mask_files),
                    f"[{i+1}/{len(mask_files)}] {cell_name}")

            try:
                npz = np.load(str(npz_path))
            except Exception as exc:
                _log(f"  X {cell_name}: load failed — {exc}")
                continue

            if "mask" not in npz or "bbox_lo_zyx" not in npz:
                _log(f"  X {cell_name}: missing keys — skipping.")
                continue

            mask_crop = npz["mask"].astype(bool)
            lo = npz["bbox_lo_zyx"]
            zmin, ymin, xmin = int(lo[0]), int(lo[1]), int(lo[2])
            nz, ny, nx = mask_crop.shape

            z_end = min(zmin+nz, Z)
            y_end = min(ymin+ny, Y)
            x_end = min(xmin+nx, X)
            mc    = mask_crop[:z_end-zmin, :y_end-ymin, :x_end-xmin]
            n_vox = int(mc.sum())

            if n_vox == 0:
                _log(f"  ! {cell_name}: empty — skipping.")
                continue

            row = {"cell_name": cell_name,
                   "volume_voxels": n_vox,
                   "volume_um3": round(n_vox * voxel_vol, 4)}

            for ch_idx, ch_name in enumerate(channel_names):
                # Read only the bbox region from disk
                bbox = img.read_bbox(ch_idx, zmin, z_end,
                                     ymin, y_end, xmin, x_end)
                vals = bbox[mc].astype(np.float64)
                row[f"{ch_name}_mean_intensity"]  = round(float(vals.mean()), 4)
                row[f"{ch_name}_total_intensity"] = round(float(vals.sum()),  2)

            records.append(row)
            _log(f"  OK {cell_name}  vol={row['volume_um3']:.1f} um3  "
                 f"voxels={n_vox:,}")

    if not records:
        raise RuntimeError("No cells were successfully measured.")

    df = pd.DataFrame(records)
    df.to_csv(str(output_csv), index=False)
    if progress_callback:
        progress_callback(len(mask_files), len(mask_files),
            f"Done — {len(records)} cells -> {output_csv.name}")
    _log(f"Saved {len(records)} rows -> {output_csv}")
    return output_csv


def _cli():
    p = argparse.ArgumentParser()
    p.add_argument("mask_folder"); p.add_argument("image_path")
    p.add_argument("output_csv"); p.add_argument("channel_names", nargs="+")
    p.add_argument("--xy-pixel", type=float, default=None)
    p.add_argument("--z-step",   type=float, default=None)
    args = p.parse_args()
    measure_cells(args.mask_folder, args.image_path, args.output_csv,
                  args.channel_names, args.xy_pixel, args.z_step)

if __name__ == "__main__":
    _cli()
