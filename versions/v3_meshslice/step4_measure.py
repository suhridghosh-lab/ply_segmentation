# Copyright (c) 2026 Suhrid Ghosh
# Licensed under the MIT License. See LICENSE for details.
# SPDX-License-Identifier: MIT
"""
step4_measure.py — Measure per-cell intensity and volume.

Reads bbox masks from step 2, accesses only the bbox region of the
hyperstack per cell. Image loaded once into RAM.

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


def _load_czyx(path: Path) -> np.ndarray:
    with tifffile.TiffFile(str(path)) as tif:
        data = tif.asarray()
        axes = tif.series[0].axes.upper() if tif.series else ""
    if "T" in axes:
        data = np.take(data, 0, axis=axes.index("T"))
        axes = axes.replace("T", "")
    if "C" not in axes:
        data = data[np.newaxis]; axes = "C" + axes
    for ax in "ZYX":
        if ax not in axes:
            raise ValueError(f"Cannot normalise '{axes}' to CZYX — missing '{ax}'.")
    return np.transpose(data, [axes.index(a) for a in "CZYX"])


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

    # Resolve voxel size from args or first .npz
    first = np.load(str(mask_files[0]))
    _xy = xy_pixel_um if xy_pixel_um is not None else float(first.get("xy_pixel_um", 0.162))
    _z  = z_step_um   if z_step_um   is not None else float(first.get("z_step_um",   1.0))
    voxel_vol = (_xy ** 2) * _z
    _log(f"Voxel size: XY={_xy} um  Z={_z} um  vol={voxel_vol:.6f} um3")

    if progress_callback:
        progress_callback(0, len(mask_files), "Loading hyperstack...")
    _log(f"Loading: {image_path.name}")

    image = _load_czyx(image_path)
    C, Z, Y, X = image.shape
    _log(f"Image: C={C} Z={Z} Y={Y} X={X}")

    if len(channel_names) != C:
        raise ValueError(f"{len(channel_names)} channel names but image has {C} channels.")

    records = []
    for i, npz_path in enumerate(mask_files):
        cell_name = npz_path.stem.replace("_mask", "")
        if progress_callback:
            progress_callback(i, len(mask_files), f"[{i+1}/{len(mask_files)}] {cell_name}")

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

        z_end = min(zmin+nz, Z); y_end = min(ymin+ny, Y); x_end = min(xmin+nx, X)
        mc = mask_crop[:z_end-zmin, :y_end-ymin, :x_end-xmin]
        n_vox = int(mc.sum())

        if n_vox == 0:
            _log(f"  ! {cell_name}: empty — skipping.")
            continue

        row = {"cell_name": cell_name,
               "volume_voxels": n_vox,
               "volume_um3": round(n_vox * voxel_vol, 4)}

        for ch_idx, ch_name in enumerate(channel_names):
            vals = image[ch_idx, zmin:z_end, ymin:y_end, xmin:x_end][mc].astype(np.float64)
            row[f"{ch_name}_mean_intensity"]  = round(float(vals.mean()), 4)
            row[f"{ch_name}_total_intensity"] = round(float(vals.sum()),  2)

        records.append(row)
        _log(f"  OK {cell_name}  vol={row['volume_um3']:.1f} um3  voxels={n_vox:,}")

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
    p.add_argument("mask_folder")
    p.add_argument("image_path")
    p.add_argument("output_csv")
    p.add_argument("channel_names", nargs="+")
    p.add_argument("--xy-pixel", type=float, default=None)
    p.add_argument("--z-step",   type=float, default=None)
    args = p.parse_args()
    measure_cells(args.mask_folder, args.image_path, args.output_csv,
                  args.channel_names, args.xy_pixel, args.z_step)

if __name__ == "__main__":
    _cli()
