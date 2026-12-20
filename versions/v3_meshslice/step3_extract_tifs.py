# Copyright (c) 2026 Suhrid Ghosh
# Licensed under the MIT License. See LICENSE for details.
# SPDX-License-Identifier: MIT
"""
step3_extract_tifs.py — Extract per-cell per-channel Z-stack TIFs.

Reads bbox masks from step 2, places them into full-size volumes,
and saves one ImageJ-compatible ZYX TIF per channel per cell.

Output: output_folder/{cell_name}/{cell_name}_{channel}.tif
        Shape: (Z, Y, X) — same Z,Y,X as source image.

Dependencies: numpy, tifffile
"""
from __future__ import annotations
import argparse
from pathlib import Path
from typing import Callable
import numpy as np
import tifffile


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


def get_channel_count(image_path: str | Path) -> int:
    with tifffile.TiffFile(str(image_path)) as tif:
        axes  = tif.series[0].axes.upper()
        shape = tif.series[0].shape
    return int(shape[axes.index("C")]) if "C" in axes else 1


def extract_and_save(
    mask_folder: str | Path,
    image_path: str | Path,
    output_folder: str | Path,
    channel_names: list[str],
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> list[Path]:
    mask_folder   = Path(mask_folder).expanduser().resolve()
    image_path    = Path(image_path).expanduser().resolve()
    output_folder = Path(output_folder).expanduser().resolve()
    output_folder.mkdir(parents=True, exist_ok=True)

    mask_files = sorted(mask_folder.rglob("*_mask.npz"))
    if not mask_files:
        raise FileNotFoundError(f"No *_mask.npz files under: {mask_folder}")

    def _log(msg):
        print(msg)
        if progress_callback:
            progress_callback(0, 0, msg)

    if progress_callback:
        progress_callback(0, len(mask_files), "Loading hyperstack...")
    _log(f"Loading: {image_path.name}")

    image = _load_czyx(image_path)   # (C, Z, Y, X)
    C, Z, Y, X = image.shape
    _log(f"Image: C={C} Z={Z} Y={Y} X={X} dtype={image.dtype}")

    if len(channel_names) != C:
        raise ValueError(f"{len(channel_names)} channel names but image has {C} channels.")

    saved, skipped = [], 0

    for i, npz_path in enumerate(mask_files):
        cell_name = npz_path.stem.replace("_mask", "")
        if progress_callback:
            progress_callback(i, len(mask_files), f"[{i+1}/{len(mask_files)}] {cell_name}")

        try:
            npz = np.load(str(npz_path))
        except Exception as exc:
            _log(f"  X {cell_name}: load failed — {exc}")
            skipped += 1
            continue

        if "mask" not in npz or "bbox_lo_zyx" not in npz:
            _log(f"  X {cell_name}: missing keys {list(npz.keys())} — skipping.")
            skipped += 1
            continue

        mask_crop = npz["mask"].astype(bool)   # (nz, ny, nx)
        lo = npz["bbox_lo_zyx"]
        zmin, ymin, xmin = int(lo[0]), int(lo[1]), int(lo[2])
        nz, ny, nx = mask_crop.shape

        # Clip to image bounds
        z_end = min(zmin + nz, Z)
        y_end = min(ymin + ny, Y)
        x_end = min(xmin + nx, X)
        mc = mask_crop[:z_end-zmin, :y_end-ymin, :x_end-xmin]

        if mc.sum() == 0:
            _log(f"  ! {cell_name}: empty mask — skipping.")
            skipped += 1
            continue

        _log(f"  * {cell_name}: Z={zmin}-{z_end} Y={ymin}-{y_end} "
             f"X={xmin}-{x_end} voxels={mc.sum():,}")

        # Build full-size boolean mask
        full_mask = np.zeros((Z, Y, X), dtype=bool)
        full_mask[zmin:z_end, ymin:y_end, xmin:x_end] = mc

        cell_dir = output_folder / cell_name
        cell_dir.mkdir(exist_ok=True)

        for ch_idx, ch_name in enumerate(channel_names):
            ch_out = image[ch_idx].copy()   # (Z, Y, X)
            ch_out[~full_mask] = 0

            out_tif = cell_dir / f"{cell_name}_{ch_name}.tif"
            # Write as a proper ZYX ImageJ stack (not slice by slice)
            tifffile.imwrite(
                str(out_tif),
                ch_out,                        # (Z, Y, X)
                imagej=True,
                metadata={"axes": "ZYX"},
            )
            saved.append(out_tif)

        _log(f"  OK {cell_name}")

    if progress_callback:
        progress_callback(len(mask_files), len(mask_files),
            f"Done — {len(saved)} TIF(s), {skipped} skipped.")
    return saved


def _cli():
    p = argparse.ArgumentParser()
    p.add_argument("mask_folder")
    p.add_argument("image_path")
    p.add_argument("output_folder")
    p.add_argument("channel_names", nargs="+")
    args = p.parse_args()
    extract_and_save(args.mask_folder, args.image_path,
                     args.output_folder, args.channel_names)

if __name__ == "__main__":
    _cli()
