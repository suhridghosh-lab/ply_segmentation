# Copyright (c) 2026 Suhrid Ghosh
# Licensed under the MIT License. See LICENSE for details.
# SPDX-License-Identifier: MIT
"""
step2_voxelise.py (v3_meshslice) — Convert per-cell LimeSeg .ply meshes into binary 3D masks.

Coordinate convention (LimeSeg):
    ply x, y -> image pixel coordinates (pixel centres at integer values)
    ply z    -> (0-based slice index) * ZScale   [in XY-pixel units]
    ZScale   = z_step_um / xy_pixel_um   (stored as <ZScale> in LimeSegParams.xml)

Scale resolution (highest priority first):
    1. explicit zscale / xy_pixel_um / z_step_um arguments
    2. <ZScale> in LimeSegParams.xml found in the ply folder or a parent
    3. voxel size read from the TIF (ImageJ resolution tag + 'spacing')
    4. fallback defaults (0.162 um, 1.0 um)  -- only with a warning
A warning is printed if sources disagree by >2 %.

Method: for every image slice k the mesh is cut with the plane z = k*ZScale,
the cross-section outlines are rasterised (even-odd scanline fill) at
pixel centres. No intermediate surface-voxel shell and no hole-filling heuristics.

Output .npz keys (unchanged, compatible with step3/step4):
    mask, bbox_lo_zyx, bbox_hi_zyx, image_shape, xy_pixel_um, z_step_um
    + zscale

Dependencies: trimesh, numpy, tifffile  (no open3d needed)
"""
from __future__ import annotations
import argparse, traceback
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable
import numpy as np
import tifffile
import trimesh

_EPS_Z = 1e-3                   # nudge plane off exact vertex heights


# ── metadata helpers ─────────────────────────────────────────────────────────

def read_image_info(path: Path):
    """Return (Z, Y, X, xy_um|None, z_um|None) from a TIF."""
    with tifffile.TiffFile(str(path)) as tif:
        s = tif.series[0]
        axes, shape = s.axes.upper(), s.shape
        m = dict(zip(axes, shape))
        Z = int(m.get("Z", 1)); Y = int(m.get("Y", shape[-2])); X = int(m.get("X", shape[-1]))
        xy_um = z_um = None
        try:
            page = tif.pages[0]
            ij = tif.imagej_metadata or {}
            unit = str(ij.get("unit", "")).lower()
            if "XResolution" in page.tags:
                n, d = page.tags["XResolution"].value
                ppu = n / d if d else 0          # pixels per unit
                if ppu > 0:
                    size = 1.0 / ppu
                    if unit in ("micron", "um", "µm", "μm", "microns"):
                        xy_um = size
                    elif unit == "nm":
                        xy_um = size / 1000
                    elif unit == "mm":
                        xy_um = size * 1000
            if "spacing" in ij:
                z_um = abs(float(ij["spacing"]))
        except Exception:
            pass
    return Z, Y, X, xy_um, z_um


def find_limeseg_zscale(start: Path) -> float | None:
    start = Path(start).resolve()
    for d in [start, *start.parents][:6]:
        f = d / "LimeSegParams.xml"
        if f.exists():
            node = ET.parse(f).getroot().find(".//ZScale")
            if node is not None:
                return float(node.text)
    return None


def resolve_scale(ply_folder, image_path, xy_pixel_um, z_step_um, zscale, log):
    iZ, iY, iX, tif_xy, tif_z = read_image_info(Path(image_path))
    lime = find_limeseg_zscale(Path(ply_folder))
    log(f"Scale sources: TIF xy={tif_xy} um, z={tif_z} um | LimeSeg ZScale={lime}")

    xy = xy_pixel_um or tif_xy
    zs = z_step_um or tif_z
    if zscale is None:
        if lime is not None:
            zscale = lime
        elif xy and zs:
            zscale = zs / xy
        else:
            xy, zs = xy or 0.162, zs or 1.0
            zscale = zs / xy
            log("  ! WARNING: no scale found in TIF or LimeSegParams.xml — using defaults.")
    if tif_xy and tif_z and lime and abs(tif_z / tif_xy - lime) / lime > 0.02:
        log(f"  ! WARNING: TIF scale gives ZScale={tif_z/tif_xy:.3f} but LimeSeg used "
            f"{lime:.3f}. Using {zscale:.3f}.")
    # make um sizes self-consistent with the ZScale actually used
    if xy and not zs:  zs = zscale * xy
    if zs and not xy:  xy = zs / zscale
    xy = xy or 0.162
    zs = zs or zscale * xy
    log(f"Using xy={xy:.5f} um  z={zs:.5f} um  ZScale={zscale:.4f}")
    return (iZ, iY, iX), float(xy), float(zs), float(zscale)


# ── geometry ─────────────────────────────────────────────────────────────────

def _load_mesh(p: Path) -> trimesh.Trimesh | None:
    m = trimesh.load(str(p), force="mesh", process=False)
    if isinstance(m, trimesh.Scene):
        g = [x for x in m.geometry.values() if isinstance(x, trimesh.Trimesh)]
        m = trimesh.util.concatenate(g) if g else None
    return None if (m is None or m.is_empty or len(m.faces) == 0) else m


def _slice_mask(mesh, z_ply, x0, y0, ny, nx, stats=None):
    """Even-odd scanline fill of the mesh cross-section at z_ply.
    Returns a (ny, nx) bool crop whose pixel (0,0) is image pixel (y0, x0).
    Pixel centres sit at integer coordinates."""
    out = np.zeros((ny, nx), bool)
    segs = trimesh.intersections.mesh_plane(
        mesh, [0, 0, 1.0], [0, 0, z_ply], return_faces=False)
    if segs is None or len(segs) == 0:
        return out
    px = segs[:, 0, 0] - x0; py = segs[:, 0, 1] - y0
    qx = segs[:, 1, 0] - x0; qy = segs[:, 1, 1] - y0
    ys = np.arange(ny, dtype=np.float64)
    cross = (py[:, None] <= ys) != (qy[:, None] <= ys)          # (n_seg, ny)
    dy = qy - py
    dy[dy == 0] = np.inf
    xint = px[:, None] + (ys - py[:, None]) * ((qx - px) / dy)[:, None]
    for r in range(ny):
        xs = np.sort(xint[cross[:, r], r])
        if len(xs) < 2:
            continue
        if len(xs) % 2:                        # open / non-manifold outline
            if stats is not None: stats["odd_rows"] += 1
            xs = xs[[0, -1]]                   # fall back to outer span
        for a, b in zip(xs[0::2], xs[1::2]):
            i0 = max(int(np.ceil(a)), 0); i1 = min(int(np.ceil(b)), nx)
            if i1 > i0:
                out[r, i0:i1] = True
    return out


def _voxelise_one(ply_path, shape_zyx, zscale, log):
    img_Z, img_Y, img_X = shape_zyx
    mesh = _load_mesh(ply_path)
    if mesh is None:
        log("    ! Empty mesh — skipping."); return None
    lo, hi = mesh.vertices.min(0), mesh.vertices.max(0)
    log(f"    PLY X:{lo[0]:.1f}-{hi[0]:.1f}  Y:{lo[1]:.1f}-{hi[1]:.1f}  "
        f"Z:{lo[2]:.1f}-{hi[2]:.1f} (px-units) -> slices {lo[2]/zscale:.1f}-{hi[2]/zscale:.1f}"
        f"{'' if mesh.is_watertight else '  [mesh not watertight]'}")

    x0 = max(int(np.floor(lo[0])), 0);  x1 = min(int(np.ceil(hi[0])), img_X - 1)
    y0 = max(int(np.floor(lo[1])), 0);  y1 = min(int(np.ceil(hi[1])), img_Y - 1)
    z0 = max(int(np.ceil(lo[2] / zscale)), 0)
    z1 = min(int(np.floor(hi[2] / zscale)), img_Z - 1)
    if x1 < x0 or y1 < y0 or z1 < z0:
        log("    ! Mesh outside image bounds — skipping."); return None

    ny, nx = y1 - y0 + 1, x1 - x0 + 1
    mask = np.zeros((z1 - z0 + 1, ny, nx), bool)
    stats = {"odd_rows": 0}
    for k in range(z0, z1 + 1):
        mask[k - z0] = _slice_mask(mesh, k * zscale + _EPS_Z, x0, y0, ny, nx, stats)
    if stats["odd_rows"]:
        log(f"    ! {stats['odd_rows']} scanlines had an unclosed outline (outer span used)")

    n = int(mask.sum())
    if n == 0:
        log("    ! Mask empty — skipping."); return None
    if mesh.is_watertight:
        exp = abs(mesh.volume) / zscale
        log(f"    voxels={n:,}  mesh-volume/ZScale={exp:,.0f}  ({100*(n-exp)/exp:+.2f}%)")
    else:
        log(f"    voxels={n:,}")
    return (mask, np.array([z0, y0, x0], np.int64), np.array([z1, y1, x1], np.int64))


# ── public API (signature kept compatible with master_gui) ───────────────────

def voxelise_cells(
    ply_folder: str | Path,
    image_path: str | Path,
    output_mask_folder: str | Path,
    xy_pixel_um: float | None = None,
    z_step_um: float | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
    zscale: float | None = None,
) -> list[Path]:
    ply_folder = Path(ply_folder).expanduser().resolve()
    out_dir    = Path(output_mask_folder).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ply_files = sorted(ply_folder.rglob("*.ply"))
    if not ply_files:
        raise FileNotFoundError(f"No .ply files found under: {ply_folder}")

    def _log(msg):
        print(msg)
        if progress_callback: progress_callback(0, 0, msg)

    shape, xy, zs, zscale = resolve_scale(ply_folder, image_path,
                                          xy_pixel_um, z_step_um, zscale, _log)
    _log(f"Image: Z={shape[0]} Y={shape[1]} X={shape[2]}")
    image_shape = np.array(shape, np.int64)

    saved, skipped = [], 0
    for i, p in enumerate(ply_files):
        name = "_".join(p.relative_to(ply_folder).with_suffix("").parts)
        if progress_callback:
            progress_callback(i, len(ply_files), f"[{i+1}/{len(ply_files)}] {name}")
        _log(f"  * {name}")
        try:
            res = _voxelise_one(p, shape, zscale, _log)
        except Exception:
            _log(f"  X {name}:\n{traceback.format_exc()}"); skipped += 1; continue
        if res is None:
            skipped += 1; continue
        mask, lo, hi = res
        out = out_dir / f"{name}_mask.npz"
        np.savez_compressed(out, mask=mask, bbox_lo_zyx=lo, bbox_hi_zyx=hi,
                            image_shape=image_shape, xy_pixel_um=np.float64(xy),
                            z_step_um=np.float64(zs), zscale=np.float64(zscale))
        saved.append(out); _log(f"  OK {name}")

    if progress_callback:
        progress_callback(len(ply_files), len(ply_files),
                          f"Done — {len(saved)} saved, {skipped} skipped.")
    return saved


def _cli():
    p = argparse.ArgumentParser()
    p.add_argument("ply_folder"); p.add_argument("image_path"); p.add_argument("output_mask_folder")
    p.add_argument("--xy-pixel", type=float, default=None, help="um/px (default: from TIF)")
    p.add_argument("--z-step", type=float, default=None, help="um (default: from TIF)")
    p.add_argument("--zscale", type=float, default=None,
                   help="override ZScale (default: LimeSegParams.xml, else z_step/xy_pixel)")
    a = p.parse_args()
    voxelise_cells(a.ply_folder, a.image_path, a.output_mask_folder,
                   a.xy_pixel, a.z_step, zscale=a.zscale)

if __name__ == "__main__":
    _cli()
