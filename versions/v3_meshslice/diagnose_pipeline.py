# Copyright (c) 2026 Suhrid Ghosh
# Licensed under the MIT License. See LICENSE for details.
# SPDX-License-Identifier: MIT
"""
diagnose_pipeline.py — Visual coordinate alignment check.

Compares PLY bounding box, mask placement, and output TIF against the
source image using XY, XZ, YZ max-projections.

Output: 3x3 panel PNG showing alignment at each pipeline stage.

Scale (this version): auto-detected by default from the TIFF calibration and
LimeSegParams.xml (via scale_utils.py), or entered manually (xy_pixel_um + z_step_um,
auto_scale=False). The ZScale stored in the mask .npz by Step 2 is compared and a
mismatch is reported.

Dependencies: open3d, numpy, tifffile, matplotlib, opencv-python
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import tifffile
import open3d as o3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scale_utils import resolve_scale


# ── helpers ──────────────────────────────────────────────────────────────────

def _load_czyx(path: Path) -> np.ndarray:
    """Load any TIFF and return (C, Z, Y, X). Handles missing Z gracefully."""
    with tifffile.TiffFile(str(path)) as tif:
        data = tif.asarray()
        axes = tif.series[0].axes.upper() if tif.series else ""

    if "T" in axes:
        data = np.take(data, 0, axis=axes.index("T"))
        axes = axes.replace("T", "")
    if "C" not in axes:
        data = data[np.newaxis]; axes = "C" + axes

    # If Z is missing, treat as single-slice
    if "Z" not in axes:
        # Insert Z axis after C
        c_idx = axes.index("C")
        data  = np.expand_dims(data, axis=c_idx + 1)
        axes  = axes[:c_idx+1] + "Z" + axes[c_idx+1:]

    for ax in "ZYX":
        if ax not in axes:
            raise ValueError(f"Cannot normalise '{axes}' to CZYX — missing '{ax}'.")
    return np.transpose(data, [axes.index(a) for a in "CZYX"])


def _norm(v: np.ndarray) -> np.ndarray:
    lo, hi = float(v.min()), float(v.max())
    if hi == lo:
        return np.zeros_like(v, dtype=np.float32)
    return (v.astype(np.float32) - lo) / (hi - lo)


def _load_mask(npz_path: Path):
    """Return (mask_crop, zmin, ymin, xmin, nz, ny, nx)."""
    npz = np.load(str(npz_path))
    mask = npz["mask"].astype(bool)

    if "bbox_lo_zyx" in npz:
        lo = npz["bbox_lo_zyx"]
        zmin, ymin, xmin = int(lo[0]), int(lo[1]), int(lo[2])
    else:
        # Legacy full-size format
        zz, yy, xx = np.where(mask)
        if len(zz) == 0:
            raise ValueError("Mask is entirely empty.")
        zmin, ymin, xmin = int(zz.min()), int(yy.min()), int(xx.min())
        zmax, ymax, xmax = int(zz.max()), int(yy.max()), int(xx.max())
        mask = mask[zmin:zmax+1, ymin:ymax+1, xmin:xmax+1]

    nz, ny, nx = mask.shape
    return mask, zmin, ymin, xmin, nz, ny, nx


# ── core ─────────────────────────────────────────────────────────────────────

def diagnose(
    ply_path: str | Path,
    mask_path: str | Path,
    source_path: str | Path,
    output_path: str | Path,
    channel: int = 0,
    xy_pixel_um: float | None = None,
    z_step_um: float | None = None,
    save_path: str | Path = "diagnosis.png",
    log=print,
    auto_scale: bool = True,
) -> None:
    ply_path    = Path(ply_path)
    mask_path   = Path(mask_path)
    source_path = Path(source_path)
    output_path = Path(output_path)
    save_path   = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    log("\n=== SCALE ===")
    xy_pixel_um, z_step_um, ZScale = resolve_scale(
        ply_path, source_path, auto_scale, xy_pixel_um, z_step_um, log=log)
    try:
        _npz = np.load(str(mask_path))
        if "zscale" in _npz:
            m_zs = float(_npz["zscale"])
        elif "xy_pixel_um" in _npz and "z_step_um" in _npz:
            m_zs = float(_npz["z_step_um"]) / float(_npz["xy_pixel_um"])
        else:
            m_zs = None
        if m_zs is not None:
            flag = "OK" if abs(m_zs - ZScale) / ZScale <= 0.02 else \
                   "*** MISMATCH: mask was made with a different scale ***"
            log(f"  mask .npz ZScale = {m_zs:.4f}   {flag}")
    except Exception:
        pass

    # ── PLY ──────────────────────────────────────────────────────────
    log("\n=== PLY ===")
    pcd   = o3d.io.read_point_cloud(str(ply_path))
    mesh  = o3d.io.read_triangle_mesh(str(ply_path))
    pts   = np.asarray(pcd.points)
    if len(pts) == 0:
        raise ValueError(f"PLY has no points: {ply_path}")

    P_min, P_max, P_cen = pts.min(0), pts.max(0), pts.mean(0)
    vg_origin = np.asarray(
        o3d.geometry.VoxelGrid.create_from_triangle_mesh(mesh, voxel_size=1).origin
    )

    ply_x = (P_min[0], P_max[0])
    ply_y = (P_min[1], P_max[1])
    ply_z = (P_min[2] / ZScale, P_max[2] / ZScale)   # in slices

    log(f"  x (col):       {ply_x[0]:.1f} – {ply_x[1]:.1f}  cen={P_cen[0]:.1f}")
    log(f"  y (row):       {ply_y[0]:.1f} – {ply_y[1]:.1f}  cen={P_cen[1]:.1f}")
    log(f"  z (px-units):  {P_min[2]:.1f} – {P_max[2]:.1f}  "
        f"-> slices {ply_z[0]:.1f}–{ply_z[1]:.1f}  (ZScale={ZScale:.4f})")
    log(f"  vg.origin: {vg_origin}   P_min-origin: {P_min - vg_origin}")

    # ── MASK ─────────────────────────────────────────────────────────
    log("\n=== MASK ===")
    mask_crop, mz, my, mx, nz, ny, nx = _load_mask(mask_path)
    zz, yy, xx = np.where(mask_crop)
    cz = float((zz+mz).mean()); cy = float((yy+my).mean()); cx = float((xx+mx).mean())

    log(f"  bbox_lo (Z,Y,X): {mz}, {my}, {mx}")
    log(f"  crop shape:      nz={nz} ny={ny} nx={nx}")
    log(f"  centroid:        X={cx:.1f}  Y={cy:.1f}  Z={cz:.1f}")
    log(f"  voxels:          {mask_crop.sum():,} / {mask_crop.size:,}")
    log(f"\n  Offsets vs PLY centroid:")
    log(f"  X: {cx:.1f} vs {P_cen[0]:.1f}  diff={cx-P_cen[0]:+.1f} px")
    log(f"  Y: {cy:.1f} vs {P_cen[1]:.1f}  diff={cy-P_cen[1]:+.1f} px")
    log(f"  Z: {cz:.1f} vs {P_cen[2]/ZScale:.1f}  diff={cz-P_cen[2]/ZScale:+.1f} slices")

    # ── SOURCE ───────────────────────────────────────────────────────
    log("\n=== SOURCE IMAGE ===")
    source = _load_czyx(source_path)
    C, Z, Y, X = source.shape
    log(f"  Shape (C,Z,Y,X): {C},{Z},{Y},{X}")
    if channel >= C:
        raise ValueError(f"channel={channel} but image only has {C} channel(s).")
    src = source[channel].astype(np.float32)

    # ── OUTPUT TIF ───────────────────────────────────────────────────
    log("\n=== OUTPUT TIF ===")
    out_data = _load_czyx(output_path)
    log(f"  Loaded shape (C,Z,Y,X): {out_data.shape}")
    out_ch = out_data[0].astype(np.float32)   # single-channel output file
    nz_px  = out_ch > 0
    if nz_px.any():
        oz, oy, ox = np.where(nz_px)
        log(f"  Non-zero centroid: X={ox.mean():.1f}  Y={oy.mean():.1f}  Z={oz.mean():.1f}")
        log(f"  Non-zero bbox:     X={ox.min()}-{ox.max()}  "
            f"Y={oy.min()}-{oy.max()}  Z={oz.min()}-{oz.max()}")
    else:
        log("  *** Output TIF is entirely zero ***")

    # ── Build full-size mask for projections ─────────────────────────
    z_end = min(mz+nz, Z); y_end = min(my+ny, Y); x_end = min(mx+nx, X)
    mc    = mask_crop[:z_end-mz, :y_end-my, :x_end-mx]
    full  = np.zeros((Z, Y, X), dtype=bool)
    full[mz:z_end, my:y_end, mx:x_end] = mc

    # ── FIGURE ───────────────────────────────────────────────────────
    def proj_xy(v): return _norm(v.max(axis=0))
    def proj_xz(v): return _norm(v.max(axis=1))
    def proj_yz(v): return _norm(v.max(axis=2))

    fig, axs = plt.subplots(3, 3, figsize=(15, 12))
    fig.suptitle(f"Diagnosis | {ply_path.name} | ch={channel} | "
                 f"ZScale={ZScale:.3f}", fontsize=11, fontweight="bold")

    def rect(ax, x0, y0, w, h, color, ls="-"):
        ax.add_patch(mpatches.Rectangle(
            (x0, y0), w, h, edgecolor=color, facecolor="none",
            linewidth=1.8, linestyle=ls))

    def overlay(ax, bg, fg, cmap, title, xlabel="", ylabel=""):
        ax.imshow(bg, cmap="magma", origin="upper")
        ax.imshow(fg, cmap=cmap,   origin="upper", alpha=0.55)
        ax.set_title(title, fontsize=8)
        if xlabel: ax.set_xlabel(xlabel, fontsize=7)
        if ylabel: ax.set_ylabel(ylabel, fontsize=7)

    # Row 0: source + PLY box (red) + mask box (cyan)
    s_xy = proj_xy(src); s_xz = proj_xz(src); s_yz = proj_yz(src)
    ax = axs[0,0]; ax.imshow(s_xy, cmap="magma", origin="upper"); ax.axis("off")
    rect(ax, ply_x[0], ply_y[0], ply_x[1]-ply_x[0], ply_y[1]-ply_y[0], "red")
    rect(ax, mx, my, nx, ny, "cyan", "--")
    ax.set_title("Source XY\nred=PLY  cyan=mask", fontsize=8)
    ax.legend(handles=[mpatches.Patch(ec="red",  fc="none", label="PLY"),
                        mpatches.Patch(ec="cyan", fc="none", label="Mask")],
              fontsize=6, loc="upper right")

    ax = axs[0,1]; ax.imshow(s_xz, cmap="magma", origin="upper", aspect="auto")
    rect(ax, ply_x[0], ply_z[0], ply_x[1]-ply_x[0], ply_z[1]-ply_z[0], "red")
    rect(ax, mx, mz, nx, nz, "cyan", "--")
    ax.set_title("Source XZ", fontsize=8)
    ax.set_xlabel("X (col)", fontsize=7); ax.set_ylabel("Z (slice)", fontsize=7)

    ax = axs[0,2]; ax.imshow(s_yz, cmap="magma", origin="upper", aspect="auto")
    rect(ax, ply_y[0], ply_z[0], ply_y[1]-ply_y[0], ply_z[1]-ply_z[0], "red")
    rect(ax, my, mz, ny, nz, "cyan", "--")
    ax.set_title("Source YZ", fontsize=8)
    ax.set_xlabel("Y (row)", fontsize=7); ax.set_ylabel("Z (slice)", fontsize=7)

    # Row 1: mask (green) on source
    m_xy = proj_xy(full.astype(np.float32))
    m_xz = proj_xz(full.astype(np.float32))
    m_yz = proj_yz(full.astype(np.float32))
    overlay(axs[1,0], s_xy, m_xy, "Greens", "Mask XY on source")
    axs[1,0].axis("off")
    overlay(axs[1,1], s_xz, m_xz, "Greens", "Mask XZ on source", "X","Z (slice)")
    overlay(axs[1,2], s_yz, m_yz, "Greens", "Mask YZ on source", "Y","Z (slice)")

    # Row 2: output (blue) on source
    overlay(axs[2,0], s_xy, proj_xy(out_ch), "Blues", "Output XY on source")
    axs[2,0].axis("off")
    overlay(axs[2,1], s_xz, proj_xz(out_ch), "Blues", "Output XZ on source", "X","Z (slice)")
    overlay(axs[2,2], s_yz, proj_yz(out_ch), "Blues", "Output YZ on source", "Y","Z (slice)")

    plt.tight_layout()
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close()
    log(f"\nSaved -> {save_path}")
    log("Row 0: source + PLY (red) + mask (cyan) bounding boxes")
    log("Row 1: mask (green) on source — should cover the bright cell")
    log("Row 2: output TIF (blue) on source — should match row 1")


# ── GUI wrapper ───────────────────────────────────────────────────────────────

def run_diagnosis(
    ply_path: str,
    mask_path: str,
    source_path: str,
    output_path: str,
    channel: int = 0,
    xy_pixel_um: float | None = None,
    z_step_um: float | None = None,
    save_path: str = "diagnosis.png",
    progress_callback=None,
    auto_scale: bool = True,
) -> None:
    def _log(msg):
        print(msg)
        if progress_callback:
            progress_callback(0, 0, msg)

    if progress_callback:
        progress_callback(0, 4, "Starting diagnosis...")

    diagnose(ply_path=ply_path, mask_path=mask_path,
             source_path=source_path, output_path=output_path,
             channel=channel, xy_pixel_um=xy_pixel_um,
             z_step_um=z_step_um, save_path=save_path, log=_log,
             auto_scale=auto_scale)

    if progress_callback:
        progress_callback(4, 4, f"Done -> {save_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _cli():
    p = argparse.ArgumentParser()
    p.add_argument("--ply",      required=True)
    p.add_argument("--mask",     required=True)
    p.add_argument("--source",   required=True)
    p.add_argument("--output",   required=True)
    p.add_argument("--channel",  type=int,   default=0)
    p.add_argument("--xy-pixel", type=float, default=None,
                   help="manual XY pixel size in um (use with --z-step)")
    p.add_argument("--z-step",   type=float, default=None,
                   help="manual Z step in um (use with --xy-pixel)")
    p.add_argument("--save",     default="diagnosis.png")
    args = p.parse_args()
    diagnose(ply_path=args.ply, mask_path=args.mask,
             source_path=args.source, output_path=args.output,
             channel=args.channel, xy_pixel_um=args.xy_pixel,
             z_step_um=args.z_step, save_path=args.save,
             auto_scale=not (args.xy_pixel and args.z_step))

if __name__ == "__main__":
    _cli()
