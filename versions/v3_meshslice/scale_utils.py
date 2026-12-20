# Copyright (c) 2026 Suhrid Ghosh
# Licensed under the MIT License. See LICENSE for details.
# SPDX-License-Identifier: MIT
"""
scale_utils.py — detect the voxel scale for LimeSeg .ply files and their TIFF.

LimeSeg convention: ply x,y = pixel coords; ply z = slice_index * ZScale,
ZScale = z_step_um / xy_pixel_um.

Used by diagnose_pipeline.py and master_gui.py (no open3d needed).

detect_scale(ply, tif)          -> dict with everything that was found
resolve_scale(ply, tif, auto, xy, z, log) -> (xy_um, z_um, ZScale) to use

Auto priority:   ZScale  : LimeSegParams.xml  >  TIFF z/xy  >  0.162/1.0 default
                 xy, z   : TIFF calibration (missing one is derived from ZScale)
Manual:          xy, z as entered, ZScale = z / xy  (LimeSeg value only compared)
"""
from __future__ import annotations
import xml.etree.ElementTree as ET
from pathlib import Path
import tifffile

DEFAULT_XY, DEFAULT_Z = 0.162, 1.0
_UM = ("micron", "microns", "um", "\u00b5m", "\u03bcm")


def tif_voxel_size(tif_path) -> tuple[float | None, float | None]:
    """(xy_um, z_um) from ImageJ TIFF metadata; None where absent."""
    xy = z = None
    if not tif_path:
        return xy, z
    try:
        with tifffile.TiffFile(str(tif_path)) as tif:
            ij = tif.imagej_metadata or {}
            unit = str(ij.get("unit", "")).lower()
            tag = tif.pages[0].tags.get("XResolution")
            if tag is not None:
                n, d = tag.value
                if n and d:
                    size = d / n
                    xy = (size if unit in _UM else size / 1000.0 if unit == "nm"
                          else size * 1000.0 if unit == "mm" else None)
            if "spacing" in ij:
                z = abs(float(ij["spacing"]))
    except Exception:
        pass
    return xy, z


def limeseg_zscale(ply_path) -> tuple[float | None, Path | None]:
    """<ZScale> from LimeSegParams.xml next to the .ply (file or folder) or up to
    5 parent folders. Returns (value, xml_path)."""
    if not ply_path:
        return None, None
    p = Path(ply_path).expanduser().resolve()
    start = p.parent if p.suffix.lower() == ".ply" else p
    for d in [start, *start.parents][:6]:
        f = d / "LimeSegParams.xml"
        if f.exists():
            try:
                node = ET.parse(f).getroot().find(".//ZScale")
                if node is not None and node.text:
                    return float(node.text), f
            except Exception:
                pass
    return None, None


def detect_scale(ply_path, tif_path) -> dict:
    tif_xy, tif_z = tif_voxel_size(tif_path)
    lime, lime_file = limeseg_zscale(ply_path)
    xy, z, warn = tif_xy, tif_z, []
    if lime is not None:
        zscale, src = lime, "LimeSegParams.xml"
    elif xy and z:
        zscale, src = z / xy, "TIFF calibration"
    else:
        xy, z = xy or DEFAULT_XY, z or DEFAULT_Z
        zscale, src = z / xy, "DEFAULTS (nothing found)"
        warn.append("No TIFF calibration and no LimeSegParams.xml found — "
                    f"using defaults {DEFAULT_XY} / {DEFAULT_Z} um. Check these!")
    if xy and not z:
        z = zscale * xy
    if z and not xy:
        xy = z / zscale
    if tif_xy and tif_z and lime and abs(tif_z / tif_xy - lime) / lime > 0.02:
        warn.append(f"TIFF z/xy = {tif_z/tif_xy:.4f} but LimeSeg ZScale = {lime:.4f}")
    return dict(xy=float(xy), z=float(z), zscale=float(zscale), source=src,
                tif_xy=tif_xy, tif_z=tif_z, limeseg=lime, limeseg_file=lime_file,
                warnings=warn)


def describe(d: dict) -> str:
    s = (f"TIFF: xy={_f(d['tif_xy'])} um, z={_f(d['tif_z'])} um  |  "
         f"LimeSeg ZScale={_f(d['limeseg'])}\n"
         f"-> xy={d['xy']:.5f} um, z={d['z']:.5f} um, ZScale={d['zscale']:.4f}  "
         f"(ZScale from {d['source']})")
    for w in d["warnings"]:
        s += f"\n! WARNING: {w}"
    return s


def resolve_scale(ply_path, tif_path, auto=True, xy_pixel_um=None, z_step_um=None,
                  log=print) -> tuple[float, float, float]:
    d = detect_scale(ply_path, tif_path)
    if auto or not (xy_pixel_um and z_step_um):
        if not auto:
            log("  ! Manual scale requested but xy/z missing — falling back to auto.")
        log("Scale (auto): " + describe(d).replace("\n", "\n  "))
        return d["xy"], d["z"], d["zscale"]
    zscale = z_step_um / xy_pixel_um
    log(f"Scale (manual): xy={xy_pixel_um:.5f} um, z={z_step_um:.5f} um, ZScale={zscale:.4f}")
    if d["limeseg"] and abs(zscale - d["limeseg"]) / d["limeseg"] > 0.02:
        log(f"  ! WARNING: manual ZScale {zscale:.4f} differs from LimeSeg ZScale "
            f"{d['limeseg']:.4f} used during segmentation.")
    return float(xy_pixel_um), float(z_step_um), float(zscale)


def _f(v):
    return "—" if v is None else f"{v:.5g}"
