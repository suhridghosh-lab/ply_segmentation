"""
step2_voxelise.py — Voxelise per-cell .ply meshes into binary 3D masks.

PLY coordinate convention (LimeSeg):
  x, y  ->  image pixel indices
  z     ->  position in XY pixel units (NOT µm, NOT slices)

Z conversion:  z_slice = ply_z / ZScale
               ZScale  = z_step_um / xy_pixel_um  (e.g. 1.0/0.162 = 6.17)

Filling: slice-by-slice in Z using cv2 (matches reference get_filled_3D).

Output .npz keys:
    mask        : bool (nz, ny, nx)  tight bbox crop
    bbox_lo_zyx : int[3] (zmin, ymin, xmin)
    bbox_hi_zyx : int[3] (zmax, ymax, xmax)
    image_shape : int[3] (Z, Y, X)
    xy_pixel_um : float
    z_step_um   : float

Dependencies: open3d, numpy, opencv-python, tifffile
"""
from __future__ import annotations
import argparse
import traceback
from pathlib import Path
from typing import Callable

import numpy as np
import cv2          # module-level — _fill_slice/_fill_3d need it in global scope
import tifffile
# open3d imported lazily inside _voxelise_one (slow to initialise)


# ─────────────────────────────────────────────────────────────────────────────
def _image_shape_zyx(path: Path) -> tuple[int, int, int]:
    with tifffile.TiffFile(str(path)) as tif:
        axes  = tif.series[0].axes.upper()
        shape = tif.series[0].shape
    m = dict(zip(axes, shape))
    return (int(m.get("Z", 1)),
            int(m.get("Y", shape[-2])),
            int(m.get("X", shape[-1])))


def _fill_slice(s: np.ndarray) -> np.ndarray:
    """Fill contours in a single binary 2D slice."""
    u = s.astype(np.uint8)
    contours, _ = cv2.findContours(u, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(u)
    cv2.drawContours(mask, contours, -1, 255, thickness=cv2.FILLED)
    return cv2.bitwise_or(u, mask).astype(bool)


def _fill_3d(shell: np.ndarray) -> np.ndarray:
    """Fill shell slice-by-slice in Z — matches reference get_filled_3D."""
    filled = np.zeros(shell.shape, dtype=bool)
    for z in range(shell.shape[0]):
        filled[z] = _fill_slice(shell[z])
    return filled


# ─────────────────────────────────────────────────────────────────────────────
def _voxelise_one(
    ply_path: Path,
    img_Z: int, img_Y: int, img_X: int,
    xy_pixel_um: float,
    z_step_um: float,
    log,
):
    """
    Voxelise one PLY file. Returns (mask, bbox_lo_zyx, bbox_hi_zyx) or None.

    Z conversion:
        ZScale   = z_step_um / xy_pixel_um
        z_slice  = ply_z / ZScale
    """
    import open3d as o3d   # lazy import — open3d init is slow

    ZScale = z_step_um / xy_pixel_um

    pcd  = o3d.io.read_point_cloud(str(ply_path))
    mesh = o3d.io.read_triangle_mesh(str(ply_path))
    pts  = np.asarray(pcd.points)

    if len(pts) == 0:
        log("    ! Empty point cloud — skipping.")
        return None

    P_min = pts.min(axis=0)
    P_max = pts.max(axis=0)

    log(f"    PLY  X:{P_min[0]:.1f}-{P_max[0]:.1f}px  "
        f"Y:{P_min[1]:.1f}-{P_max[1]:.1f}px  "
        f"Z:{P_min[2]:.1f}-{P_max[2]:.1f}px-units  "
        f"-> slices {P_min[2]/ZScale:.1f}-{P_max[2]/ZScale:.1f}")

    # Scale mesh vertices to voxel/slice space BEFORE voxelising.
    # This prevents open3d building a huge voxel grid in PLY z-unit space.
    # e.g. Z: 107-334 PLY units / ZScale=4.63 → 23-72 slices (49 deep, not 227).
    verts_scaled = np.asarray(mesh.vertices).copy().astype(np.float64)
    verts_scaled[:, 2] /= ZScale                    # z: PLY units → slice indices
    # Build scaled mesh explicitly (avoids deepcopy which is unreliable on o3d objects)
    mesh_scaled = o3d.geometry.TriangleMesh()
    mesh_scaled.vertices  = o3d.utility.Vector3dVector(verts_scaled)
    mesh_scaled.triangles = mesh.triangles

    vg     = o3d.geometry.VoxelGrid.create_from_triangle_mesh(mesh_scaled, voxel_size=1)
    voxels = vg.get_voxels()
    if not voxels:
        log("    ! No voxels produced — skipping.")
        return None

    # Use vg.origin (the true grid origin) rather than P_min_s to avoid
    # the half-voxel offset that open3d may apply when snapping to grid.
    origin = np.asarray(vg.origin)   # (x_orig, y_orig, z_slice_orig)

    idx   = np.stack([vx.grid_index for vx in voxels])   # (N, 3) relative
    abs_x = (idx[:, 0] + origin[0]).round().astype(np.int64)   # pixel col
    abs_y = (idx[:, 1] + origin[1]).round().astype(np.int64)   # pixel row
    abs_z = (idx[:, 2] + origin[2]).round().astype(np.int64)   # slice index

    valid = ((abs_x >= 0) & (abs_x < img_X) &
             (abs_y >= 0) & (abs_y < img_Y) &
             (abs_z >= 0) & (abs_z < img_Z))
    abs_x, abs_y, abs_z = abs_x[valid], abs_y[valid], abs_z[valid]

    if len(abs_x) == 0:
        log("    ! All voxels outside image bounds — skipping.")
        return None

    xmin, xmax = int(abs_x.min()), int(abs_x.max())
    ymin, ymax = int(abs_y.min()), int(abs_y.max())
    zmin, zmax = int(abs_z.min()), int(abs_z.max())

    shell = np.zeros((zmax - zmin + 1,
                      ymax - ymin + 1,
                      xmax - xmin + 1), dtype=np.uint8)
    shell[abs_z - zmin, abs_y - ymin, abs_x - xmin] = 1

    log(f"    bbox (nz,ny,nx)={shell.shape}  surface={shell.sum():,}")

    mask = _fill_3d(shell)
    log(f"    filled={mask.sum():,} ({100 * mask.sum() / mask.size:.1f}%)")

    bbox_lo = np.array([zmin, ymin, xmin], dtype=np.int64)
    bbox_hi = np.array([zmax, ymax, xmax], dtype=np.int64)
    return mask, bbox_lo, bbox_hi


# ─────────────────────────────────────────────────────────────────────────────
def voxelise_cells(
    ply_folder: str | Path,
    image_path: str | Path,
    output_mask_folder: str | Path,
    xy_pixel_um: float = 0.162,
    z_step_um: float = 1.0,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> list[Path]:
    """
    Voxelise every .ply found recursively under ply_folder.

    Parameters
    ----------
    xy_pixel_um : physical XY pixel size in µm  (e.g. 0.162)
    z_step_um   : physical Z step in µm          (e.g. 1.0)
    ZScale = z_step_um / xy_pixel_um converts PLY z → slice index.
    """
    ply_folder         = Path(ply_folder).expanduser().resolve()
    output_mask_folder = Path(output_mask_folder).expanduser().resolve()
    output_mask_folder.mkdir(parents=True, exist_ok=True)

    ply_files = sorted(ply_folder.rglob("*.ply"))
    if not ply_files:
        raise FileNotFoundError(f"No .ply files found under: {ply_folder}")

    if progress_callback:
        progress_callback(0, len(ply_files), "Reading image dimensions...")

    img_Z, img_Y, img_X = _image_shape_zyx(Path(image_path))
    image_shape = np.array([img_Z, img_Y, img_X], dtype=np.int64)
    ZScale = z_step_um / xy_pixel_um

    print(f"Image: Z={img_Z}  Y={img_Y}  X={img_X}")
    print(f"ZScale = {z_step_um} / {xy_pixel_um} = {ZScale:.4f}")
    print(f"z_slice = ply_z / {ZScale:.4f}")

    def _log(msg: str) -> None:
        print(msg)
        if progress_callback:
            progress_callback(0, 0, msg)

    total = len(ply_files)
    saved: list[Path] = []
    skipped = 0

    for i, ply_path in enumerate(ply_files):
        cell_name = "_".join(
            ply_path.relative_to(ply_folder).with_suffix("").parts
        )
        if progress_callback:
            progress_callback(i, total,
                f"[{i+1}/{total}] {ply_path.relative_to(ply_folder)}")
        _log(f"  * {cell_name}")

        try:
            result = _voxelise_one(
                ply_path, img_Z, img_Y, img_X,
                xy_pixel_um, z_step_um, _log,
            )
        except Exception:
            _log(f"  X {cell_name}:\n{traceback.format_exc()}")
            skipped += 1
            continue

        if result is None:
            skipped += 1
            continue

        mask, bbox_lo, bbox_hi = result
        out_path = output_mask_folder / f"{cell_name}_mask.npz"
        np.savez_compressed(
            out_path,
            mask=mask,
            bbox_lo_zyx=bbox_lo,
            bbox_hi_zyx=bbox_hi,
            image_shape=image_shape,
            xy_pixel_um=np.float64(xy_pixel_um),
            z_step_um=np.float64(z_step_um),
        )
        saved.append(out_path)
        _log(f"  OK {cell_name} -> {out_path.name}")

    if progress_callback:
        progress_callback(total, total,
            f"Done — {len(saved)} saved, {skipped} skipped.")
    return saved


# ─────────────────────────────────────────────────────────────────────────────
def _cli() -> None:
    p = argparse.ArgumentParser(
        description="Voxelise per-cell .ply files into binary masks (.npz)."
    )
    p.add_argument("ply_folder")
    p.add_argument("image_path")
    p.add_argument("output_mask_folder")
    p.add_argument("--xy-pixel", type=float, default=0.162,
                   help="XY pixel size in µm (default 0.162)")
    p.add_argument("--z-step",   type=float, default=1.0,
                   help="Z step in µm (default 1.0)")
    args = p.parse_args()
    voxelise_cells(
        args.ply_folder, args.image_path, args.output_mask_folder,
        xy_pixel_um=args.xy_pixel, z_step_um=args.z_step,
    )


if __name__ == "__main__":
    _cli()
