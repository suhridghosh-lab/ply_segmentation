"""
step1_combine_ply.py
────────────────────
Merge .ply files from one or more input folders into a single combined .ply.
Each folder gets a distinct vertex colour so cells can be identified by origin.

Dependencies: trimesh, numpy
"""
from __future__ import annotations

import argparse
import colorsys
from pathlib import Path
from typing import Callable

import numpy as np
import trimesh


DEFAULT_PALETTE: list[tuple[int, int, int]] = [
    (220,  50,  50),   # red
    ( 50, 100, 220),   # blue
    ( 50, 180,  50),   # green
    (220, 150,  50),   # orange
    (150,  50, 220),   # purple
    ( 50, 200, 200),   # cyan
    (220, 220,  50),   # yellow
    (220, 100, 200),   # pink
    (100, 180, 100),   # sage
    (180, 100,  50),   # brown
]


def generate_palette(n: int) -> list[tuple[int, int, int]]:
    if n <= len(DEFAULT_PALETTE):
        return DEFAULT_PALETTE[:n]
    colours = list(DEFAULT_PALETTE)
    for i in range(len(DEFAULT_PALETTE), n):
        h = i / n
        r, g, b = colorsys.hsv_to_rgb(h, 0.75, 0.9)
        colours.append((int(r * 255), int(g * 255), int(b * 255)))
    return colours


def combine_plys(
    input_folders: list[str | Path] | str | Path,
    output_path: str | Path,
    folder_colors: list[tuple[int, int, int]] | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> Path:
    """
    Combine PLYs from one or more folders, colour-coded by source folder.

    Parameters
    ----------
    input_folders  : single path or list of paths (each searched recursively)
    output_path    : destination .ply
    folder_colors  : (R,G,B) per folder; auto-assigned from palette if None
    progress_callback : optional (current, total, message) callable
    """
    if isinstance(input_folders, (str, Path)):
        input_folders = [input_folders]
    input_folders = [Path(f).expanduser().resolve() for f in input_folders]
    output_path   = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if folder_colors is None:
        folder_colors = generate_palette(len(input_folders))
    # Pad colours if fewer were supplied than folders
    if len(folder_colors) < len(input_folders):
        folder_colors = list(folder_colors) + generate_palette(
            len(input_folders))[len(folder_colors):]

    # Build flat list of (ply_path, colour)
    folder_files: list[tuple[Path, tuple]] = []
    for folder, colour in zip(input_folders, folder_colors):
        for f in sorted(folder.rglob("*.ply")):
            folder_files.append((f, colour))

    if not folder_files:
        raise FileNotFoundError(
            f"No .ply files found under: {[str(f) for f in input_folders]}")

    total   = len(folder_files)
    meshes: list[trimesh.Trimesh] = []

    for i, (ply_path, colour) in enumerate(folder_files):
        if progress_callback:
            progress_callback(i, total, f"Loading {ply_path.name}")

        mesh = trimesh.load(str(ply_path), force="mesh")
        if isinstance(mesh, trimesh.Scene):
            geoms = [g for g in mesh.geometry.values()
                     if isinstance(g, trimesh.Trimesh)]
            mesh = trimesh.util.concatenate(geoms) if geoms else None

        if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty:
            print(f"  ! Skipping {ply_path.name}")
            continue

        # Apply per-folder RGBA vertex colour
        rgba = np.array([*colour, 255], dtype=np.uint8)
        mesh.visual.vertex_colors = np.tile(rgba, (len(mesh.vertices), 1))
        meshes.append(mesh)

    if not meshes:
        raise RuntimeError("All .ply files were empty or unreadable.")

    if progress_callback:
        progress_callback(total, total, f"Combining {len(meshes)} meshes...")

    combined = trimesh.util.concatenate(meshes)
    combined.export(str(output_path))

    if progress_callback:
        progress_callback(total, total, f"Saved -> {output_path.name}")

    print(f"Saved {len(meshes)} meshes -> {output_path}")
    for i, (folder, colour) in enumerate(zip(input_folders, folder_colors)):
        n = sum(1 for _, c in folder_files if c == colour)
        print(f"  Folder {i+1}: {folder.name}  RGB{colour}  {n} cells")

    return output_path


def _cli() -> None:
    p = argparse.ArgumentParser(
        description="Combine PLYs from multiple folders with per-folder colours.")
    p.add_argument("output_path", help="Output .ply file")
    p.add_argument("input_folders", nargs="+",
                   help="Folders to search recursively")
    p.add_argument("--colors", nargs="+", metavar="R,G,B",
                   help="Colours per folder  e.g. --colors 220,50,50  50,100,220")
    args = p.parse_args()
    colors = None
    if args.colors:
        colors = [tuple(int(x) for x in c.split(",")) for c in args.colors]
    combine_plys(args.input_folders, args.output_path, folder_colors=colors,
                 progress_callback=lambda i, t, m: print(f"  [{i}/{t}] {m}"))

if __name__ == "__main__":
    _cli()
