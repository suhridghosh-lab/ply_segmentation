# Copyright (c) 2026 Suhrid Ghosh
# Licensed under the MIT License. See LICENSE for details.
# SPDX-License-Identifier: MIT
"""
step1_combine_ply.py — Merge all .ply files under a folder into one mesh.
Dependencies: trimesh
"""
from __future__ import annotations
import argparse
from pathlib import Path
from typing import Callable
import trimesh


def combine_plys(
    input_folder: str | Path,
    output_path: str | Path,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> Path:
    input_folder = Path(input_folder).expanduser().resolve()
    output_path  = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ply_files = sorted(input_folder.rglob("*.ply"))
    if not ply_files:
        raise FileNotFoundError(f"No .ply files found under: {input_folder}")

    meshes = []
    for i, p in enumerate(ply_files):
        if progress_callback:
            progress_callback(i, len(ply_files), f"Loading {p.name}")
        mesh = trimesh.load(str(p), force="mesh")
        if isinstance(mesh, trimesh.Scene):
            geoms = [g for g in mesh.geometry.values()
                     if isinstance(g, trimesh.Trimesh)]
            mesh = trimesh.util.concatenate(geoms) if geoms else None
        if mesh and not mesh.is_empty:
            meshes.append(mesh)

    if not meshes:
        raise RuntimeError("All .ply files were empty or unreadable.")

    if progress_callback:
        progress_callback(len(ply_files), len(ply_files), "Concatenating...")

    trimesh.util.concatenate(meshes).export(str(output_path))

    if progress_callback:
        progress_callback(len(ply_files), len(ply_files),
                          f"Saved -> {output_path.name}")
    return output_path


def _cli():
    p = argparse.ArgumentParser()
    p.add_argument("input_folder")
    p.add_argument("output_path")
    args = p.parse_args()
    combine_plys(args.input_folder, args.output_path,
                 lambda i, t, m: print(f"  [{i}/{t}] {m}"))

if __name__ == "__main__":
    _cli()
