"""Merge many small IFC-extracted meshes into fewer combined mesh files.

Useful when an IFC export produces one mesh file per sub-part and you want
to reduce the number of HELIOS++ scene parts, merging *within* rather than
across the semantic groups you care about.

Read this before using it
-------------------------
Merging elements destroys the per-element scene-part id, and that id is
the entire ground-truth labelling mechanism of this package: HELIOS++
reports it as ``Hitobject_ID`` on every return, which is what makes a
simulated scan self-labelling. Everything merged into one file collapses
into one label. Merge only sub-parts of a single element (an assembly
exported as several meshes), never distinct elements you want to tell
apart afterwards.

For the load-time problem this was originally written to solve, prefer
HELIOS++'s own ``efilepath`` regex loader, which reads a whole directory
in one ``<part>`` while still assigning each file a unique incremental id.

Cleaned up from the original ``AutoHeliosPlyMerger``:
  - no bare ``print`` timing by default (opt-in via ``verbose``)
  - process count is configurable instead of hard-coded to 8
  - uses ``multiprocessing.Pool`` instead of manually managed ``Process``
    objects (the original set ``p.Daemon`` -- capitalised, so it silently
    did nothing; Python's attribute is ``daemon``)
  - raises instead of silently merging an empty file list
  - no longer routes geometry through open3d's *triangle* mesh, which
    triangulated every face on the way through. Faces are concatenated
    with an index offset and keep their original degree, so the polygons
    :mod:`ifc_to_ply` worked to preserve survive the merge.
"""
from __future__ import annotations

import os
import time
from multiprocessing import Pool
from typing import List, Sequence, Tuple

import numpy as np

from .ifc_to_ply import write_ply
from .scanning import read_mesh, write_obj


def _write_mesh(path: str, verts: np.ndarray, faces: List[List[int]]) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".ply":
        return write_ply(path, verts, faces, binary=True)
    if ext == ".obj":
        return write_obj(path, verts, faces)
    raise ValueError(f"unsupported output format {ext!r} for {path}")


def concatenate(files: Sequence[str]) -> Tuple[np.ndarray, List[List[int]]]:
    """Concatenate meshes into one vertex array and face list.

    Vertices are stacked and each file's face indices are shifted by the
    running vertex count. Coincident vertices are *not* welded: welding
    across element boundaries would fuse surfaces that are only touching,
    and a scan simulator cares about the difference.
    """
    if not files:
        raise ValueError("concatenate called with an empty file list")
    all_verts: List[np.ndarray] = []
    all_faces: List[List[int]] = []
    offset = 0
    for path in files:
        verts, faces = read_mesh(path)
        if len(verts) == 0:
            continue
        all_verts.append(verts)
        all_faces.extend([i + offset for i in face] for face in faces)
        offset += len(verts)
    if not all_verts:
        raise ValueError(f"all {len(files)} input meshes were empty")
    return np.vstack(all_verts), all_faces


def merge_meshes(files: Sequence[str], out_path: str, verbose: bool = False) -> str:
    """Merge a list of mesh files into a single mesh file at out_path.

    Input may mix .ply and .obj; the output format follows out_path's
    extension.
    """
    t0 = time.time()
    verts, faces = concatenate(files)
    _write_mesh(out_path, verts, faces)
    if verbose:
        print(
            f"Merged {len(files)} meshes ({len(verts)} verts, {len(faces)} faces) "
            f"-> {out_path} in {time.time() - t0:.2f}s"
        )
    return out_path


def _merge_chunk(args) -> str:
    files, out_dir, index, ext, verbose = args
    return merge_meshes(files, os.path.join(out_dir, f"merged_{index}{ext}"), verbose)


def merge_meshes_parallel(
    files: List[str],
    out_dir: str,
    num_workers: int = 8,
    ext: str = ".ply",
    verbose: bool = False,
) -> str:
    """Merge many mesh files in parallel chunks, then merge the chunk outputs.

    Returns the path to the final combined mesh (``merged_final<ext>`` in
    out_dir).
    """
    if not files:
        raise ValueError("merge_meshes_parallel called with an empty file list")
    os.makedirs(out_dir, exist_ok=True)
    num_workers = max(1, min(num_workers, len(files)))

    chunk_size = -(-len(files) // num_workers)  # ceil division
    chunks = [files[i : i + chunk_size] for i in range(0, len(files), chunk_size)]
    tasks = [(chunk, out_dir, i, ext, verbose) for i, chunk in enumerate(chunks)]

    t0 = time.time()
    with Pool(processes=len(chunks)) as pool:
        chunk_outputs = pool.map(_merge_chunk, tasks)

    final_path = os.path.join(out_dir, f"merged_final{ext}")
    merge_meshes(sorted(chunk_outputs), final_path, verbose)
    if verbose:
        print(f"Total merge time: {time.time() - t0:.2f}s")
    return final_path
