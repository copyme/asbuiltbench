"""Post-process HELIOS++ scan output into evaluation-ready ground-truth PCDs.

HELIOS++ writes one output file per scanner "leg" (position). Each row is a
simulated LiDAR return; with the default extended output format the columns
are, in order::

    X Y Z Intensity Echo_Width ReturnNumber NumberOfReturns FullwaveIndex
    Hitobject_ID Classification GPS_time

``Hitobject_ID`` is the HELIOS++ scene-part id -- i.e. the same id assigned
in :mod:`scene` for each IFC element. That's the column this module treats
as the ground-truth object/instance label. Configure your HELIOS++ output
settings (``lasOutput``/``las10``/full-wave etc. in the survey/scanner
settings) to confirm which column index that is for your run; the default
here (index 8, 0-based) matches HELIOS++'s standard extended ASCII output.

Functions
---------
merge_leg_outputs
    Concatenate all leg output files for one survey into a single PCD.
add_surface_noise
    Small local surface-roughness noise, useful for testing how detectors
    degrade with scanner/registration noise. This is a fixed and documented
    version of the original ``add_texture_to_point_cloud`` -- the original
    had a dead type check (``type(file_path) == 'str'`` is never true) and
    always went down the "already a list of rows" branch.
simulate_missing_data
    NEW utility (not present in the original AutoHelios code). Randomly
    drops points, either uniformly or as occlusion-like per-object patches,
    so you can benchmark object detectors against partial/occluded ground
    truth the way HELIOS++'s own occlusion (from ray casting) doesn't fully
    control for.
"""
from __future__ import annotations

import os
from typing import List, Optional, Sequence

import numpy as np
from scipy.spatial import KDTree

DEFAULT_HIT_OBJECT_ID_COL = 8  # 0-based column index in HELIOS++ extended output


def _read_point_rows(path: str) -> List[str]:
    with open(path, "r") as f:
        lines = f.readlines()
    if os.path.splitext(path)[1].lower() == ".ply":
        end_header = 0
        for i, line in enumerate(lines):
            end_header = i + 1
            if line.strip() == "end_header":
                break
        lines = lines[end_header:]
    return lines


def merge_leg_outputs(folder_path: str, save_path: Optional[str] = None,
                       extensions: Sequence[str] = (".xyz", ".txt")) -> List[str]:
    """Concatenate every leg output file in folder_path into one list of rows.

    The original ``merge_output_xyz`` only looked at ``.xyz`` files; HELIOS++
    also commonly writes ``.txt`` leg outputs, so both are merged by default.
    File order is sorted for reproducibility (the original relied on
    ``os.listdir`` order, which is not guaranteed).
    """
    merged: List[str] = []
    for file in sorted(os.listdir(folder_path)):
        if os.path.splitext(file)[1].lower() in extensions:
            with open(os.path.join(folder_path, file), "r") as f:
                merged.extend(f.readlines())

    if save_path is not None:
        if os.path.splitext(save_path)[1] != ".xyz":
            save_path = os.path.splitext(save_path)[0] + ".xyz"
        with open(save_path, "w") as f:
            f.writelines(merged)
    return merged


def rows_to_array(rows: Sequence[str]) -> np.ndarray:
    """Parse whitespace/comma-delimited text rows into a float64 array."""
    cleaned = [r.replace(",", " ").split() for r in rows if r.strip()]
    return np.array(cleaned, dtype=np.float64)


def load_point_cloud(path_or_rows) -> np.ndarray:
    """Load a HELIOS++ output file (.xyz/.txt/.ply, header stripped) or an
    already-in-memory list of text rows into an (N, cols) float array."""
    if isinstance(path_or_rows, str):
        rows = _read_point_rows(path_or_rows)
    else:
        rows = path_or_rows
    return rows_to_array(rows)


def add_surface_noise(
    points: np.ndarray,
    sample_prob: float = 0.2,
    neighborhood_radius: float = 0.1,
    noise_sigma: float = 0.01,
    seed: Optional[int] = None,
):
    """Perturb points near randomly sampled seed points along the local
    surface normal, simulating scanner/surface noise.

    For each sampled seed point, its local surface normal is estimated from
    its 3 nearest neighbours, and every point within ``neighborhood_radius``
    of it is displaced along that normal by Gaussian noise
    (``noise_sigma``). Only the first 3 columns (XYZ) are assumed to be
    coordinates; any additional columns (e.g. the hit-object id) are left
    untouched.

    This is a cleaned-up version of the original ``add_texture_to_point_cloud``:
      - fixed a dead ``type(file_path) == 'str'`` check that meant the
        function never actually read a file path, only ever accepted
        in-memory rows
      - takes/returns a numpy array directly (call :func:`load_point_cloud`
        first if starting from a file)
      - parameters are named and documented instead of hard-coded literals
        (0.8 / 0.1 / 0.01 in the original)
      - seedable RNG for reproducibility

    Returns (noisy_points, seed_points_used).
    """
    rng = np.random.default_rng(seed)
    points = points.copy()
    xyz = points[:, :3]
    tree = KDTree(xyz)

    already_touched = np.zeros(len(points), dtype=bool)
    seed_points = []

    for i in range(len(points)):
        if already_touched[i] or rng.uniform(0, 1) > (1 - sample_prob):
            continue
        point = xyz[i]
        seed_points.append(point)

        _, neighbour_idx = tree.query(point, 3)
        p0, p1, p2 = xyz[neighbour_idx]
        normal = np.cross(p0 - p1, p0 - p2)
        norm = np.linalg.norm(normal)
        if norm == 0:
            continue
        normal /= norm

        neighbourhood = tree.query_ball_point(point, neighborhood_radius)
        dominant_axis = int(np.argmax(np.abs(normal)))
        offsets = rng.normal(0, noise_sigma, len(neighbourhood))
        points[neighbourhood, dominant_axis] += offsets
        already_touched[neighbourhood] = True

    return points, np.array(seed_points) if seed_points else np.empty((0, 3))


def simulate_missing_data(
    points: np.ndarray,
    part_id_col: Optional[int] = DEFAULT_HIT_OBJECT_ID_COL,
    mode: str = "random",
    dropout_ratio: float = 0.1,
    patch_radius: float = 0.3,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Randomly remove points to simulate missing/occluded data.

    NEW: not present in the original AutoHelios code, added to cover the
    "missing data" control the ground-truth generation workflow needs for
    object-detection evaluation (robustness to partial observations).

    mode="random":
        Uniformly drop ``dropout_ratio`` fraction of all points.
    mode="patch":
        For every distinct object id in ``part_id_col`` (or, if
        ``part_id_col`` is None, treating the whole cloud as one object),
        pick one random point belonging to that object and remove every
        point of that object within ``patch_radius`` -- simulating a
        contiguous occluded patch rather than salt-and-pepper dropout.

    Returns the surviving points (rows), same column layout as the input.
    """
    rng = np.random.default_rng(seed)
    n = len(points)
    xyz = points[:, :3]

    if mode == "random":
        keep_mask = rng.uniform(0, 1, n) >= dropout_ratio
        return points[keep_mask]

    if mode == "patch":
        if part_id_col is None:
            ids = np.zeros(n)
        else:
            ids = points[:, part_id_col]
        keep_mask = np.ones(n, dtype=bool)
        for obj_id in np.unique(ids):
            obj_idx = np.where(ids == obj_id)[0]
            if len(obj_idx) == 0:
                continue
            seed_idx = obj_idx[rng.integers(0, len(obj_idx))]
            tree = KDTree(xyz[obj_idx])
            local_hits = tree.query_ball_point(xyz[seed_idx], patch_radius)
            keep_mask[obj_idx[local_hits]] = False
        return points[keep_mask]

    raise ValueError(f"Unknown mode {mode!r}, expected 'random' or 'patch'")
