"""Generated site clutter: a context set of material stacks, equipment and scaffold towers.

Why
---
A simulated scene that holds only the elements being detected is easier than any real site:
nothing stands between the scanner and the structure, and nothing else returns points that a
method could mistake for an element. ``clutter`` writes a sceneparts directory of simple
obstacles to pass to ``scan --context-dir`` (and ``plan --context-dir``): they occlude and
return points, carry context ids (>= 1,000,000), and are never scored.

What
----
Items stand on floors found the way ``plan`` finds them (an occupied voxel with free space
above it), at a seeded random subset of those positions, at least ``--station-clearance`` from
every scan station and clear of all existing geometry:

``stack``     a box of material, 0.8-2.4 m x 0.6-1.2 m, 0.4-1.6 m high
``equipment`` an upright cylinder (16-gon prism), radius 0.25-0.6 m, 0.8-1.8 m high
``scaffold``  a tower: four 50 mm posts at the corners of 1.5 x 0.8 m and two 30 mm boards,
              2.0-3.0 m high -- occludes little but returns many thin, confusing points

    python -m asbuiltbench clutter As_Built -o clutter --positions positions.txt \\
        --density 2 --seed 0 [--context-dir arch_parts]
    python -m asbuiltbench scan As_Built positions.txt --context-dir clutter ...

``--density`` is items per 100 m2 of standable floor.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .decoys import write_ply

__all__ = ["make_clutter", "KINDS"]

KINDS = ("stack", "equipment", "scaffold")
CLASS_OF = {"stack": "Clutter_MaterialStack", "equipment": "Clutter_Equipment",
            "scaffold": "Clutter_ScaffoldTower"}


_BOX_FACES = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]


def box_mesh(lo, hi) -> Tuple[np.ndarray, List[List[int]]]:
    """Closed axis-aligned box, faces outward."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    V = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], dtype=float)
    return V, [list(f) for f in _BOX_FACES]


def prism_mesh(r: float, h: float, n: int = 16) -> Tuple[np.ndarray, List[List[int]]]:
    """Closed upright n-gon prism (a cylinder) on z = 0, faces outward."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.column_stack([r * np.cos(t), r * np.sin(t)])
    V = np.vstack([np.column_stack([ring, np.zeros(n)]), np.column_stack([ring, np.full(n, h)])])
    F = [list(range(n - 1, -1, -1)), list(range(n, 2 * n))]
    F += [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
    return V, F


def merge_meshes(parts) -> Tuple[np.ndarray, List[List[int]]]:
    V, F, off = [], [], 0
    for v, f in parts:
        V.append(v)
        F += [[i + off for i in face] for face in f]
        off += len(v)
    return np.vstack(V), F


def _rot(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _item(kind: str, rng: np.random.Generator) -> Tuple[np.ndarray, List[List[int]], float, float]:
    """Mesh of one item centred on (0, 0) standing on z = 0: (V, F, height, radius in plan)."""
    if kind == "stack":
        a, b, h = rng.uniform(0.8, 2.4), rng.uniform(0.6, 1.2), rng.uniform(0.4, 1.6)
        V, F = box_mesh((-a / 2, -b / 2, 0.0), (a / 2, b / 2, h))
        r = math.hypot(a, b) / 2
    elif kind == "equipment":
        r, h = rng.uniform(0.25, 0.6), rng.uniform(0.8, 1.8)
        V, F = prism_mesh(r, h, 16)
    elif kind == "scaffold":
        a, b, h, t = 1.5, 0.8, rng.uniform(2.0, 3.0), 0.05
        parts = [box_mesh((x - t / 2, y - t / 2, 0.0), (x + t / 2, y + t / 2, h))
                 for x in (-a / 2, a / 2) for y in (-b / 2, b / 2)]
        for z in (h / 2, h - 0.03):
            parts.append(box_mesh((-a / 2, -b / 2, z), (a / 2, b / 2, z + 0.03)))
        V, F = merge_meshes(parts)
        r = math.hypot(a, b) / 2
    else:
        raise ValueError(f"unknown clutter kind {kind!r}")
    return V, F, h, r


def _floor_points(occ, headroom: float) -> np.ndarray:
    """Top centres of occupied voxels with ``headroom`` of free space above (cf. plan)."""
    grid, v = occ.grid, occ.voxel
    need = max(1, int(math.ceil(headroom / v)))
    free_above = np.ones_like(grid)
    for k in range(1, need + 1):
        free_above[:, :, :-k] &= ~grid[:, :, k:]
    free_above[:, :, -need:] = True
    ix, iy, iz = np.nonzero(grid & free_above)
    return np.column_stack([occ.origin[0] + (ix + 0.5) * v, occ.origin[1] + (iy + 0.5) * v,
                            occ.origin[2] + (iz + 1.0) * v])


def make_clutter(
    parts_dir: str,
    out_dir: str,
    stations: Sequence[Tuple[float, float, float]] = (),
    density: float = 2.0,
    kinds: Sequence[str] = KINDS,
    station_clearance: float = 1.5,
    seed: int = 0,
    context_dirs: Sequence[str] = (),
    max_items: int = 5000,
    progress: Optional[bool] = None,
) -> List[Dict[str, object]]:
    """Place clutter on the scene's floors and write it as a sceneparts dir; returns its rows."""
    from .planning import build_occupancy

    occ = build_occupancy(parts_dir, progress=progress, extra_dirs=context_dirs)
    floor = _floor_points(occ, headroom=1.0)
    if not len(floor):
        raise ValueError("no standable floor found for clutter")
    area = len(floor) * occ.voxel ** 2
    n_target = min(max_items, int(round(area / 100.0 * density)))
    rng = np.random.default_rng(seed)
    st = np.asarray(stations, dtype=float).reshape(-1, 3)
    order = rng.permutation(len(floor))

    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        if f.startswith("CLUTTER_") and f.endswith(".ply"):
            os.remove(os.path.join(out_dir, f))
    placed: List[Tuple[np.ndarray, float]] = []
    rows: List[Dict[str, object]] = []
    shape = np.array(occ.grid.shape)
    for idx in order:
        if len(rows) >= n_target:
            break
        base = floor[idx]
        kind = kinds[int(rng.integers(len(kinds)))]
        V, F, h, r = _item(kind, rng)
        yaw = float(rng.uniform(0, 2 * math.pi))
        # away from stations (in plan, and only those on roughly the same storey)
        if len(st):
            near = np.abs(st[:, 2] - base[2]) < 3.0
            if near.any() and np.min(np.hypot(*(st[near, :2] - base[:2]).T)) < station_clearance + r:
                continue
        if any(np.hypot(*(c[:2] - base[:2])) < rr + r and abs(c[2] - base[2]) < 1.0 for c, rr in placed):
            continue
        W = V @ _rot(yaw).T + base
        # clear of existing geometry: every voxel of its box above the floor voxel is free
        lo = occ.index_of(W.min(axis=0)[None] + [0, 0, occ.voxel * 0.5])[0]
        hi = occ.index_of(W.max(axis=0)[None])[0]
        if np.any(lo < 0) or np.any(hi >= shape):
            continue
        if occ.grid[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1].any():
            continue
        # supported: most of its plan rests on something (not balanced on a beam top)
        if lo[2] < 1 or occ.grid[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2] - 1].mean() < 0.8:
            continue
        name = f"CLUTTER_{len(rows):05d}_{kind}"
        write_ply(os.path.join(out_dir, name + ".ply"), W, F,
                  comments=[f"asbuiltbench clutter seed {seed}", kind])
        placed.append((base, r))
        rows.append({"filename": name + ".ply", "global_id": name, "ifc_class": CLASS_OF[kind],
                     "name": kind, "x": round(base[0], 3), "y": round(base[1], 3),
                     "z": round(base[2], 3), "height_m": round(h, 3), "yaw_deg": round(math.degrees(yaw), 1)})
    if rows:
        with open(os.path.join(out_dir, "elements.csv"), "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python -m asbuiltbench clutter",
                                description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sceneparts_dir", help="the detection model (floors are found on it)")
    p.add_argument("-o", "--output", required=True, help="clutter sceneparts dir to write")
    p.add_argument("--positions", help="positions.txt: keep clutter away from these stations")
    p.add_argument("--context-dir", action="append", default=[], metavar="DIR",
                   help="other context geometry to stand on / avoid; repeatable")
    p.add_argument("--density", type=float, default=2.0, help="items per 100 m2 of floor (default 2)")
    p.add_argument("--kinds", default=",".join(KINDS), help=f"comma list of {', '.join(KINDS)}")
    p.add_argument("--station-clearance", type=float, default=1.5, metavar="M")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    stations = []
    if a.positions:
        from .scanning import _read_positions
        stations = [(q.x, q.y, q.z) for q in _read_positions(a.positions, 1.5)]
    kinds = [k.strip() for k in a.kinds.split(",") if k.strip()]
    rows = make_clutter(a.sceneparts_dir, a.output, stations, a.density, kinds,
                        a.station_clearance, a.seed, a.context_dir)
    by = {}
    for r in rows:
        by[r["name"]] = by.get(r["name"], 0) + 1
    print(f"wrote {len(rows)} clutter items to {a.output}: "
          + ", ".join(f"{n} {k}" for k, n in sorted(by.items())))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
