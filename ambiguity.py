"""Ambiguous elements: design elements whose surface lies (almost) entirely on OTHER elements' faces.

Why
---
A design model is not a set of disjoint solids. Beams are modelled running through slabs,
proxies overlap the beams they sit on, a column may be duplicated, a column may be modelled
inside a wall. Such an element's faces lie on (or inside) other elements' surfaces, so no scan can
tell its points from its neighbour's: the scan simulator gives every hit to whichever surface it
reaches first, and a detector that respects ownership (PolygonMSAC --context) gives shared
surfaces to neither. Scoring those elements as ordinary misses (or their claims as false
detections) measures the IFC model, not the method.

What
----
For every element, points are sampled on its faces (one per ``spacing`` m, area-weighted) and
each is tested against every OTHER element: inside its solid (generalised winding number -- an
embedded beam's faces lie inside the slab, not on it), or on one of its faces (within ``tol`` of
the plane and inside the outline -- duplicated or flush geometry). The share of samples that land on someone else's face is the element's
``overlap``; elements at or above ``threshold`` (default 0.9) are marked ambiguous.

    python -m asbuiltbench ambiguous --gt ground_truth.csv -o ambiguous.csv

``benchmark --ambiguous ambiguous.csv`` then leaves them out of recall and does not count claims
on them as false detections; both counts are reported.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .decoys import read_ply


def _faces(path: str):
    """Planar faces of a mesh: list of (normal, d, origin, u, v, ring2d, vertices3d)."""
    V, F = read_ply(path)
    return V, _faces_of(V, F)


def _triangles(V: np.ndarray, F) -> np.ndarray:
    """Fan triangulation of all faces, shape (T, 3, 3)."""
    tris = [[V[f[0]], V[f[i]], V[f[i + 1]]] for f in F if len(f) >= 3 for i in range(1, len(f) - 1)]
    return np.asarray(tris, dtype=float) if tris else np.zeros((0, 3, 3))


def _winding(tris: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Generalised winding number of points S w.r.t. a closed triangle mesh (~1 inside, ~0 outside,
    sign depends on face orientation; |w| is used). Van Oosterom & Strackee solid angles."""
    if not len(tris) or not len(S):
        return np.zeros(len(S))
    # (samples x triangles x 3) temporaries: bound them to ~2 million entries per chunk, or a
    # curved element with thousands of triangles needs gigabytes for 4000 samples.
    step = max(1, 2_000_000 // max(1, len(tris)))
    if len(S) > step:
        return np.concatenate([_winding(tris, S[i:i + step]) for i in range(0, len(S), step)])
    a = tris[None, :, 0, :] - S[:, None, :]
    b = tris[None, :, 1, :] - S[:, None, :]
    c = tris[None, :, 2, :] - S[:, None, :]
    la, lb, lc = (np.linalg.norm(x, axis=2) for x in (a, b, c))
    num = np.einsum('ijk,ijk->ij', a, np.cross(b, c))
    den = la * lb * lc + np.einsum('ijk,ijk->ij', a, b) * lc + np.einsum('ijk,ijk->ij', b, c) * la \
        + np.einsum('ijk,ijk->ij', c, a) * lb
    return np.abs((2.0 * np.arctan2(num, den)).sum(axis=1) / (4.0 * np.pi))


def _faces_of(V, F):
    out = []
    for f in F:
        if len(f) < 3:
            continue
        P = V[f]
        N = np.zeros(3)
        for i in range(len(P)):
            N += np.cross(P[i], P[(i + 1) % len(P)])
        a = np.linalg.norm(N)
        if a < 1e-9:
            continue
        n = N / a
        o = P.mean(axis=0)
        u = np.cross([1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0], n)
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        ring = np.stack([(P - o) @ u, (P - o) @ v], axis=1)
        out.append((n, -n @ o, o, u, v, ring, P))
    return out


def _inside(ring: np.ndarray, x: np.ndarray, y: np.ndarray, margin: float) -> np.ndarray:
    """Vectorised point-in-polygon (crossing number) with an outward margin."""
    inside = np.zeros(len(x), dtype=bool)
    near = np.zeros(len(x), dtype=bool)
    n = len(ring)
    for i in range(n):
        ax, ay = ring[i]; bx, by = ring[(i + 1) % n]
        cond = ((ay > y) != (by > y)) & (x < (bx - ax) * (y - ay) / ((by - ay) if by != ay else 1e-12) + ax)
        inside ^= cond
        if margin > 0:
            dx, dy = bx - ax, by - ay
            L = dx * dx + dy * dy
            t = np.clip(((x - ax) * dx + (y - ay) * dy) / L, 0, 1) if L > 0 else np.zeros_like(x)
            near |= (ax + t * dx - x) ** 2 + (ay + t * dy - y) ** 2 <= margin * margin
    return inside | near


def _samples(face, spacing: float, cap: int) -> np.ndarray:
    """Points on a face, roughly one per spacing^2 (fan triangulation, area-weighted)."""
    P = face[6]
    pts = []
    for i in range(1, len(P) - 1):
        a, b, c = P[0], P[i], P[i + 1]
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a))
        k = max(1, int(area / (spacing * spacing)))
        r1, r2 = np.random.default_rng(len(pts)).random((2, k))
        s = np.sqrt(r1)
        pts.append((1 - s)[:, None] * a + (s * (1 - r2))[:, None] * b + (s * r2)[:, None] * c)
    pts = np.concatenate(pts) if pts else np.zeros((0, 3))
    if len(pts) > cap:
        # spread over the whole face; the first `cap` would cover only its first fan triangles
        pts = pts[np.linspace(0, len(pts) - 1, cap).astype(int)]
    return pts


def compute(gt_csv: str, out_csv: str, tol: float = 0.02, margin: float = 0.02,
            threshold: float = 0.9, spacing: float = 0.05, cap: int = 4000,
            design_dir: Optional[str] = None) -> str:
    with open(gt_csv, newline="") as fh:
        rows = list(csv.DictReader(fh))
    by_file: Dict[str, Dict[str, str]] = {}
    for r in rows:
        by_file.setdefault(os.path.splitext(r["file"])[0], r)
    stems, faces, boxes, solids = [], [], [], []
    for stem, r in by_file.items():
        p = os.path.join(design_dir, stem + ".ply") if design_dir else r.get("as_designed_path", "")
        if not os.path.exists(p):
            continue
        V, Fr = read_ply(p)
        F = _faces_of(V, Fr)
        if not F:
            continue
        stems.append(stem); faces.append(F); boxes.append((V.min(0) - tol, V.max(0) + tol))
        solids.append(_triangles(V, Fr))
    lo = np.array([b[0] for b in boxes]); hi = np.array([b[1] for b in boxes])
    out = []
    for i, stem in enumerate(stems):
        S = np.concatenate([_samples(f, spacing, cap) for f in faces[i]]) if faces[i] else np.zeros((0, 3))
        if len(S) > cap:
            S = S[np.linspace(0, len(S) - 1, cap).astype(int)]
        covered = np.zeros(len(S), dtype=bool)
        nb = np.where(np.all(lo <= hi[i], axis=1) & np.all(hi >= lo[i], axis=1))[0]
        for j in nb:
            if j == i:
                continue
            # (1) inside another element's SOLID (embedded: a beam through a slab, a column in a wall)
            left = ~covered
            if left.any():
                inside = _winding(solids[j], S[left]) > 0.75
                covered[np.where(left)[0][inside]] = True
            # (2) on another element's FACE (duplicated or flush geometry)
            for (n, d, o, u, v, ring, _P) in faces[j]:
                left = ~covered
                if not left.any():
                    break
                dist = np.abs(S[left] @ n + d)
                close = dist <= tol
                if not close.any():
                    continue
                Q = S[left][close] - o
                hit = _inside(ring, Q @ u, Q @ v, margin)
                idx = np.where(left)[0][np.where(close)[0][hit]]
                covered[idx] = True
        ov = float(covered.mean()) if len(S) else 0.0
        r = by_file[stem]
        out.append({"file": r["file"], "global_id": r.get("global_id", ""), "object_id": r.get("object_id", ""),
                    "ifc_class": r.get("ifc_class", ""), "overlap": round(ov, 4),
                    "ambiguous": int(ov >= threshold)})
    if not out:
        raise SystemExit("ambiguous: no design meshes found (check as_designed_path / --design-dir)")
    with open(out_csv, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(out[0]))
        wr.writeheader(); wr.writerows(out)
    n_amb = sum(o["ambiguous"] for o in out)
    print(f"{len(out)} elements, {n_amb} ambiguous (>= {threshold:.0%} of their surface on other "
          f"elements' faces); written to {out_csv}")
    return out_csv


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="asbuiltbench ambiguous", description=__doc__.split("What")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gt", required=True)
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--tol", type=float, default=0.02, help="m from another face's plane")
    p.add_argument("--margin", type=float, default=0.02, help="m outline margin")
    p.add_argument("--threshold", type=float, default=0.9, help="overlap share that makes an element ambiguous")
    p.add_argument("--spacing", type=float, default=0.05, help="m between surface samples")
    p.add_argument("--design-dir", default=None, help="as-designed meshes (default: as_designed_path)")
    a = p.parse_args(argv)
    compute(a.gt, a.out, a.tol, a.margin, a.threshold, a.spacing, design_dir=a.design_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
