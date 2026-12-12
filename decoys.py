"""Decoy (absent) elements, to measure FALSE detections.

Why
---
A benchmark scene in which every as-designed element was actually built cannot measure false
detections: precision is 1.0 by construction, whatever the method claims. The question that
matters on site -- "the design says there is a column here; is there?" -- needs elements that
are in the design but NOT in the as-built scene.

Removing elements from the as-built scene would need a new HELIOS++ scan. A decoy gets the same
answer from the scan that already exists: a copy of a real element's design mesh, moved to a
place where no such element was built, named ``DECOY_<k>_<source stem>.ply`` and listed in
``decoys.csv``. The method is run on the decoy meshes exactly like on the real ones; any decoy it
reports as detected is a false detection (``benchmark --decoys decoys.csv``).

Placement
---------
* Each decoy copies a real element that was scanned (``--min-source-points`` with
  ``--points-per-object``), so it lands inside the scanned building, among real structure and
  clutter -- not in empty air, where "not detected" would be trivial.
* It is moved horizontally by ``--min-offset``..``--max-offset`` (default 1-3 m, i.e. well beyond
  the 0.5 m construction tolerance) in a random direction, optionally also by a whole storey
  (``--storey-prob``/``--storey-height``) and optionally spun 90 deg about the vertical
  (``--spin-prob``).
* A decoy that would coincide with a real element OF THE SAME CLASS is rejected and re-drawn:
  centres closer than ``--clearance`` (0.5 m, the tolerance), or axis-aligned box IoU above
  ``--max-iou`` (0.2). Such a "decoy" would really be present -- a long beam slid along its own
  axis, or a column landing on the next column of a regular grid -- and claiming it would be a
  correct detection, not a false one. Other classes are NOT excluded: a decoy column inside a
  wall is exactly the clutter a method must not mistake for the column.

Geometry of the real elements comes from each ground-truth row's ``as_built_path`` (so deviated
elements are where they were built), or from a ``--bboxes`` CSV
(``file,ifc_class,xmin,ymin,zmin,xmax,ymax,zmax``) when the meshes are not at hand.

    python -m asbuiltbench decoys --gt ground_truth.csv \\
        --points-per-object <job>_points_per_object.csv -n 300 -o As_Designed_decoys

writes ``As_Designed_decoys/DECOY_*.ply`` and ``As_Designed_decoys/decoys.csv``.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import re
import struct
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------------------------
# Minimal self-contained PLY I/O (vertices + polygon faces). Kept here so this tool does not
# depend on the scanning stack's optional dependencies.
# --------------------------------------------------------------------------------------------
_PLY_T = {"char": "b", "int8": "b", "uchar": "B", "uint8": "B", "short": "h", "int16": "h",
          "ushort": "H", "uint16": "H", "int": "i", "int32": "i", "uint": "I", "uint32": "I",
          "float": "f", "float32": "f", "double": "d", "float64": "d"}


def read_ply(path: str) -> Tuple[np.ndarray, List[List[int]]]:
    with open(path, "rb") as fh:
        data = fh.read()
    end = data.index(b"end_header") + len(b"end_header")
    while data[end:end + 1] in (b"\r", b"\n"):
        end += 1
        if data[end - 1:end] == b"\n":
            break
    header = data[:end].decode("latin1").splitlines()
    fmt = "ascii"
    elements: List[Tuple[str, int, List[Tuple[str, ...]]]] = []
    for line in header:
        p = line.split()
        if not p:
            continue
        if p[0] == "format":
            fmt = p[1]
        elif p[0] == "element":
            elements.append((p[1], int(p[2]), []))
        elif p[0] == "property" and elements:
            elements[-1][2].append(tuple(p[1:]))
    verts: List[Tuple[float, float, float]] = []
    faces: List[List[int]] = []
    if fmt == "ascii":
        toks = data[end:].decode("latin1").split()
        i = 0
        for name, n, props in elements:
            for _ in range(n):
                vals = []
                for pr in props:
                    if pr[0] == "list":
                        k = int(float(toks[i])); i += 1
                        vals.append([int(float(t)) for t in toks[i:i + k]]); i += k
                    else:
                        vals.append(float(toks[i])); i += 1
                if name == "vertex":
                    verts.append(tuple(vals[:3]))
                elif name == "face":
                    faces.append(vals[0])
    else:
        e = "<" if fmt == "binary_little_endian" else ">"
        off = end
        for name, n, props in elements:
            simple = all(pr[0] != "list" for pr in props)
            if simple:
                f = e + "".join(_PLY_T[pr[0]] for pr in props)
                sz = struct.calcsize(f)
                for _ in range(n):
                    vals = struct.unpack_from(f, data, off); off += sz
                    if name == "vertex":
                        verts.append(tuple(vals[:3]))
            else:
                for _ in range(n):
                    row = []
                    for pr in props:
                        if pr[0] == "list":
                            cf, vf = e + _PLY_T[pr[1]], e + _PLY_T[pr[2]]
                            k = struct.unpack_from(cf, data, off)[0]; off += struct.calcsize(cf)
                            vs = struct.unpack_from(e + _PLY_T[pr[2]] * k, data, off)
                            off += struct.calcsize(vf) * k
                            row.append(list(vs))
                        else:
                            f = e + _PLY_T[pr[0]]
                            row.append(struct.unpack_from(f, data, off)[0]); off += struct.calcsize(f)
                    if name == "face":
                        faces.append([int(v) for v in row[0]])
    return np.asarray(verts, dtype=float), faces


def write_ply(path: str, verts: np.ndarray, faces: Sequence[Sequence[int]],
              comments: Sequence[str] = ()) -> None:
    head = ["ply", "format binary_little_endian 1.0"]
    head += [f"comment {c}" for c in comments]
    head += [f"element vertex {len(verts)}", "property double x", "property double y",
             "property double z", f"element face {len(faces)}",
             "property list uchar int vertex_indices", "end_header"]
    with open(path, "wb") as fh:
        fh.write(("\n".join(head) + "\n").encode("ascii"))
        fh.write(np.asarray(verts, dtype="<f8").tobytes())
        for f in faces:
            fh.write(struct.pack("<B", len(f)) + struct.pack("<%di" % len(f), *f))


# --------------------------------------------------------------------------------------------
def _box(v: np.ndarray) -> np.ndarray:
    return np.concatenate([v.min(axis=0), v.max(axis=0)])


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    lo, hi = np.maximum(a[:3], b[:3]), np.minimum(a[3:], b[3:])
    inter = float(np.prod(np.clip(hi - lo, 0, None)))
    va, vb = float(np.prod(a[3:] - a[:3])), float(np.prod(b[3:] - b[:3]))
    # flat boxes (a slab's AABB can be thin, a face-only box zero-thick): pad to 5 cm
    if va <= 0 or vb <= 0 or inter <= 0:
        pa, pb = a.copy(), b.copy()
        for x in (pa, pb):
            d = 0.05 - (x[3:] - x[:3])
            x[:3] -= np.clip(d, 0, None) / 2; x[3:] += np.clip(d, 0, None) / 2
        lo, hi = np.maximum(pa[:3], pb[:3]), np.minimum(pa[3:], pb[3:])
        inter = float(np.prod(np.clip(hi - lo, 0, None)))
        va, vb = float(np.prod(pa[3:] - pa[:3])), float(np.prod(pb[3:] - pb[:3]))
    u = va + vb - inter
    return inter / u if u > 0 else 0.0


def _stem(p: str) -> str:
    return os.path.splitext(os.path.basename(p))[0]


def make_decoys(gt_csv: str, out_dir: str, n: int = 300, seed: int = 0,
                points_per_object: Optional[str] = None, min_source_points: int = 300,
                min_offset: float = 1.0, max_offset: float = 3.0,
                storey_prob: float = 0.0, storey_height: float = 3.0, spin_prob: float = 0.0,
                clearance: float = 0.5, max_iou: float = 0.2,
                classes: Optional[Sequence[str]] = None,
                bboxes_csv: Optional[str] = None, design_dir: Optional[str] = None,
                max_tries: int = 50) -> str:
    rng = np.random.default_rng(seed)
    with open(gt_csv, newline="") as fh:
        gt = list(csv.DictReader(fh))
    # one row per mesh file (a multi-part element has several part rows)
    by_file: Dict[str, Dict[str, str]] = {}
    for r in gt:
        by_file.setdefault(_stem(r["file"]), r)

    npts: Dict[str, float] = {}
    if points_per_object:
        with open(points_per_object, newline="") as fh:
            ppo_rows = list(csv.DictReader(fh))
        for r in ppo_rows:
            for k in ("global_id", "object_id", "master_id"):
                if r.get(k):
                    npts[str(r[k]).strip()] = npts.get(str(r[k]).strip(), 0.0) + float(r.get("n_points", 0) or 0)

    # Where every real element actually is (as built): its AABB, by class.
    boxes: Dict[str, List[Tuple[str, np.ndarray]]] = {}
    if bboxes_csv:
        with open(bboxes_csv, newline="") as fh:
            bbox_rows = list(csv.DictReader(fh))
        for r in bbox_rows:
            b = np.array([float(r[k]) for k in ("xmin", "ymin", "zmin", "xmax", "ymax", "zmax")])
            boxes.setdefault(r["ifc_class"], []).append((_stem(r["file"]), b))
    else:
        for stem, r in by_file.items():
            p = r.get("as_built_path") or ""
            if not os.path.exists(p):
                continue
            v, _ = read_ply(p)
            if len(v):
                boxes.setdefault(r["ifc_class"], []).append((stem, _box(v)))

    def design_mesh(r: Dict[str, str]) -> str:
        if design_dir:
            return os.path.join(design_dir, _stem(r["file"]) + ".ply")
        return r.get("as_designed_path") or ""

    sources = []
    for stem, r in by_file.items():
        if classes and r["ifc_class"] not in classes:
            continue
        if not os.path.exists(design_mesh(r)):
            continue
        if points_per_object:
            keys = [r.get("global_id", ""), r.get("object_id", ""), r.get("master_id", "")]
            if max((npts.get(str(k).strip(), 0.0) for k in keys if k), default=0.0) < min_source_points:
                continue
        sources.append(r)
    if not sources:
        raise SystemExit("no usable source elements (check --points-per-object / --min-source-points / paths)")

    os.makedirs(out_dir, exist_ok=True)
    rows = []
    rejected = 0
    for k in range(n):
        r = sources[int(rng.integers(len(sources)))]
        v0, faces = read_ply(design_mesh(r))
        c0 = v0.mean(axis=0)
        same = boxes.get(r["ifc_class"], [])
        for _ in range(max_tries):
            ang = rng.uniform(0, 2 * math.pi)
            dist = rng.uniform(min_offset, max_offset)
            off = np.array([dist * math.cos(ang), dist * math.sin(ang), 0.0])
            if storey_prob > 0 and rng.random() < storey_prob:
                off[2] = storey_height * (1 if rng.random() < 0.5 else -1)
            spin = 90.0 if (spin_prob > 0 and rng.random() < spin_prob) else 0.0
            v = v0 - c0
            if spin:
                v = v @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=float)
            v = v + c0 + off
            b = _box(v)
            cen = (b[:3] + b[3:]) / 2
            clash = any(np.linalg.norm(((ob[:3] + ob[3:]) / 2) - cen) < clearance or _iou(b, ob) > max_iou
                        for _, ob in same)
            if not clash:
                break
            rejected += 1
        else:
            continue   # no clean spot for this source; skip it
        name = f"DECOY_{k:04d}_{_stem(r['file'])}"
        write_ply(os.path.join(out_dir, name + ".ply"), v, faces,
                  comments=[f"decoy_of {_stem(r['file'])}", f"IfcClass {r['ifc_class']}",
                            f"offset {off[0]:.4f} {off[1]:.4f} {off[2]:.4f}", f"spin_deg {spin:.0f}"])
        rows.append({"file": name + ".ply", "global_id": name, "ifc_class": r["ifc_class"],
                     "source_file": r["file"], "source_global_id": r.get("global_id", ""),
                     "offset_x": round(off[0], 4), "offset_y": round(off[1], 4), "offset_z": round(off[2], 4),
                     "offset_m": round(float(np.linalg.norm(off)), 4), "spin_deg": spin})
    out_csv = os.path.join(out_dir, "decoys.csv")
    with open(out_csv, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["file"])
        wr.writeheader()
        wr.writerows(rows)
    print(f"{len(rows)} decoys written to {out_dir} ({rejected} placements rejected as same-class "
          f"look-alikes and re-drawn); table: {out_csv}")
    return out_csv


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="asbuiltbench decoys",
                                description=__doc__.split("Placement")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gt", required=True, help="ground_truth.csv of the scanned scene")
    p.add_argument("-o", "--out", required=True, help="output directory for DECOY_*.ply + decoys.csv")
    p.add_argument("-n", type=int, default=300, help="number of decoys")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--points-per-object", default=None,
                   help="<job>_points_per_object.csv: only copy elements the scan actually saw")
    p.add_argument("--min-source-points", type=int, default=300)
    p.add_argument("--min-offset", type=float, default=1.0, help="m, horizontal")
    p.add_argument("--max-offset", type=float, default=3.0, help="m, horizontal")
    p.add_argument("--storey-prob", type=float, default=0.0)
    p.add_argument("--storey-height", type=float, default=3.0)
    p.add_argument("--spin-prob", type=float, default=0.0, help="probability of a 90 deg spin")
    p.add_argument("--clearance", type=float, default=0.5,
                   help="m: reject a decoy whose centre is this close to a same-class element")
    p.add_argument("--max-iou", type=float, default=0.2,
                   help="reject a decoy whose AABB overlaps a same-class element above this IoU")
    p.add_argument("--classes", nargs="*", default=None, help="restrict sources to these IFC classes")
    p.add_argument("--bboxes", default=None,
                   help="CSV file,ifc_class,xmin..zmax of the real elements, instead of reading "
                        "every as_built_path mesh")
    p.add_argument("--design-dir", default=None,
                   help="directory of the as-designed meshes (default: as_designed_path column)")
    a = p.parse_args(argv)
    make_decoys(a.gt, a.out, a.n, a.seed, a.points_per_object, a.min_source_points,
                a.min_offset, a.max_offset, a.storey_prob, a.storey_height, a.spin_prob,
                a.clearance, a.max_iou, a.classes, a.bboxes, a.design_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
