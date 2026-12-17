"""Simulate a static TLS campaign over IFC geometry with HELIOS++.

This closes the loop started by :mod:`ifc_to_ply`: IFC -> per-element
meshes -> HELIOS++ scene + survey -> simulated point cloud in which every
point carries the id of the IFC element it came from.

    IfcExtractor        model.ifc            -> sceneparts/*.ply
    ScanCampaign        sceneparts + spec    -> scene.xml, survey.xml
    ScanCampaign.run()  survey.xml           -> helios -> *.xyz per leg
    ScanCampaign.collect()                   -> labelled *.ply point clouds

What this module decides for you
--------------------------------
**Indoor vs outdoor, per scan position, automatically.** The building
footprint is recovered by rasterising the scene's vertical geometry into
an occupancy grid and flood-filling from outside, exactly the occupancy
grid idea in Noichl et al. (2024) section 3.1. Positions in an enclosed
cell get the indoor preset; positions outside get the outdoor one. No
manual tagging, and no reliance on IFC storey/space semantics, which the
sceneparts have already thrown away.

**Different settings for the two cases.** See :mod:`faro` for the
presets and the reasoning: indoor is 1/4 over the full -60..+90 dome;
outdoor is 1/2 (needed to hold 2500 pts/m^2 at 50 m) over a reduced
-30..+60 vertical field.

**Outdoor legs only sweep the azimuth that contains the building.** A
scanner standing off a facade spends most of a 360 deg turn measuring
nothing. The sector subtending the footprint is computed per position and
padded by ``azimuth_margin_deg``. At the outdoor preset's 0.50 deg/s this
is the difference between a 12-minute leg and a typical 2-3 minute one,
and it removes a large volume of stray ground returns.

**The outdoor ring is checked against an enlarged bounding box.** Scan
positions are expected within the scene bbox grown by
``outdoor_margin_m`` (default 5 m) in XY. Positions beyond it are
reported: at that distance a Focus is mostly recording sky, and the
quality criteria stop being satisfiable.

Mesh format
-----------
HELIOS++ reads Wavefront OBJ only -- its ``objloader`` is the sole mesh
loader. :func:`ply_to_obj` converts the polygonal PLY written by
:mod:`ifc_to_ply`. It is the single conversion point in the package;
``pipeline._convert_to_obj`` delegates to it.

Faces with more than four vertices are **triangulated** on the way into
the simulator (:func:`triangulate_faces`), respecting the zero-width
bridges that :mod:`ifc_to_ply` uses to encode holes. HELIOS++
handles triangles and quads, but not larger polygons: on the Valencia
model the n-gon faces (slab tops and bottoms with openings, walls with
openings) were mostly not hit by the rays, so elements embedded in those
slabs received points that a real scanner could never record. Triangles
and quads are written unchanged, and the PLY files themselves stay
polygonal; only the OBJ given to HELIOS++ is triangulated.
"""
from __future__ import annotations

import csv
import math
import os
import re
import shutil
import struct
import subprocess
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .faro import DENSITY_PRESETS, ScanSettings, preset
from .partset import part_names, resolve_parts, sidecar
from .progress import Progress

__all__ = [
    "read_mesh",
    "ply_to_obj",
    "write_obj",
    "triangulate_faces",
    "prepare_sceneparts",
    "validate_sceneparts",
    "Footprint",
    "build_footprint",
    "ScanPosition",
    "ScanCampaign",
    "StationInsideSolidError",
    "CONTEXT_ID_BASE",
    "read_context_table",
    "write_point_cloud_ply",
    "ground_truth_normals",
    "class_colours",
    "CLASS_COLOURS",
]

_MESH_EXT = (".ply", ".obj")

#: Scene-part ids of context geometry (``--context-dir``) start here: far above any element's
#: part or master id, so a context return can never be mistaken for an element.
CONTEXT_ID_BASE = 1_000_000


# --------------------------------------------------------------------------
# Mesh I/O
# --------------------------------------------------------------------------

def _read_ply(path: str) -> Tuple[np.ndarray, List[List[int]]]:
    with open(path, "rb") as fh:
        header: List[str] = []
        while True:
            raw = fh.readline()
            if not raw:
                raise ValueError(f"{path}: PLY header never terminated")
            line = raw.decode("ascii", "replace").strip()
            header.append(line)
            if line == "end_header":
                break

        fmt = next((h.split()[1] for h in header if h.startswith("format")), None)
        n_vert = n_face = 0
        vprops: List[str] = []
        element = None
        for h in header:
            parts = h.split()
            if parts[:1] == ["element"]:
                element = parts[1]
                if element == "vertex":
                    n_vert = int(parts[2])
                elif element == "face":
                    n_face = int(parts[2])
            elif parts[:1] == ["property"] and element == "vertex":
                vprops.append(parts[1])

        # Only the layouts this package writes are supported; anything else
        # should go through a real mesh library rather than be half-parsed.
        if vprops[:3] != ["double", "double", "double"] and fmt != "ascii":
            raise ValueError(
                f"{path}: expected 3 double vertex properties, got {vprops}"
            )

        if fmt == "ascii":
            body = fh.read().decode("ascii", "replace").split("\n")
            body = [ln for ln in body if ln.strip()]
            verts = np.array(
                [[float(x) for x in ln.split()[:3]] for ln in body[:n_vert]],
                dtype=np.float64,
            )
            faces = [
                [int(x) for x in ln.split()[1:]]
                for ln in body[n_vert : n_vert + n_face]
            ]
        elif fmt == "binary_little_endian":
            verts = np.frombuffer(fh.read(n_vert * 24), dtype="<f8").reshape(-1, 3)
            faces = []
            for _ in range(n_face):
                count = struct.unpack("<B", fh.read(1))[0]
                faces.append(
                    list(np.frombuffer(fh.read(4 * count), dtype="<i4").astype(int))
                )
        else:
            raise ValueError(f"{path}: unsupported PLY format {fmt!r}")

    return verts, faces


def _read_obj(path: str) -> Tuple[np.ndarray, List[List[int]]]:
    verts: List[List[float]] = []
    faces: List[List[int]] = []
    with open(path, "r") as fh:
        for line in fh:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                # OBJ indices are 1-based and may be v/vt/vn triples.
                faces.append([int(tok.split("/")[0]) - 1 for tok in line.split()[1:]])
    return np.asarray(verts, dtype=np.float64), faces


def read_mesh(path: str) -> Tuple[np.ndarray, List[List[int]]]:
    """Read a .ply or .obj mesh as ``(vertices (N,3), list of index loops)``."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".ply":
        return _read_ply(path)
    if ext == ".obj":
        return _read_obj(path)
    raise ValueError(f"unsupported mesh format {ext!r} for {path}")


def _face_frame(P: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """In-plane axes (u, v) of a polygon from its Newell normal."""
    n = np.zeros(3)
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        n += np.array([(a[1] - b[1]) * (a[2] + b[2]),
                       (a[2] - b[2]) * (a[0] + b[0]),
                       (a[0] - b[0]) * (a[1] + b[1])])
    ln = np.linalg.norm(n)
    if ln < 1e-15:
        return np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    n /= ln
    ref = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, ref); u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def _band_split(Q: np.ndarray, eps: float) -> List[np.ndarray]:
    """Split a closed 2-D loop into trapezoids (as 2-D corner arrays).

    Scan-line decomposition with the even-odd rule: between consecutive
    vertex heights, the loop's edges crossing the band are sorted by x and
    paired. A zero-width bridge contributes two coincident edges, which
    pair up into a zero-width piece and are dropped, so bridged holes come
    out as holes without having to be recognised.
    """
    n = len(Q)
    ys = np.unique(np.round(Q[:, 1], 12))
    E = [(Q[i], Q[(i + 1) % n]) for i in range(n)]
    E = [(p, q) for p, q in E if abs(p[1] - q[1]) > eps]  # horizontal edges bound no band
    out: List[np.ndarray] = []
    for y0, y1 in zip(ys[:-1], ys[1:]):
        if y1 - y0 <= eps:
            continue
        ym = 0.5 * (y0 + y1)
        xs = []
        for p, q in E:
            lo, hi = (p, q) if p[1] < q[1] else (q, p)
            if lo[1] <= ym < hi[1]:
                t0 = (y0 - lo[1]) / (hi[1] - lo[1]); t1 = (y1 - lo[1]) / (hi[1] - lo[1])
                x0 = lo[0] + t0 * (hi[0] - lo[0]); x1 = lo[0] + t1 * (hi[0] - lo[0])
                xs.append((0.5 * (x0 + x1), x0, x1))
        xs.sort()
        for k in range(0, len(xs) - 1, 2):
            _, a0, a1 = xs[k]; _, b0, b1 = xs[k + 1]
            if (b0 - a0) <= eps and (b1 - a1) <= eps:
                continue  # zero-width: a bridge
            out.append(np.array([[a0, y0], [b0, y0], [b1, y1], [a1, y1]]))
    return out


def triangulate_faces(
    verts: np.ndarray, faces: Sequence[Sequence[int]], max_degree: int = 4
) -> Tuple[np.ndarray, List[List[int]]]:
    """Triangulate every face with more than ``max_degree`` vertices.

    Returns ``(verts, faces)``; new vertices are appended after the
    original ones. Triangles and (by default) quads are kept as they are,
    since HELIOS++ handles both. Larger polygons -- including the bridged
    loops :mod:`ifc_to_ply` writes for faces with holes -- are cut into
    horizontal bands in the face's own plane (even-odd rule), and each band
    piece into two triangles. Corners are shared between neighbouring
    bands, so the result has no gaps; the covered area equals the
    polygon's area minus its holes.

    Triangles are oriented like the input loop.
    """
    V = np.asarray(verts, dtype=np.float64)
    extra: List[np.ndarray] = []
    key: Dict[Tuple[float, float, float], int] = {}
    base = len(V)

    def vid(p3: np.ndarray) -> int:
        k = (round(float(p3[0]), 9), round(float(p3[1]), 9), round(float(p3[2]), 9))
        if k not in key:
            key[k] = base + len(extra)
            extra.append(p3)
        return key[k]

    out: List[List[int]] = []
    for f in faces:
        if len(f) <= max_degree:
            out.append(list(f))
            continue
        P = V[list(f)]
        u, v = _face_frame(P)
        c = P.mean(axis=0)
        n = np.cross(u, v)
        Q = np.c_[(P - c) @ u, (P - c) @ v]
        area2 = float(np.sum(Q[:, 0] * np.roll(Q[:, 1], -1) - np.roll(Q[:, 0], -1) * Q[:, 1]))
        h = float(np.mean((P - c) @ n))  # plane offset (faces are planar)
        scale = max(float(np.ptp(Q, axis=0).max()), 1e-12)
        for T in _band_split(Q, 1e-9 * scale):
            ids = [vid(c + x * u + y * v + h * n) for x, y in T]
            for tri in ((ids[0], ids[1], ids[2]), (ids[0], ids[2], ids[3])):
                if len(set(tri)) < 3:
                    continue
                out.append(list(tri) if area2 >= 0 else [tri[0], tri[2], tri[1]])
    if extra:
        V = np.vstack([V, np.asarray(extra)])
    return V, out


def write_obj(
    path: str,
    verts: np.ndarray,
    faces: Sequence[Sequence[int]],
    comments: Sequence[str] = (),
) -> str:
    """Write a Wavefront OBJ with the faces exactly as given.

    Nothing is triangulated, welded or re-ordered here; :func:`ply_to_obj`
    triangulates n-gons before calling this. Indices are written 1-based
    per the format.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w") as fh:
        for c in comments:
            fh.write(f"# {c}\n")
        for x, y, z in verts:
            # float() is load-bearing: repr(np.float64(0.0)) is the string
            # "np.float64(0.0)" on NumPy >= 2, which produces an OBJ that no
            # loader - HELIOS++ included - can read.
            fh.write(f"v {float(x)!r} {float(y)!r} {float(z)!r}\n")
        for face in faces:
            fh.write("f " + " ".join(str(i + 1) for i in face) + "\n")
    return path


def ply_to_obj(src: str, dst: str, comment: str = "", triangulate: bool = True) -> str:
    """Convert a PLY or OBJ mesh to an OBJ that HELIOS++ reads correctly.

    Faces with more than four vertices are cut into triangles
    (:func:`triangulate_faces`); HELIOS++ does not hit them reliably
    otherwise. ``triangulate=False`` keeps every face as it is.
    """
    verts, faces = read_mesh(src)
    comments = [f"converted from {os.path.basename(src)} by asbuiltbench"]
    if triangulate:
        verts, faces = triangulate_faces(verts, faces)
        comments.append("faces with more than 4 vertices triangulated (band split)")
    if comment:
        comments.append(comment)
    return write_obj(dst, verts, faces, comments)


def _has_geometry(path: str) -> bool:
    """Does this mesh file actually contain a surface?

    Checks for at least one face *and* at least one vertex. A file with
    vertices but no faces is a point set, not a scannable surface, and a ray
    tracer will simply never hit it.
    """
    try:
        verts, faces = read_mesh(path)
    except Exception:
        return False
    return len(verts) > 0 and len(faces) > 0


def validate_sceneparts(parts_dir: str) -> Dict[str, List[str]]:
    """Report sceneparts that would contribute nothing to a simulated scan.

    Returns a dict with ``empty`` (no faces or no vertices), ``unreadable``
    and ``degenerate`` (every face has zero area) file lists. Cheap enough
    to run before a long HELIOS++ job, and much easier to act on than an
    inexplicably sparse point cloud afterwards.
    """
    out: Dict[str, List[str]] = {"empty": [], "unreadable": [], "degenerate": []}
    for name, path in sorted(resolve_parts(parts_dir).items()):
        try:
            verts, faces = read_mesh(path)
        except Exception:
            out["unreadable"].append(name)
            continue
        if len(verts) == 0 or len(faces) == 0:
            out["empty"].append(name)
            continue
        area = 0.0
        for f in faces:
            p = verts[list(f)]
            area += float(
                np.linalg.norm(np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0))
            )
        if area <= 1e-12:
            out["degenerate"].append(name)
    return out


def prepare_sceneparts(
    ply_dir: str, obj_dir: str, progress: Optional[bool] = None
) -> List[str]:
    """Convert a directory of PLY sceneparts into the OBJ dir HELIOS++ needs.

    Any file already in OBJ is copied. ``elements.csv`` (the IFC identity
    table from :mod:`ifc_to_ply`) is copied alongside so the ground-truth
    chain survives the conversion.
    """
    os.makedirs(obj_dir, exist_ok=True)
    parts = resolve_parts(ply_dir)
    names = sorted(parts)
    written = []
    with Progress(
        sum(1 for n in names if os.path.splitext(n)[1].lower() in _MESH_EXT),
        "ply->obj",
        enabled=progress,
    ) as bar:
        for name in names:
            src = parts[name]
            stem, ext = os.path.splitext(name)
            if ext.lower() == ".ply":
                written.append(ply_to_obj(src, os.path.join(obj_dir, stem + ".obj")))
                bar.update(1, name[:40])
            elif ext.lower() == ".obj":
                # Rewritten rather than copied, so n-gons get triangulated.
                written.append(ply_to_obj(src, os.path.join(obj_dir, name)))
                bar.update(1, name[:40])
    el = sidecar(ply_dir, "elements.csv")
    if el:
        shutil.copy(el, os.path.join(obj_dir, "elements.csv"))
    empty = [p for p in written if not _has_geometry(p)]
    if empty:
        # HELIOS++ does not complain about an empty scene part: it loads it,
        # contributes nothing, and still consumes a part id -- so the
        # ground-truth label table silently gains an entry that can never be
        # hit. Better to say so here.
        raise ValueError(
            f"{len(empty)} of {len(written)} sceneparts contain no geometry, "
            f"e.g. {', '.join(os.path.basename(p) for p in empty[:3])}. "
            f"HELIOS++ would load them as empty parts and still assign them "
            f"ids, putting unhittable entries in the ground-truth table."
        )
    if not written:
        raise ValueError(f"no .ply/.obj sceneparts found in {ply_dir}")
    return written


# --------------------------------------------------------------------------
# Footprint / indoor-outdoor classification
# --------------------------------------------------------------------------

@dataclass
class Footprint:
    """Occupancy grid of the scene's vertical geometry, plus interior mask.

    ``occupied`` marks cells crossed by wall-like geometry in the analysis
    z-band; ``interior`` marks free cells that a flood fill from the grid
    border could not reach, i.e. enclosed space.
    """

    origin: Tuple[float, float]  # world XY of cell (0, 0) corner
    cell_size: float
    occupied: np.ndarray  # (ny, nx) bool
    interior: np.ndarray  # (ny, nx) bool
    z_min: float
    z_max: float
    band: Tuple[float, float]

    def cell_of(self, x: float, y: float) -> Tuple[int, int]:
        ix = int(math.floor((x - self.origin[0]) / self.cell_size))
        iy = int(math.floor((y - self.origin[1]) / self.cell_size))
        return iy, ix

    def in_grid(self, iy: int, ix: int) -> bool:
        return 0 <= iy < self.occupied.shape[0] and 0 <= ix < self.occupied.shape[1]

    def classify(self, x: float, y: float) -> str:
        """``"indoor"``, ``"outdoor"`` or ``"occupied"`` for a world XY."""
        iy, ix = self.cell_of(x, y)
        if not self.in_grid(iy, ix):
            return "outdoor"
        if self.occupied[iy, ix]:
            return "occupied"
        return "indoor" if self.interior[iy, ix] else "outdoor"

    def occupied_points(self) -> np.ndarray:
        """World XY centres of occupied cells, as an (M, 2) array."""
        iy, ix = np.nonzero(self.occupied)
        return np.column_stack(
            [
                self.origin[0] + (ix + 0.5) * self.cell_size,
                self.origin[1] + (iy + 0.5) * self.cell_size,
            ]
        )

    @property
    def bounds(self) -> Tuple[float, float, float, float]:
        ny, nx = self.occupied.shape
        return (
            self.origin[0],
            self.origin[1],
            self.origin[0] + nx * self.cell_size,
            self.origin[1] + ny * self.cell_size,
        )


def _slice_samples(
    verts: np.ndarray,
    faces: Sequence[Sequence[int]],
    z_levels: Sequence[float],
    step: float,
) -> np.ndarray:
    """XY samples where the mesh crosses each horizontal plane in ``z_levels``.

    Two earlier approaches both fail here and are worth naming, because
    both look plausible and both silently produce an empty footprint:

    * Rasterising *vertices* leaves a wall-shaped hole -- an 8 m wall face
      has four corners and nothing in between.
    * Rasterising face *edges* is barely better. A wall's horizontal edges
      sit at the floor and at the ceiling, outside any sensible analysis
      band, so only the four vertical corner edges survive the band filter
      and the grid ends up marking corners only. Measured on a closed
      8 x 6 m room: 8 occupied cells and zero interior cells, i.e. the
      flood fill walked straight through the walls.

    Slicing the faces themselves is what actually works: for each face and
    each level, the polygon-plane crossings are paired into segments and
    those segments are sampled at ``step``. Horizontal faces (floors,
    ceilings) produce no crossings and drop out for free, which is exactly
    the filtering the band was trying to do anyway.
    """
    out: List[np.ndarray] = []
    for face in faces:
        loop = verts[list(face)]
        zs = loop[:, 2]
        nxt = np.roll(loop, -1, axis=0)
        z0, z1 = zs, nxt[:, 2]
        for z in z_levels:
            d0, d1 = z0 - z, z1 - z
            crossing = (d0 > 0) != (d1 > 0)
            if crossing.sum() < 2:
                continue
            t = (d0[crossing] / (d0[crossing] - d1[crossing]))[:, None]
            pts = loop[crossing] + t * (nxt[crossing] - loop[crossing])
            # Pair crossings along the sweep line: sort by whichever of x/y
            # varies more, then take consecutive pairs (a simple polygon
            # always yields an even number of crossings).
            axis = 0 if np.ptp(pts[:, 0]) >= np.ptp(pts[:, 1]) else 1
            pts = pts[np.argsort(pts[:, axis])]
            for a, b in zip(pts[0::2], pts[1::2]):
                length = float(np.linalg.norm(b - a))
                n = max(int(math.ceil(length / step)), 1)
                s = np.linspace(0.0, 1.0, n + 1)[:, None]
                out.append(a[None, :] + s * (b - a)[None, :])
    if not out:
        return np.empty((0, 3))
    return np.vstack(out)


def build_footprint(
    parts_dir: str,
    cell_size: float = 0.1,
    band: Tuple[float, float] = (0.3, 2.8),
    n_levels: int = 7,
    close_gaps: int = 1,
    progress: Optional[bool] = None,
) -> Footprint:
    """Rasterise the scene's wall-like geometry and find enclosed space.

    Parameters
    ----------
    parts_dir:
        Directory of scenepart meshes (.ply or .obj).
    cell_size:
        Grid resolution in metres. Noichl et al. use a 0.5 m voxel grid
        for candidate validity; 0.1 m is used here instead because this
        grid also has to *seal* the building against the flood fill, and
        a 0.5 m cell will not resolve a doorway reveal from a wall.
    band:
        Height band above the scene's lowest point to analyse, in metres,
        sliced at ``n_levels`` heights whose occupancy is then unioned.
        The top of the band must sit **above door head height**, hence the
        2.8 m default: a doorway is a real hole in the wall, and if every
        slice falls below the door head the flood fill escapes through it
        and the whole room is classified as outdoor. Slicing up to 2.8 m
        catches the solid lintel above the opening and seals the room,
        while the lower slices still resolve the actual wall lines. Raise
        the top for tall industrial doors; lower the bottom below 0.3 m
        only if you want plinths and skirting in the footprint.
    n_levels:
        Number of horizontal slices taken across ``band``.
    close_gaps:
        Binary-dilation iterations applied before the flood fill, to seal
        hairline gaps at element joints. Each iteration thickens walls by
        one cell, so keep it small.

    Raises if the band contains no geometry, which is the usual symptom of
    a model in millimetres or with an unexpected up-axis.
    """
    from scipy import ndimage

    parts = resolve_parts(parts_dir)
    files = sorted(parts)
    if not files:
        raise ValueError(f"no meshes in {parts_dir}")

    meshes = []
    all_bounds = []
    with Progress(len(files), "reading meshes", enabled=progress) as bar:
        for name in files:
            verts, faces = read_mesh(parts[name])
            bar.update(1, name[:40])
            if len(verts) == 0:
                continue
            all_bounds.append((verts.min(axis=0), verts.max(axis=0)))
            meshes.append((verts, faces))

    if not all_bounds:
        raise ValueError(f"every mesh in {parts_dir} was empty")

    lo = np.min([b[0] for b in all_bounds], axis=0)
    hi = np.max([b[1] for b in all_bounds], axis=0)
    z_lo, z_hi = lo[2] + band[0], lo[2] + band[1]
    if z_lo >= hi[2]:
        raise ValueError(
            f"the analysis band starts at z={z_lo:.3f} but the scene tops out at "
            f"{hi[2]:.3f}. Check the model's units (a model in millimetres looks "
            f"like this) and its up-axis."
        )
    # Irrational-ish offsets keep slice planes off vertex heights, where a
    # face lying exactly in the plane would give degenerate crossings.
    levels = np.linspace(z_lo, min(z_hi, hi[2] - 1e-6), n_levels) + 1e-4

    with Progress(len(meshes), "slicing footprint", enabled=progress) as bar:
        samples = []
        for v, f in meshes:
            samples.append(_slice_samples(v, f, levels, cell_size * 0.5))
            bar.update(1)
    samples = [s for s in samples if len(s)]
    if not samples:
        raise ValueError(
            f"no vertical geometry crosses z={z_lo:.3f}..{z_hi:.3f} (scene z range "
            f"{lo[2]:.3f}..{hi[2]:.3f}). Check the model's units and up-axis, "
            f"or widen `band`."
        )
    in_band = np.vstack(samples)

    # One free cell of padding all round guarantees the flood fill has a
    # connected exterior to start from even if geometry touches the bbox.
    pad = 2
    origin = (lo[0] - pad * cell_size, lo[1] - pad * cell_size)
    nx = int(math.ceil((hi[0] - lo[0]) / cell_size)) + 2 * pad
    ny = int(math.ceil((hi[1] - lo[1]) / cell_size)) + 2 * pad
    occupied = np.zeros((ny, nx), dtype=bool)

    ix = np.floor((in_band[:, 0] - origin[0]) / cell_size).astype(int)
    iy = np.floor((in_band[:, 1] - origin[1]) / cell_size).astype(int)
    keep = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    occupied[iy[keep], ix[keep]] = True

    sealed = occupied
    if close_gaps > 0:
        sealed = ndimage.binary_dilation(occupied, iterations=close_gaps)

    free = ~sealed
    labels, _ = ndimage.label(free)  # 4-connectivity: diagonals do not leak
    border = set(labels[0, :]) | set(labels[-1, :]) | set(labels[:, 0]) | set(labels[:, -1])
    border.discard(0)
    interior = free & ~np.isin(labels, list(border))

    return Footprint(
        origin=origin,
        cell_size=cell_size,
        occupied=occupied,
        interior=interior,
        z_min=float(lo[2]),
        z_max=float(hi[2]),
        band=(float(z_lo), float(z_hi)),
    )


# --------------------------------------------------------------------------
# Azimuth aiming
# --------------------------------------------------------------------------

def _azimuth_deg(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """HELIOS++ head azimuth: degrees counter-clockwise from +Y.

    The wiki defines ``headRotateStart/Stop_deg`` as counter-clockwise
    from the positive y-axis, which is 90 deg behind the usual atan2
    convention (+Y itself must map to 0, and -X to 90).
    """
    return np.degrees(np.arctan2(dy, dx)) - 90.0


def aiming_sector(
    x: float, y: float, targets: np.ndarray, margin_deg: float = 10.0
) -> Tuple[float, float]:
    """Smallest azimuth arc from (x, y) covering ``targets``, plus margin.

    Returns ``(start_deg, stop_deg)`` with ``stop > start``, suitable for
    ``headRotateStart_deg``/``headRotateStop_deg``. Falls back to a full
    turn when the padded arc would wrap anyway.
    """
    if len(targets) == 0:
        return 0.0, 360.0
    ang = np.sort(np.mod(_azimuth_deg(targets[:, 0] - x, targets[:, 1] - y), 360.0))
    if len(ang) == 1:
        centre = float(ang[0] - margin_deg) % 360.0
        return centre, centre + 2.0 * margin_deg

    # The covering arc is the complement of the largest angular gap.
    gaps = np.diff(np.concatenate([ang, ang[:1] + 360.0]))
    k = int(np.argmax(gaps))
    start = float(ang[(k + 1) % len(ang)])
    span = 360.0 - float(gaps[k])

    start -= margin_deg
    span += 2.0 * margin_deg
    if span >= 360.0:
        return 0.0, 360.0
    # Normalise the start into [0, 360); stop may legitimately exceed 360
    # for a sector straddling the +Y axis, which HELIOS++ handles as a
    # continuous rotation.
    return float(start % 360.0), float(start % 360.0 + span)


# --------------------------------------------------------------------------
# Campaign
# --------------------------------------------------------------------------

class StationInsideSolidError(ValueError):
    """Scan positions that lie inside an element's solid."""

    def __init__(self, bad):
        self.bad = list(bad)
        lines = [f"  {p.name} ({p.x:.3f}, {p.y:.3f}, {p.z:.3f}) inside {w}" for p, w in self.bad]
        super().__init__(
            f"{len(self.bad)} scan position(s) inside solid geometry; HELIOS++ would "
            f"scan from inside the element (use --drop-invalid to remove them):\n"
            + "\n".join(lines)
        )


@dataclass
class ScanPosition:
    """One scan position, with its resolved placement and settings."""

    name: str
    x: float
    y: float
    z: float
    placement: str = ""  # "indoor" | "outdoor"
    settings: Optional[ScanSettings] = None
    warnings: List[str] = field(default_factory=list)

    @property
    def xy(self) -> Tuple[float, float]:
        return (self.x, self.y)


def _fmt(v: float) -> str:
    return f"{v:.6f}"


def _comment(text: str) -> str:
    """Wrap text as an XML comment, defusing the ``--`` sequence.

    XML forbids ``--`` inside a comment, and the natural phrasing of these
    annotations ("inside_c: indoor -- 1/4 ...") hits that immediately: the
    survey then fails to parse before HELIOS++ ever sees it.
    """
    return f"<!-- {text.replace('--', '-')} -->"


@dataclass
class ScanCampaign:
    """Plan, write and run a TLS campaign over a sceneparts directory.

    Parameters
    ----------
    sceneparts_dir:
        Directory of per-element meshes from :mod:`ifc_to_ply`. PLY is
        converted to OBJ in ``workspace_dir`` before use.
    positions:
        Scan positions. ``z`` is the height of the scanner's mirror centre
        (see note 8 in ``data/scanners_faro.xml``), typically ~1.5 m.
    workspace_dir:
        Where the campaign is assembled: scenes, surveys, converted
        sceneparts and the scanner/platform profiles all land under
        ``<workspace_dir>/data/...``. This is **not** a HELIOS++ install.
        A conda install (`conda install -c conda-forge helios`) puts
        ``helios`` on PATH and ships no asset tree, and writing into a
        conda env would be wiped by the next environment rebuild anyway.
        HELIOS++ resolves relative asset paths against the directories
        given by ``--assets``, which :meth:`helios_command` supplies.
    helios_exe:
        The executable. Found on PATH by default.
    assets_dirs:
        Extra ``--assets`` search paths, for referencing HELIOS++'s own
        sample scanners/platforms/scenes. Not needed for the defaults:
        the scanner and platform profiles this package ships are copied
        into the workspace.
    scanner_ref / platform_ref:
        Survey ``scanner=`` / ``platform=`` attributes. Both default to
        profiles shipped with this package (see ``data/``). The platform
        deliberately mounts the scanner at z=0 so a leg's z is the mirror
        height -- HELIOS++'s stock tripod adds 1.5 m on top.
    scanner_height_m:
        Used only to fill in ``z`` for positions given without one.
    context_dirs:
        Extra sceneparts directories (architecture, services, site clutter)
        that occlude and return points but are not in the ground truth.
        Their parts get ids from :data:`CONTEXT_ID_BASE` up and are listed
        in ``context.csv`` next to ``scene.xml``, not in ``links.csv`` /
        ``ground_truth.csv``.
    outdoor_margin_m:
        The scene bbox is grown by this much in XY to define where outdoor
        positions are expected. Positions beyond it are warned about.
    """

    sceneparts_dir: str
    positions: Sequence[ScanPosition]
    workspace_dir: str
    job_name: str = "ifc_scan"
    helios_exe: str = "helios"
    assets_dirs: Sequence[str] = ()
    scanner_ref: str = "data/scanners_faro.xml#faro_focus_s350"
    platform_ref: str = "data/platforms_tls.xml#tripod"
    scanner_height_m: float = 1.5
    outdoor_margin_m: float = 5.0
    azimuth_margin_deg: float = 10.0
    cell_size: float = 0.1
    band: Tuple[float, float] = (0.3, 2.0)
    indoor_settings: Optional[ScanSettings] = None
    outdoor_settings: Optional[ScanSettings] = None
    strict: bool = True
    density: str = "survey"
    progress: Optional[bool] = None

    context_dirs: Sequence[str] = ()
    reclassify: bool = False
    drop_invalid: bool = False
    check_solids: bool = True

    footprint: Optional[Footprint] = field(default=None, init=False)
    dropped: List[ScanPosition] = field(default_factory=list, init=False)
    n_reclassified: int = field(default=0, init=False)
    scene_path: Optional[str] = field(default=None, init=False)
    survey_path: Optional[str] = field(default=None, init=False)
    obj_dir: Optional[str] = field(default=None, init=False)

    # -- planning ---------------------------------------------------------
    def plan(self) -> List[ScanPosition]:
        """Resolve every position's placement and attach validated scan settings.

        The placement (indoor/outdoor) comes from one 3-D decision, made at
        the station's own z: the 5th column of ``positions.txt`` written by
        ``plan``, or, when that is missing (hand-written positions) or
        ``reclassify`` is set, :meth:`planning.Occupancy.placement_at` on an
        occupancy built once here. The XY footprint is still used, but only
        for the outdoor aiming sector and the bbox warnings.

        A station inside an element (winding number, :mod:`solids`) raises
        :class:`StationInsideSolidError`, or is removed with
        ``drop_invalid`` (listed in :attr:`dropped`).
        """
        self.footprint = build_footprint(
            self.sceneparts_dir,
            cell_size=self.cell_size,
            band=self.band,
            progress=self.progress,
        )
        fp = self.footprint
        targets = fp.occupied_points()
        x0, y0, x1, y1 = fp.bounds
        m = self.outdoor_margin_m

        indoor = self.indoor_settings or preset("indoor", self.density)
        outdoor_base = self.outdoor_settings or preset("outdoor", self.density)
        indoor.validate(strict=self.strict)
        outdoor_base.validate(strict=self.strict)

        positions = list(self.positions)
        if self.check_solids and positions:
            from .solids import SolidIndex

            idx = SolidIndex.from_parts(self.sceneparts_dir, progress=self.progress,
                                        extra_dirs=self.context_dirs)
            where = idx.containing(np.array([[p.x, p.y, p.z] for p in positions]))
            bad = [(p, w) for p, w in zip(positions, where) if w]
            if bad and not self.drop_invalid:
                raise StationInsideSolidError(bad)
            for p, w in bad:
                p.warnings.append(f"inside solid {w}; dropped")
            self.dropped = [p for p, _ in bad]
            positions = [p for p, w in zip(positions, where) if not w]
            self.positions = positions

        todo = [p for p in positions if self.reclassify or p.placement not in ("indoor", "outdoor")]
        if todo:
            from .planning import build_occupancy

            occ = build_occupancy(self.sceneparts_dir, progress=self.progress,
                                  extra_dirs=self.context_dirs)
            kinds = occ.placement_at(np.array([[p.x, p.y, p.z] for p in todo]))
            for p, k in zip(todo, kinds):
                p.placement = k
            self.n_reclassified = len(todo)

        for pos in positions:
            kind = pos.placement
            prefix = pos.name.split("_", 1)[0]
            if prefix in ("indoor", "outdoor") and prefix != kind:
                pos.warnings.append(
                    f"name says {prefix} but the 3-D placement at z={pos.z:g} is "
                    f"{kind}; scanned with the {kind} preset"
                )

            if kind == "indoor":
                pos.settings = (
                    preset("indoor", self.density)
                    if self.indoor_settings is None
                    else indoor
                )
                if not (fp.z_min <= pos.z <= fp.z_max):
                    pos.warnings.append(
                        f"z={pos.z:g} is outside the building's height range "
                        f"[{fp.z_min:.2f}, {fp.z_max:.2f}] yet it is placed indoor"
                    )
            else:
                s = (
                    preset("outdoor", self.density)
                    if self.outdoor_settings is None
                    else outdoor_base
                )
                start, stop = aiming_sector(
                    pos.x, pos.y, targets, self.azimuth_margin_deg
                )
                s.head_rotate_start_deg = start
                s.head_rotate_stop_deg = stop
                pos.settings = s
                if not (x0 - m <= pos.x <= x1 + m and y0 - m <= pos.y <= y1 + m):
                    pos.warnings.append(
                        f"position is outside the scene bbox enlarged by "
                        f"{m:g} m; at this stand-off the {s.quality.max_distance_m:g} m "
                        f"planning distance and the point-density requirement "
                        f"are unlikely to be met"
                    )
            pos.settings.validate(strict=self.strict)
        return list(positions)

    def estimated_output_bytes(self, fmt: str = "xyz") -> int:
        """Total output size for the planned campaign.

        Worth knowing before the run rather than after: at the default
        `survey` density a single indoor leg is ~2.7 GB of ASCII and an
        outdoor one ~6.5 GB, so a 40-station campaign is a few hundred GB.
        """
        return sum(
            p.settings.estimated_bytes(fmt) for p in self.positions if p.settings
        )

    # -- XML --------------------------------------------------------------
    def _data_dir(self, *parts: str) -> str:
        path = os.path.join(self.workspace_dir, "data", *parts)
        os.makedirs(path, exist_ok=True)
        return path

    def install_profiles(self) -> List[str]:
        """Copy this package's scanner/platform XML into the workspace.

        Keeps the workspace self-contained, so ``--assets <workspace>`` is
        the only search path a default campaign needs.
        """
        src_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
        dst_dir = self._data_dir()
        out = []
        for name in ("scanners_faro.xml", "platforms_tls.xml"):
            src = os.path.join(src_dir, name)
            if os.path.exists(src):
                dst = os.path.join(dst_dir, name)
                shutil.copy(src, dst)
                out.append(dst)
        return out

    def write_scene(self) -> str:
        """Convert sceneparts to OBJ and write ``scene.xml``.

        One ``<part>`` per element, ids assigned in sorted filename order.
        That id is what HELIOS++ reports as ``Hitobject_ID`` on every
        return, so it is the ground-truth label; ``links.csv`` records the
        mapping and merges in ``elements.csv`` when present.
        """
        scene_dir = self._data_dir("scenes", self.job_name)
        self.obj_dir = self._data_dir("sceneparts", self.job_name)
        prepare_sceneparts(self.sceneparts_dir, self.obj_dir, self.progress)

        objs = sorted(f for f in os.listdir(self.obj_dir) if f.endswith(".obj"))
        scene_id = f"{self.job_name}_scene"

        lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            "<document>",
            f'    <scene id="{scene_id}" name="{scene_id}">',
        ]
        for i, name in enumerate(objs):
            rel = os.path.join("data", "sceneparts", self.job_name, name).replace(
                os.sep, "/"
            )
            lines += [
                f'        <part id="{i}">',
                '            <filter type="objloader">',
                f'                <param type="string" key="filepath" value="{rel}" />',
                '                <param type="string" key="up" value="z" />',
                "            </filter>",
                "        </part>",
            ]
        ctx_rows = self._prepare_context(objs)
        for r in ctx_rows:
            lines += [
                f'        <part id="{r["context_id"]}">',
                '            <filter type="objloader">',
                f'                <param type="string" key="filepath" value="{r["scene_file"]}" />',
                '                <param type="string" key="up" value="z" />',
                "            </filter>",
                "        </part>",
            ]
        lines += ["    </scene>", "</document>", ""]

        ctx_csv = os.path.join(scene_dir, "context.csv")
        if ctx_rows:
            with open(ctx_csv, "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(ctx_rows[0]))
                wr.writeheader()
                wr.writerows(ctx_rows)
        elif os.path.exists(ctx_csv):
            os.remove(ctx_csv)

        self.scene_path = os.path.join(scene_dir, "scene.xml")
        with open(self.scene_path, "w") as fh:
            fh.write("\n".join(lines))

        # ground-truth table: part id -> mesh file -> IFC identity
        elements: Dict[str, Dict[str, str]] = {}
        el_csv = sidecar(self.sceneparts_dir, "elements.csv")
        if el_csv:
            with open(el_csv) as fh:
                for row in csv.DictReader(fh):
                    elements[os.path.splitext(row["filename"])[0]] = row

        # If the sceneparts came from a scheduled epoch they carry a
        # master_id that is stable across epochs; part_id is not, because
        # it renumbers whenever an element is absent (measured: every
        # element changed part_id between consecutive epochs). Carry the
        # stable id through so cross-epoch joins have something to use.
        master: Dict[str, str] = {}
        epoch_links = sidecar(self.sceneparts_dir, "links.csv")
        if epoch_links:
            with open(epoch_links) as fh:
                for row in csv.DictReader(fh):
                    if "master_id" in row:
                        master[os.path.splitext(row["file"])[0]] = row["master_id"]

        links = os.path.join(scene_dir, "links.csv")
        with open(links, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(
                ["part_id", "master_id", "file", "global_id", "ifc_class", "name"]
            )
            for i, name in enumerate(objs):
                stem = os.path.splitext(name)[0]
                meta = elements.get(stem, {})
                wr.writerow(
                    [
                        i,
                        master.get(stem, i),
                        name,
                        meta.get("global_id", ""),
                        meta.get("ifc_class", ""),
                        meta.get("name", ""),
                    ]
                )

        # Join in any as-built deviations so a single table maps
        # object_id -> IFC identity -> exactly how far it moved.
        try:
            from .deviations import write_ground_truth_table

            write_ground_truth_table(scene_dir, self.sceneparts_dir)
        except Exception:  # pragma: no cover - never block scene writing
            pass
        return self.scene_path

    def _prepare_context(self, element_objs: Sequence[str]) -> List[Dict[str, object]]:
        """Convert every context dir to OBJ under ``sceneparts/<job>/context/<k>/``.

        Returns one row per context part: ``context_id`` (from
        :data:`CONTEXT_ID_BASE`, in dir then sorted-filename order), the
        scene-relative OBJ path, the source mesh and its identity from the
        dir's ``elements.csv`` when present.
        """
        root = os.path.join(self.obj_dir, "context")
        if os.path.isdir(root):
            shutil.rmtree(root)  # stale parts from an earlier run would be picked up
        rows: List[Dict[str, object]] = []
        clash = set(element_objs)
        for k, cdir in enumerate(self.context_dirs):
            dest = os.path.join(root, f"{k:02d}")
            prepare_sceneparts(cdir, dest, self.progress)
            ident: Dict[str, Dict[str, str]] = {}
            el = sidecar(cdir, "elements.csv")
            if el:
                with open(el) as fh:
                    for row in csv.DictReader(fh):
                        ident[os.path.splitext(row.get("filename", ""))[0]] = row
            src = resolve_parts(cdir)
            src_by_stem = {os.path.splitext(n)[0]: pth for n, pth in src.items()}
            for name in sorted(f for f in os.listdir(dest) if f.endswith(".obj")):
                stem = os.path.splitext(name)[0]
                if name in clash:
                    raise ValueError(
                        f"context part {name} (from {cdir}) has the same name as an element "
                        f"being detected; the same geometry would be in the scene twice"
                    )
                meta = ident.get(stem, {})
                rows.append({
                    "context_id": CONTEXT_ID_BASE + len(rows),
                    "file": name,
                    "global_id": meta.get("global_id", ""),
                    "ifc_class": meta.get("ifc_class", ""),
                    "name": meta.get("name", ""),
                    "source_dir": os.path.abspath(cdir),
                    "mesh_path": src_by_stem.get(stem, ""),
                    "scene_file": os.path.join("data", "sceneparts", self.job_name, "context",
                                               f"{k:02d}", name).replace(os.sep, "/"),
                })
        return rows

    def write_survey(self) -> str:
        """Write ``survey.xml`` with one ``<leg>`` per planned position."""
        if self.footprint is None:
            self.plan()
        if self.scene_path is None:
            self.write_scene()

        self.install_profiles()
        scene_rel = (
            os.path.relpath(self.scene_path, self.workspace_dir).replace(os.sep, "/")
            + f"#{self.job_name}_scene"
        )
        survey_dir = self._data_dir("surveys", self.job_name)

        lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            "<document>",
            f'    <survey name="{self.job_name}"',
            f'            scene="{scene_rel}"',
            f'            platform="{self.platform_ref}"',
            f'            scanner="{self.scanner_ref}">',
        ]
        for pos in self.positions:
            s = pos.settings
            lines += [
                "",
                "        " + _comment(f"{pos.name} [{pos.placement}] {s.summary()}"),
            ]
            for w in pos.warnings:
                lines.append("        " + _comment(f"WARNING: {w}"))
            lines += [
                "        <leg>",
                f'            <platformSettings x="{_fmt(pos.x)}" y="{_fmt(pos.y)}" '
                f'z="{_fmt(pos.z)}" onGround="false" />',
                "            <scannerSettings",
                '                active="true"',
                f'                pulseFreq_hz="{s.pulse_freq_hz}"',
                # 9 decimals, not 6: the Focus's angular step is an exact
                # binary fraction (n * 360/40960) and HELIOS++ back-computes
                # scanFreq and head speed from this number. No reason to hand
                # it a rounded version of a value we know exactly.
                f'                verticalResolution_deg="{s.resolution_deg:.9f}"',
                f'                horizontalResolution_deg="{s.resolution_deg:.9f}"',
                f'                verticalAngleMin_deg="{_fmt(s.vertical_angle_min_deg)}"',
                f'                verticalAngleMax_deg="{_fmt(s.vertical_angle_max_deg)}"',
                f'                headRotateStart_deg="{_fmt(s.head_rotate_start_deg)}"',
                f'                headRotateStop_deg="{_fmt(s.head_rotate_stop_deg)}"',
                '                trajectoryTimeInterval_s="0.0" />',
                "        </leg>",
            ]
        lines += ["", "    </survey>", "</document>", ""]

        self.survey_path = os.path.join(survey_dir, "survey.xml")
        with open(self.survey_path, "w") as fh:
            fh.write("\n".join(lines))
        return self.survey_path

    # -- execution --------------------------------------------------------
    @property
    def output_root(self) -> str:
        return os.path.join(self.workspace_dir, "output")

    def helios_command(self, extra_args: Sequence[str] = ()) -> List[str]:
        """The exact command :meth:`run` would execute.

        Uses ``--assets`` rather than requiring the caller to sit inside a
        HELIOS++ source tree: relative asset paths in the survey and scene
        XML are resolved against every ``--assets`` directory, so the
        workspace is self-contained and the binary can live anywhere.
        """
        if self.survey_path is None:
            self.write_survey()
        exe = shutil.which(self.helios_exe) or self.helios_exe
        cmd = [exe, os.path.abspath(self.survey_path),
               "--assets", os.path.abspath(self.workspace_dir)]
        for extra in self.assets_dirs:
            cmd += ["--assets", os.path.abspath(extra)]
        cmd += ["--output", os.path.abspath(self.output_root)]
        return [*cmd, *extra_args]

    def run(
        self,
        extra_args: Sequence[str] = ("--rebuildScene",),
        check: bool = True,
    ) -> str:
        """Invoke HELIOS++ and return the output directory it wrote to.

        Output lands in ``<workspace_dir>/output/<job name>/<timestamp>/``.
        """
        cmd = self.helios_command(extra_args)
        if shutil.which(self.helios_exe) is None and not os.path.exists(self.helios_exe):
            raise FileNotFoundError(
                f"{self.helios_exe!r} not found on PATH. Install it with "
                f"`conda install -c conda-forge helios`, or pass helios_exe=."
            )
        proc = subprocess.run(
            cmd, cwd=self.workspace_dir, capture_output=True, text=True
        )
        if check and proc.returncode != 0:
            raise RuntimeError(
                f"HELIOS++ failed (exit {proc.returncode})\n"
                f"  command: {' '.join(cmd)}\n"
                f"  cwd:     {self.workspace_dir}\n"
                f"--- stderr ---\n{proc.stderr[-4000:]}"
            )
        return self.latest_output_dir()

    def latest_output_dir(self) -> str:
        base = os.path.join(self.output_root, self.job_name)
        if not os.path.isdir(base):
            raise FileNotFoundError(
                f"no HELIOS++ output under {base}; has the survey been run?"
            )
        runs = sorted(
            (d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d)))
        )
        if not runs:
            raise FileNotFoundError(f"{base} contains no run directories")
        return os.path.join(base, runs[-1])

    # -- collection -------------------------------------------------------
    @staticmethod
    def _prune_empty_outputs(output_dir: str) -> int:
        """Delete the empty per-leg files HELIOS++ leaves behind.

        A tripod is a *static* platform: it does not move, so there is no
        trajectory to record. HELIOS++ still creates one
        ``legNNN_trajectory.txt`` per leg and writes nothing into it -- the
        survey sets ``trajectoryTimeInterval_s="0.0"``, and the attribute
        is ignored for static platforms regardless. On a campaign with a
        hundred stations that is a hundred empty files sitting next to the
        point clouds, and nothing downstream reads them.

        Only zero-length files are removed, so a genuine trajectory (from a
        mobile platform, if this package ever gains one) is never touched.
        """
        removed = 0
        for name in sorted(os.listdir(output_dir)):
            path = os.path.join(output_dir, name)
            try:
                if os.path.isfile(path) and os.path.getsize(path) == 0:
                    os.remove(path)
                    removed += 1
            except OSError:
                pass
        return removed

    def _class_map(self, id_field: str) -> Dict[int, str]:
        """``object_id -> IFC class``, for colouring."""
        gt = os.path.join(os.path.dirname(self.scene_path or ""), "ground_truth.csv")
        out: Dict[int, str] = {}
        if self.scene_path and os.path.exists(gt):
            with open(gt) as fh:
                for row in csv.DictReader(fh):
                    key = int(row["master_id" if id_field == "master" else "object_id"])
                    out[key] = row.get("ifc_class", "")
        return out

    def _mesh_paths(self, id_field: str) -> Dict[int, str]:
        """``object_id -> mesh file`` for normal lookup, from ground_truth.csv."""
        gt = os.path.join(os.path.dirname(self.scene_path or ""), "ground_truth.csv")
        out: Dict[int, str] = {}
        if self.scene_path and os.path.exists(gt):
            with open(gt) as fh:
                for row in csv.DictReader(fh):
                    key = int(row["master_id" if id_field == "master" else "object_id"])
                    if row.get("as_built_path"):
                        out[key] = row["as_built_path"]
        return out

    def _context_map(self) -> Dict[int, Dict[str, str]]:
        """``context_id -> row`` of this scene's ``context.csv`` (empty without context)."""
        if not self.scene_path:
            return {}
        return read_context_table(os.path.join(os.path.dirname(self.scene_path), "context.csv"))

    def _id_map(self) -> Tuple[Dict[int, int], Dict[int, str]]:
        """``part_id -> master_id`` and ``part_id -> global_id`` for this scene."""
        links = os.path.join(
            os.path.dirname(self.scene_path or ""), "links.csv"
        )
        to_master: Dict[int, int] = {}
        to_gid: Dict[int, str] = {}
        if self.scene_path and os.path.exists(links):
            with open(links) as fh:
                for row in csv.DictReader(fh):
                    pid = int(row["part_id"])
                    to_master[pid] = int(row.get("master_id", pid) or pid)
                    to_gid[pid] = row.get("global_id", "")
        return to_master, to_gid

    def collect(
        self,
        output_dir: Optional[str] = None,
        dest_dir: Optional[str] = None,
        per_position: bool = False,
        merge: bool = True,
        id_field: str = "master",
        normals: bool = False,
        colour: bool = False,
        prune_empty: bool = True,
        binary: bool = True,
        report: bool = True,
    ) -> List[str]:
        """Turn HELIOS++ leg output into labelled PLY point clouds.

        HELIOS++ writes one ASCII file per scan position, each a fragment
        of the same cloud. By default only the **merged** cloud is written:
        the per-station clouds are recoverable from it at any time through
        the ``scan_position`` field, so keeping both is duplication. Pass
        ``per_position=True`` to write them out as separate files as well.

        Merging is not just concatenation -- the labels have to survive it.

        ``id_field``
            ``"master"`` (default) rewrites each point's ``object_id``
            from the scene-local ``part_id`` HELIOS++ reports to the
            **stable** ``master_id``. Scene part ids are assigned by sorted
            filename, so any scene missing elements -- every scheduled
            epoch -- numbers them differently: between two consecutive
            epochs of the same building, all 959 shared elements changed
            ``part_id``. Merging or comparing on that id silently
            mislabels the result. ``"part"`` keeps HELIOS++'s numbering
            for a single-scene workflow.

        ``prune_empty=True`` (default) first deletes the zero-length files
        HELIOS++ leaves in the output directory -- see
        :meth:`_prune_empty_outputs`.

        ``colour=True`` adds ``red green blue`` -- a synthetic per-class
        colour (white columns, grey slabs, orange walls) varied per element
        so adjacent same-class objects are distinguishable in a viewer. It
        is decoration: HELIOS++ exports no colour, and these values carry
        no measurement. See :func:`class_colours`.

        ``normals=True`` adds ``nx ny nz incidence_deg`` -- the *exact*
        face normal of the element each point hit, looked up from that
        element's mesh rather than estimated from neighbouring points. See
        :func:`ground_truth_normals`. Costs an extra pass over the cloud.

        Every point also gains a ``scan_position`` field, so a merged
        cloud can still be split by station, and the merge checks that
        every id it saw exists in the scene -- an id outside the table
        means HELIOS++ numbered parts differently than assumed, which
        would invalidate the labels rather than merely warn.
        """
        if id_field not in ("master", "part"):
            raise ValueError(f"id_field must be 'master' or 'part', got {id_field!r}")
        output_dir = output_dir or self.latest_output_dir()
        dest_dir = dest_dir or os.path.join(output_dir, "ply")
        os.makedirs(dest_dir, exist_ok=True)

        if prune_empty:
            self._prune_empty_outputs(output_dir)

        # Point legs only. HELIOS++ writes trajectory and full-waveform
        # files into the same directory with a .txt extension, so matching
        # on the extension alone would feed a trajectory ("X Y Z gpsTime
        # roll pitch yaw") to the point parser and silently mix seven-column
        # platform poses into the cloud.
        legs = sorted(
            f
            for f in os.listdir(output_dir)
            if os.path.splitext(f)[1].lower() in (".xyz", ".txt")
            and not f.endswith(("_trajectory.txt", "_fullwave.txt",
                                "_pulse.txt"))
        )
        if not legs:
            raise FileNotFoundError(
                f"{output_dir} contains no .xyz/.txt leg output. If the survey was "
                f"run with --lasOutput, collect() cannot read it; re-run without it."
            )

        to_master, to_gid = self._id_map()
        ctx = self._context_map()
        mesh_of = self._mesh_paths(id_field) if normals else {}
        class_of = self._class_map(id_field) if colour else {}
        if normals:
            mesh_of.update({c: r.get("mesh_path", "") for c, r in ctx.items() if r.get("mesh_path")})
        if colour:
            class_of.update({c: r.get("ifc_class", "") for c, r in ctx.items()})
        known = set(to_master) | set(ctx)
        written: List[str] = []
        merged: List[np.ndarray] = []
        unknown: Dict[int, int] = {}
        per_leg_counts: List[Tuple[str, int]] = []

        with Progress(len(legs), "collecting", enabled=self.progress) as bar:
            for i, leg in enumerate(legs):
                arr = _load_helios_rows(os.path.join(output_dir, leg))
                bar.update(1, f"{len(arr)} pts")
                if len(arr) == 0:
                    continue

                ids = arr[:, 8].astype(np.int64)
                if known:
                    missing = np.unique(ids[~np.isin(ids, list(known))])
                    for m in missing.tolist():
                        unknown[int(m)] = unknown.get(int(m), 0) + int((ids == m).sum())
                    if id_field == "master" and to_master:
                        lookup = np.full(max(to_master) + 1, -1, dtype=np.int64)
                        for pid, mid in to_master.items():
                            lookup[pid] = mid
                        safe = (ids >= 0) & (ids < len(lookup))
                        mapped = np.where(safe, lookup[np.clip(ids, 0, len(lookup) - 1)], -1)
                        # context ids are already stable: they pass through unchanged
                        mapped = np.where(ids >= CONTEXT_ID_BASE, ids, mapped)
                        arr = arr.copy()
                        arr[:, 8] = mapped

                # Which station a point came from, kept through the merge.
                arr = np.column_stack([arr, np.full(len(arr), i, dtype=np.float64)])
                if colour:
                    arr = np.column_stack(
                        [arr, class_colours(arr[:, 8], class_of)]
                    )
                if normals:
                    pos = self.positions[i] if i < len(self.positions) else None
                    origins = (
                        np.tile([pos.x, pos.y, pos.z], (len(arr), 1))
                        if pos is not None
                        else None
                    )
                    nrm, inc = ground_truth_normals(
                        arr, 8, mesh_of, origins, progress=False
                    )
                    arr = np.column_stack([arr, nrm, inc])
                merged.append(arr)
                per_leg_counts.append((leg, len(arr)))

                if per_position:
                    pos = self.positions[i] if i < len(self.positions) else None
                    stem = pos.name if pos else os.path.splitext(leg)[0]
                    dst = os.path.join(dest_dir, f"{stem}.ply")
                    write_point_cloud_ply(
                        dst, arr, binary=binary,
                        comments=_leg_comments(pos, leg) + [f"id_field {id_field}"],
                    )
                    written.append(dst)

        if merge and merged:
            allpts = np.vstack(merged)
            dst = os.path.join(dest_dir, f"{self.job_name}_merged.ply")
            write_point_cloud_ply(
                dst, allpts, binary=binary,
                comments=[
                    f"merged {len(merged)} scan positions of survey {self.job_name}",
                    f"{len(allpts)} points",
                    f"object_id is the {id_field}_id; join with ground_truth.csv",
                    f"object_id >= {CONTEXT_ID_BASE} is context (not scored); see context.csv",
                    "scan_position indexes the survey legs in order",
                ],
            )
            written.append(dst)

            if report:
                written.append(
                    self._write_collect_report(
                        dest_dir, allpts, per_leg_counts, to_master, to_gid,
                        id_field, unknown,
                    )
                )
                if ctx:
                    written.append(self._write_context_counts(dest_dir, allpts, ctx))
        return written

    def _write_context_counts(self, dest_dir, allpts, ctx) -> str:
        """``<job>_points_per_context.csv``: how much each context part returned."""
        ids, counts = np.unique(allpts[:, 8].astype(np.int64), return_counts=True)
        seen = dict(zip(ids.tolist(), counts.tolist()))
        path = os.path.join(dest_dir, f"{self.job_name}_points_per_context.csv")
        with open(path, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["context_id", "file", "ifc_class", "source_dir", "n_points"])
            for c in sorted(ctx):
                r = ctx[c]
                wr.writerow([c, r.get("file", ""), r.get("ifc_class", ""), r.get("source_dir", ""),
                             seen.get(c, 0)])
        return path

    def _write_collect_report(
        self, dest_dir, allpts, per_leg_counts, to_master, to_gid, id_field, unknown
    ) -> str:
        """Per-object point counts, and a loud failure if labels look wrong.

        Carries the identity and both mesh paths through from
        ``ground_truth.csv`` so the file stands on its own: from a row here
        you can open the geometry that was scanned and the as-designed
        original, without knowing which sceneparts directory produced the
        scene or how its layers stack.
        """
        ids = allpts[:, 8].astype(np.int64)
        uniq, counts = np.unique(ids, return_counts=True)
        seen = dict(zip(uniq.tolist(), counts.tolist()))

        # Everything ground_truth.csv knows, keyed by part_id.
        gt: Dict[int, Dict[str, str]] = {}
        gt_path = os.path.join(os.path.dirname(self.scene_path or ""),
                               "ground_truth.csv")
        if self.scene_path and os.path.exists(gt_path):
            with open(gt_path) as fh:
                for row in csv.DictReader(fh):
                    gt[int(row["object_id"])] = row

        cols = ["object_id", "master_id", "global_id", "ifc_class", "name",
                "n_points", "modified", "translation_mm", "tilt_deg",
                "as_built_path", "as_designed_path"]
        path = os.path.join(dest_dir, f"{self.job_name}_points_per_object.csv")
        with open(path, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=cols)
            wr.writeheader()
            key = to_master if id_field == "master" else {k: k for k in to_master}
            for pid, out_id in sorted(key.items(), key=lambda kv: kv[1]):
                g = gt.get(pid, {})
                wr.writerow({
                    "object_id": out_id,
                    "master_id": to_master.get(pid, pid),
                    "global_id": to_gid.get(pid, ""),
                    "ifc_class": g.get("ifc_class", ""),
                    "name": g.get("name", ""),
                    "n_points": seen.get(out_id, 0),
                    "modified": g.get("modified", ""),
                    "translation_mm": g.get("translation_mm", ""),
                    "tilt_deg": g.get("tilt_deg", ""),
                    "as_built_path": g.get("as_built_path", ""),
                    "as_designed_path": g.get("as_designed_path", ""),
                })

        if unknown:
            total = sum(unknown.values())
            worst = sorted(unknown.items(), key=lambda kv: -kv[1])[:5]
            raise ValueError(
                f"{total} points carry object ids that are not in the scene's "
                f"links.csv (e.g. {worst}). HELIOS++ numbered scene parts "
                f"differently than this package assumed, so every label in this "
                f"collection is suspect. Do not use the output until the scene "
                f"and the reported ids are reconciled."
            )
        return path


def read_context_table(path: str) -> Dict[int, Dict[str, str]]:
    """``context_id -> row`` from a scene's ``context.csv``; empty if there is none."""
    out: Dict[int, Dict[str, str]] = {}
    if path and os.path.exists(path):
        with open(path) as fh:
            for row in csv.DictReader(fh):
                out[int(row["context_id"])] = row
    return out


def _leg_comments(pos: Optional[ScanPosition], leg: str) -> List[str]:
    out = [f"source {leg}", "object_id maps to part_id in the scene's links.csv"]
    if pos is not None:
        out.insert(0, f"scan position {pos.name} ({pos.placement}) at "
                      f"{pos.x:.3f} {pos.y:.3f} {pos.z:.3f}")
        if pos.settings is not None:
            out.insert(1, pos.settings.summary())
    return out


def _closest_on_triangles(
    pts: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> np.ndarray:
    """Squared distance from each point to each triangle: (P, T).

    Standard closest-point-on-triangle: project onto the plane, then clamp
    the barycentric coordinates into the triangle so points that project
    outside it fall back to the nearest edge or vertex. Clamping matters --
    plane distance alone would match a point to a large coplanar face
    metres away, which on a slab means picking the wrong face's normal.
    """
    ab, ac = b - a, c - a
    ap = pts[:, None, :] - a[None, :, :]
    d1 = np.einsum("ptc,tc->pt", ap, ab)
    d2 = np.einsum("ptc,tc->pt", ap, ac)
    aa = np.einsum("tc,tc->t", ab, ab)[None, :]
    bb = np.einsum("tc,tc->t", ab, ac)[None, :]
    cc = np.einsum("tc,tc->t", ac, ac)[None, :]
    det = np.maximum(aa * cc - bb * bb, 1e-20)
    u = (cc * d1 - bb * d2) / det
    v = (aa * d2 - bb * d1) / det
    # Clamp into the triangle (u >= 0, v >= 0, u + v <= 1).
    u = np.clip(u, 0.0, 1.0)
    v = np.clip(v, 0.0, 1.0)
    over = u + v > 1.0
    scale = np.where(over, 1.0 / np.maximum(u + v, 1e-20), 1.0)
    u, v = u * scale, v * scale
    closest = a[None, :, :] + u[:, :, None] * ab[None, :, :] + v[:, :, None] * ac[None, :, :]
    return np.einsum("ptc,ptc->pt", pts[:, None, :] - closest, pts[:, None, :] - closest)


def ground_truth_normals(
    points: np.ndarray,
    id_col: int,
    mesh_of: Dict[int, str],
    origins: Optional[np.ndarray] = None,
    progress: Optional[bool] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact surface normal and incidence angle for every point.

    Returns ``(normals (N,3), incidence_deg (N,))``.

    HELIOS++ does not export normals -- its point record is
    ``X Y Z intensity echoWidth returnNumber numberOfReturns fullwaveIndex
    hitObjectId class gpsTime`` and LAS output adds none. Estimating them
    afterwards from a neighbourhood (PCA on k nearest points) is the usual
    fallback and is worst exactly where it matters: at edges, on thin
    members, and wherever two elements meet.

    None of that is necessary here. Every point already carries the id of
    the element it hit, so the normal can be *looked up*: find the nearest
    face of that element's own mesh and take its face normal. The result is
    ground truth, not an estimate -- which makes it usable as a reference
    for evaluating normal estimation itself.

    Normals are oriented toward the scanner that saw the point when
    ``origins`` is given (per-point beam origins), since face winding out
    of IFC is not consistently outward.
    """
    n = len(points)
    normals = np.zeros((n, 3))
    incidence = np.full(n, np.nan)
    ids = points[:, id_col].astype(np.int64)
    uniq = np.unique(ids)

    with Progress(len(uniq), "normals", enabled=progress) as bar:
        for oid in uniq:
            bar.update(1)
            path = mesh_of.get(int(oid))
            if not path or not os.path.exists(path):
                continue
            verts, faces = read_mesh(path)
            tris = []
            for f in faces:
                for k in range(1, len(f) - 1):
                    tris.append((f[0], f[k], f[k + 1]))
            if not tris or len(verts) == 0:
                continue
            tri = np.asarray(tris)
            a, b, c = verts[tri[:, 0]], verts[tri[:, 1]], verts[tri[:, 2]]
            fn = np.cross(b - a, c - a)
            ln = np.linalg.norm(fn, axis=1)
            # Fanning an n-gon yields degenerate triangles wherever the
            # polygon has repeated or collinear vertices -- which bridged
            # faces have by construction, since the zero-width bridge
            # visits a vertex twice. Their normal is undefined, and letting
            # one win the nearest-triangle search produced a zero normal
            # and an incidence of exactly 90 deg, which reads as a real
            # grazing measurement rather than "unknown".
            keep = ln > 1e-12
            if not keep.any():
                continue
            a, b, c, fn = a[keep], b[keep], c[keep], fn[keep] / ln[keep, None]

            sel = np.flatnonzero(ids == oid)
            # Chunked so a slab with a million returns does not build a
            # points x triangles matrix all at once.
            for lo in range(0, len(sel), 20000):
                idx = sel[lo : lo + 20000]
                d2 = _closest_on_triangles(points[idx, :3], a, b, c)
                nearest = np.argmin(d2, axis=1)
                nrm = fn[nearest]
                if origins is not None:
                    to_scanner = origins[idx] - points[idx, :3]
                    dist = np.linalg.norm(to_scanner, axis=1, keepdims=True)
                    to_scanner = to_scanner / np.maximum(dist, 1e-12)
                    flip = np.einsum("ij,ij->i", nrm, to_scanner) < 0
                    nrm = np.where(flip[:, None], -nrm, nrm)
                    cosang = np.clip(np.einsum("ij,ij->i", nrm, to_scanner), -1.0, 1.0)
                    incidence[idx] = np.degrees(np.arccos(cosang))
                normals[idx] = nrm
    return normals, incidence


# Per-class base colours for the synthetic colouring in :func:`class_colours`.
# RGB 0-255. Anything not listed falls back to CLASS_COLOUR_DEFAULT.
CLASS_COLOURS: Dict[str, Tuple[int, int, int]] = {
    # Not pure white: the per-element variation is multiplicative, so a base
    # at 250 would be clipped by the 255 ceiling on every upward draw and the
    # columns would only ever vary downward -- measured, two columns 3 levels
    # apart instead of the intended ~25. 224 leaves headroom both ways.
    "IfcColumn": (224, 224, 220),          # white
    "IfcSlab": (128, 128, 132),            # grey
    "IfcRoof": (110, 112, 118),
    "IfcWall": (226, 137, 46),             # orange
    "IfcWallStandardCase": (226, 137, 46),
    "IfcBeam": (150, 170, 200),
    "IfcStair": (170, 150, 190),
    "IfcStairFlight": (170, 150, 190),
    "IfcRamp": (170, 150, 190),
    "IfcBuildingElementProxy": (150, 150, 150),
}
CLASS_COLOUR_DEFAULT: Tuple[int, int, int] = (190, 190, 190)


def class_colours(
    object_ids: np.ndarray,
    class_of: Dict[int, str],
    element_spread: float = 0.12,
    point_spread: float = 0.02,
    seed: int = 0,
) -> np.ndarray:
    """Per-point RGB from each point's IFC class, varied per element.

    A flat colour per class makes a rendered cloud unreadable: fifty white
    columns merge into one white mass and you cannot see where one ends
    and the next begins. So the class colour is the *base*, and each
    element is shifted from it by a fixed amount derived from its own id --
    deterministic, so the same element is the same shade in every epoch and
    every re-run, which matters when comparing two clouds side by side.

    ``element_spread`` is the per-element variation as a fraction of full
    scale; ``point_spread`` adds a little per-point noise so large flat
    surfaces do not read as posterised blocks. Both are multiplicative
    about the base colour, so light classes stay light and dark stay dark.

    These colours are decoration, not data: HELIOS++ does not export RGB
    (its point record is X Y Z intensity echoWidth returnNumber
    numberOfReturns fullwaveIndex hitObjectId class gpsTime), and no
    material information is carried through the simulation. Anything
    measured from these values would be measuring this function.
    """
    ids = object_ids.astype(np.int64)
    uniq = np.unique(ids)
    out = np.zeros((len(ids), 3), dtype=np.float64)

    for oid in uniq:
        base = np.array(
            CLASS_COLOURS.get(class_of.get(int(oid), ""), CLASS_COLOUR_DEFAULT),
            dtype=np.float64,
        )
        # One draw per element, from its id: stable across runs and epochs.
        rng = np.random.default_rng(abs(int(oid)) * 2654435761 + seed)
        factor = 1.0 + rng.uniform(-element_spread, element_spread)
        mask = ids == oid
        out[mask] = base * factor

    if point_spread > 0:
        rng = np.random.default_rng(seed + 1)
        out *= 1.0 + rng.uniform(-point_spread, point_spread, size=(len(ids), 1))
    return np.clip(out, 0, 255)


# HELIOS++ extended ASCII output column order.
_HELIOS_COLS = (
    "x", "y", "z", "intensity", "echo_width", "return_number",
    "number_of_returns", "fullwave_index", "object_id", "classification",
    "gps_time",
    # Appended by collect(): which scan position produced the point, so a
    # merged cloud is still separable by station.
    "scan_position",
    # Appended by collect(colour=True): synthetic per-class colour, for
    # looking at the cloud. Not measured data -- see class_colours().
    "red", "green", "blue",
    # Appended by collect(normals=True): exact face normal of the element
    # the point hit, and the beam's incidence angle on it.
    "nx", "ny", "nz", "incidence_deg",
)


def _load_helios_rows(path: str) -> np.ndarray:
    rows = np.loadtxt(path, ndmin=2) if os.path.getsize(path) else np.empty((0, 0))
    if rows.size and rows.shape[1] < 9:
        raise ValueError(
            f"{path}: expected at least 9 columns of HELIOS++ extended output "
            f"(x y z intensity echoWidth returnNumber numReturns fullwaveIndex "
            f"hitObjectId ...), found {rows.shape[1]}. Check the survey's output "
            f"settings."
        )
    return rows


def write_point_cloud_ply(
    path: str,
    points: np.ndarray,
    binary: bool = True,
    comments: Sequence[str] = (),
) -> str:
    """Write a HELIOS++ point array as PLY with the ground-truth label kept.

    Columns are taken in HELIOS++'s extended-output order; the ninth
    (``Hitobject_ID``) becomes an ``object_id`` int property. Coordinates
    stay double -- building models are often in a projected CRS where
    float32 would quantise to centimetres.
    """
    n = len(points)
    ncol = points.shape[1] if n else 0
    names = list(_HELIOS_COLS[: min(ncol, len(_HELIOS_COLS))])

    types = {
        "x": ("double", "<f8"),
        "y": ("double", "<f8"),
        "z": ("double", "<f8"),
        "intensity": ("float", "<f4"),
        "echo_width": ("float", "<f4"),
        "return_number": ("uchar", "u1"),
        "number_of_returns": ("uchar", "u1"),
        "fullwave_index": ("int", "<i4"),
        "object_id": ("int", "<i4"),
        "classification": ("uchar", "u1"),
        "gps_time": ("double", "<f8"),
        "scan_position": ("int", "<i4"),
        "red": ("uchar", "u1"),
        "green": ("uchar", "u1"),
        "blue": ("uchar", "u1"),
        "nx": ("float", "<f4"),
        "ny": ("float", "<f4"),
        "nz": ("float", "<f4"),
        "incidence_deg": ("float", "<f4"),
    }

    header = ["ply", "format binary_little_endian 1.0" if binary else "format ascii 1.0"]
    header += [f"comment {c}" for c in comments]
    header.append(f"element vertex {n}")
    header += [f"property {types[k][0]} {k}" for k in names]
    header.append("end_header")

    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    if binary:
        dtype = np.dtype([(k, types[k][1]) for k in names])
        rec = np.empty(n, dtype=dtype)
        for j, k in enumerate(names):
            rec[k] = points[:, j]
        with open(path, "wb") as fh:
            fh.write(("\n".join(header) + "\n").encode("ascii"))
            fh.write(rec.tobytes())
    else:
        with open(path, "w") as fh:
            fh.write("\n".join(header) + "\n")
            int_cols = {
                j for j, k in enumerate(names) if types[k][0] in ("int", "uchar")
            }
            for row in points:
                fh.write(
                    " ".join(
                        str(int(v)) if j in int_cols else repr(float(v))
                        for j, v in enumerate(row[: len(names)])
                    )
                    + "\n"
                )
    return path


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _read_positions(path: str, default_z: float) -> List[ScanPosition]:
    """Read scan positions from a simple ``name x y [z [placement]]`` text file.

    The optional 5th column is the ``indoor``/``outdoor`` placement written
    by ``plan``; files without it (older plans, hand-written positions)
    still work and are classified by ``scan`` itself.

    Blank lines and ``#`` comments are ignored. This is deliberately not
    the ``spec.py`` format: that format carries per-leg scanner settings,
    which is exactly what this module derives for you.
    """
    out: List[ScanPosition] = []
    with open(path) as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            tok = line.replace(",", " ").split()
            if len(tok) < 3:
                raise ValueError(
                    f"{path}:{lineno}: expected 'name x y [z]', got {line!r}"
                )
            z = float(tok[3]) if len(tok) > 3 else default_z
            placement = tok[4].lower() if len(tok) > 4 else ""
            if placement and placement not in ("indoor", "outdoor"):
                raise ValueError(
                    f"{path}:{lineno}: placement must be 'indoor' or 'outdoor', "
                    f"got {tok[4]!r}"
                )
            out.append(ScanPosition(tok[0], float(tok[1]), float(tok[2]), z, placement))
    if not out:
        raise ValueError(f"{path} contains no scan positions")
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(
        prog="python -m asbuiltbench.scanning",
        description="Simulate a FARO Focus TLS campaign over IFC-extracted meshes.",
    )
    p.add_argument("sceneparts_dir")
    p.add_argument("positions", help="text file of 'name x y [z [placement]]' scan positions")
    p.add_argument("--workspace", default="helios_ws",
                   help="where scenes/surveys/sceneparts/output are assembled "
                        "(default: ./helios_ws). Not a HELIOS++ install.")
    p.add_argument("--helios-exe", default="helios",
                   help="HELIOS++ executable (default: 'helios' on PATH)")
    p.add_argument("--assets", action="append", default=[],
                   help="extra --assets search path; repeatable")
    p.add_argument("--job-name", default="ifc_scan")
    p.add_argument("--scanner-height", type=float, default=1.5)
    p.add_argument("--outdoor-margin", type=float, default=5.0)
    p.add_argument("--azimuth-margin", type=float, default=10.0)
    p.add_argument("--cell-size", type=float, default=0.1)
    p.add_argument("--run", action="store_true", help="invoke helios (default: plan only)")
    p.add_argument("--collect", action="store_true", help="convert existing output to PLY")
    p.add_argument("--no-merge", action="store_true",
                   help="write per-position clouds only, skip the merged one")
    p.add_argument("--per-position", action="store_true",
                   help="also write one PLY per scan position (default: merged "
                        "cloud only; stations remain separable via the "
                        "scan_position field)")
    p.add_argument("--keep-empty", action="store_true",
                   help="keep the zero-length legNNN_trajectory.txt files "
                        "HELIOS++ writes for static platforms")
    p.add_argument("--colour", "--color", dest="colour", action="store_true",
                   help="add synthetic per-class RGB (white columns, grey "
                        "slabs, orange walls), varied per element so adjacent "
                        "objects are distinguishable; decoration, not data")
    p.add_argument("--normals", action="store_true",
                   help="add exact per-point surface normals and incidence "
                        "angle, looked up from the element each point hit")
    p.add_argument("--id-field", choices=["master", "part"], default="master",
                   help="object_id written into the clouds: 'master' (default) "
                        "is stable across scheduled epochs; 'part' is HELIOS++'s "
                        "own scene-local numbering")
    p.add_argument("--density", default="survey",
                   choices=sorted(DENSITY_PRESETS),
                   help="scan density; 'survey' (default) meets the Noichl "
                        "Table 1 point-density requirement, coarser levels "
                        "trade it for far smaller output")
    p.add_argument("--ascii", action="store_true")
    p.add_argument("--context-dir", action="append", default=[], metavar="DIR",
                   help="extra sceneparts (architecture, services, clutter) that occlude and "
                        f"return points but are not scored: ids >= {CONTEXT_ID_BASE}, listed in "
                        "context.csv; repeatable")
    p.add_argument("--drop-invalid", action="store_true",
                   help="drop stations that lie inside an element instead of "
                        "refusing the whole campaign")
    p.add_argument("--reclassify", action="store_true",
                   help="ignore the placement column of the positions file and "
                        "re-decide indoor/outdoor in 3-D on this scene (e.g. a "
                        "part-built epoch scanned from the full building's plan)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--progress", dest="progress", action="store_true", default=None,
                   help="force progress output (default: on when stderr is a terminal)")
    g.add_argument("-q", "--quiet", dest="progress", action="store_false",
                   help="suppress progress output")
    a = p.parse_args(argv)

    campaign = ScanCampaign(
        sceneparts_dir=a.sceneparts_dir,
        positions=_read_positions(a.positions, a.scanner_height),
        workspace_dir=a.workspace,
        helios_exe=a.helios_exe,
        assets_dirs=a.assets,
        job_name=a.job_name,
        scanner_height_m=a.scanner_height,
        outdoor_margin_m=a.outdoor_margin,
        azimuth_margin_deg=a.azimuth_margin,
        cell_size=a.cell_size,
        progress=a.progress,
        density=a.density,
        reclassify=a.reclassify,
        drop_invalid=a.drop_invalid,
        context_dirs=a.context_dir,
    )
    try:
        campaign.plan()
    except StationInsideSolidError as exc:
        import sys

        print(f"error: {exc}", file=sys.stderr)
        return 2
    if campaign.dropped:
        print(f"dropped {len(campaign.dropped)} station(s) inside solid geometry:")
        for pos in campaign.dropped:
            print(f"  {pos.name:>12}  ! {pos.warnings[-1]}")
    if campaign.n_reclassified:
        print(f"placement decided in 3-D for {campaign.n_reclassified} station(s) "
              f"(no placement column{' / --reclassify' if a.reclassify else ''})")
    print(f"scene z range {campaign.footprint.z_min:.2f}..{campaign.footprint.z_max:.2f} m, "
          f"footprint grid {campaign.footprint.occupied.shape} at {a.cell_size} m")
    for pos in campaign.positions:
        s = pos.settings
        print(
            f"  {pos.name:>12}  {pos.placement:<8} "
            f"azimuth [{s.head_rotate_start_deg:7.1f}, {s.head_rotate_stop_deg:7.1f}] "
            f"1/{s.resolution}  ~{s.duration_s / 60:.1f} min"
        )
        for w in pos.warnings:
            print(f"               ! {w}")

    est = campaign.estimated_output_bytes()
    print(
        f"estimated HELIOS++ output: {est / 1e9:.2f} GB ascii "
        f"({est / 2.07e9:.2f} GB as LAS) at density '{a.density}'"
    )
    if est > 20e9:
        print(
            "  ! that is a lot. --density balanced is ~4x smaller, "
            "--density fast ~16x, --density preview ~25x"
        )
    print("scene :", campaign.write_scene())
    print("survey:", campaign.write_survey())
    print("run   :", " ".join(campaign.helios_command()))

    if a.run:
        out = campaign.run()
        print("output:", out)
    if a.run or a.collect:
        for f in campaign.collect(
            binary=not a.ascii,
            merge=not a.no_merge,
            per_position=a.per_position,
            id_field=a.id_field,
            normals=a.normals,
            colour=a.colour,
            prune_empty=not a.keep_empty,
        ):
            print("  ->", f)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
