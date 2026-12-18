"""IFC -> per-element PLY extraction, preserving the original face polygons.

This is the front of the pipeline: it turns an ``.ifc`` model into the flat
"sceneparts" directory that :mod:`asbuiltbench.scene` /
:mod:`~asbuiltbench.pipeline` consume (one mesh file per IFC
element, pure geometry, no materials).

Why not just triangulate
------------------------
IfcOpenShell's default iterator output is a triangle soup. For LiDAR
simulation that is wasteful and lossy in an annoying way: a flat 6-face wall
becomes 36 triangles, coplanar edges show up as fake geometric features, and
any downstream per-face reasoning (surface area, face id, planarity) has to
re-merge what the tessellator just split.

IfcOpenShell >= 0.8 can emit *polyhedral* output instead, via the
``triangulation-type`` setting, but only the OpenCASCADE geometry backend
actually honours it (the CGAL backend silently falls back to triangles --
verified on 0.8.5). So this module pins ``geometry_library="opencascade"``
and asks for ``POLYHEDRON_WITH_HOLES``, which yields, per face, a tuple of
index loops: the outer boundary first, then any inner boundaries (holes).

Curved surfaces are still tessellated -- there is no way around that -- but
their tessellation is controlled by ``linear_deflection`` /
``angular_deflection`` rather than being fixed.

Holes
-----
PLY has no notion of a face with holes. ``hole_policy`` decides what happens
to the inner loops:

``"bridge"`` (default)
    Stitch each hole into the outer loop with a zero-width bridge (the
    classic weakly-simple-polygon trick), giving one loop that still bounds
    the correct area. Renders and triangulates correctly everywhere,
    including HELIOS++.
``"outer"``
    Drop the holes. Fastest, and fine when you don't care that a window
    opening got filled in.
``"triangulate"``
    Fall back to triangulating just the faces that have holes, leaving every
    other face as its original polygon.

Usage
-----
    from asbuiltbench import IfcExtractor
    IfcExtractor("model.ifc", "data/sceneparts/model").run()

or from the command line::

    python -m asbuiltbench.ifc_to_ply model.ifc -o data/sceneparts/model
"""
from __future__ import annotations

import csv
import os
import re
import struct
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .progress import Cancellable, Progress, fmt_duration

try:
    import ifcopenshell
    import ifcopenshell.geom
    import ifcopenshell.ifcopenshell_wrapper as _w

    _IMPORT_ERROR: Optional[BaseException] = None
except Exception as _exc:  # pragma: no cover
    # Deliberately broader than ImportError: ifcopenshell is a native
    # extension and fails in other ways too (ABI mismatch, missing system
    # libraries, wrong Python version). Whatever it was, keep it - the
    # original message is far more actionable than "not installed".
    ifcopenshell = None
    _w = None
    _IMPORT_ERROR = _exc


def _require_ifcopenshell() -> None:
    """Fail early and legibly when ifcopenshell is unusable.

    Called before *any* attribute access on the module. Without this the
    first symptom is ``'NoneType' object has no attribute 'open'`` deep in
    :meth:`IfcExtractor.run`, which says nothing about the real problem -
    usually that ``pip3`` installed into a different interpreter than the
    one running this, so the executable is named explicitly below.
    """
    if ifcopenshell is not None:
        return
    raise RuntimeError(
        f"ifcopenshell could not be imported by {sys.executable}\n"
        f"  original error: {type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}\n"
        f"  install it into *this* interpreter with:\n"
        f"      {sys.executable} -m pip install 'ifcopenshell>=0.8'\n"
        f"  (a bare `pip`/`pip3` may target a different Python than the one "
        f"running this module)"
    )

__all__ = [
    "ExtractedElement",
    "IfcExtractor",
    "extract_ifc_to_ply",
    "write_ply",
]

# IFC classes that carry no scannable surface. Openings in particular are
# already subtracted from their host by IfcOpenShell, so emitting them would
# double-count geometry.
DEFAULT_EXCLUDED_CLASSES: Tuple[str, ...] = (
    "IfcOpeningElement",
    "IfcSpace",
    "IfcSite",
    "IfcAnnotation",
    "IfcGrid",
    "IfcVirtualElement",
)

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def _slug(text: str, max_len: int = 60) -> str:
    text = _SAFE.sub("_", (text or "").strip()).strip("_")
    return text[:max_len] or "unnamed"


# --------------------------------------------------------------------------
# PLY writing
# --------------------------------------------------------------------------

def _ascii_comment(text: str) -> str:
    """A PLY header is ASCII by specification, but IFC names are not: the Valencia pilot
    has Spanish names ("Losa maciza", accented letters), and the header's .encode("ascii")
    raised UnicodeEncodeError on the first such element, aborting the whole extraction.
    Transliterate (a with accent -> a), drop anything left over, and keep it on one line,
    since a newline would end the comment and corrupt the header. The full name is still
    in elements.csv, which is UTF-8."""
    import unicodedata
    t = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    return " ".join(t.split())


def write_ply(
    path: str,
    vertices: np.ndarray,
    faces: Sequence[Sequence[int]],
    binary: bool = True,
    comments: Sequence[str] = (),
) -> None:
    """Write a polygonal PLY. ``faces`` may mix triangles, quads and n-gons.

    ``vertices`` is (N, 3) float. No normals, no colours -- pure geometry, by
    design: HELIOS++ derives its own face normals and we don't want IFC
    material colours leaking into a geometric ground truth.
    """
    vertices = np.ascontiguousarray(vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"vertices must be (N, 3), got {vertices.shape}")

    header = ["ply"]
    header.append("format binary_little_endian 1.0" if binary else "format ascii 1.0")
    for c in comments:
        header.append(f"comment {_ascii_comment(c)}")
    header.append(f"element vertex {len(vertices)}")
    header += ["property double x", "property double y", "property double z"]
    header.append(f"element face {len(faces)}")
    header.append("property list uchar int vertex_indices")
    header.append("end_header")
    header_bytes = ("\n".join(header) + "\n").encode("ascii")

    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)

    if binary:
        with open(path, "wb") as fh:
            fh.write(header_bytes)
            fh.write(vertices.astype("<f8").tobytes())
            for face in faces:
                n = len(face)
                if n > 255:
                    raise ValueError(
                        f"face with {n} vertices exceeds the 255 that PLY's "
                        f"`property list uchar int` record can store. Callers "
                        f"should run faces through _limit_face_degree() first; "
                        f"IfcExtractor does this via its max_face_degree option."
                    )
                fh.write(struct.pack("<B", n))
                fh.write(np.asarray(face, dtype="<i4").tobytes())
    else:
        with open(path, "w") as fh:
            fh.write(header_bytes.decode("ascii"))
            for x, y, z in vertices:
                fh.write(f"{float(x)!r} {float(y)!r} {float(z)!r}\n")
            for face in faces:
                fh.write(f"{len(face)} " + " ".join(str(i) for i in face) + "\n")


# --------------------------------------------------------------------------
# Face / loop handling
# --------------------------------------------------------------------------

def _newell(loop: Sequence[int], verts: np.ndarray) -> np.ndarray:
    """Newell area-vector of a loop: direction = normal, length = 2 * area."""
    p = verts[list(loop)]
    return np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0)


def _signed_area_2d(p: np.ndarray) -> float:
    """Shoelace area of an (N, 2) polygon; positive when counter-clockwise.

    Written out rather than expressed as ``np.cross`` on 2-D input. NumPy
    deprecated the 2-D cross product in 2.0 and **removed it in 2.3**, where
    it raises ``ValueError: Both input arrays must be (arrays of)
    3-dimensional vectors``. Padding a z=0 column to keep using np.cross
    would work but allocates a copy of the polygon on a hot path for no
    benefit; the shoelace sum is the actual operation wanted here.
    """
    x, y = p[:, 0], p[:, 1]
    return float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()) / 2.0


def _bridge_hole(outer: List[int], hole: List[int], verts: np.ndarray) -> List[int]:
    """Merge ``hole`` into ``outer`` with a zero-width bridge.

    The bridge is placed at the closest outer/hole vertex pair. That is not
    guaranteed to be intersection-free for pathological concave outlines, but
    for the axis-aligned rectangular openings that dominate building models
    it is both correct and cheap.

    The hole must wind *opposite* to the outer loop, otherwise the merged
    polygon encloses outer + hole instead of outer - hole (measured: a 3 x
    2.5 m wall with a 1 x 1 m opening came out as 8.5 m2 rather than 6.5 m2
    when the winding was assumed rather than checked). IfcOpenShell's
    convention is not relied on here -- the two loops' Newell vectors are
    compared and the hole is flipped only when they agree.
    """
    if not hole:
        return outer
    if float(np.dot(_newell(outer, verts), _newell(hole, verts))) > 0:
        hole = list(reversed(hole))

    o_pts = verts[outer]
    h_pts = verts[hole]
    d = np.linalg.norm(o_pts[:, None, :] - h_pts[None, :, :], axis=-1)
    oi, hi = np.unravel_index(int(np.argmin(d)), d.shape)
    hole_rot = hole[hi:] + hole[:hi]
    return outer[: oi + 1] + hole_rot + [hole_rot[0]] + outer[oi:]


def _project_2d(
    loop: Sequence[int], verts: np.ndarray
) -> Tuple[np.ndarray, List[int]]:
    """Drop the loop's dominant-normal axis, returning a CCW 2D polygon.

    Dropping an axis can mirror the polygon, so the winding is not inferred
    from the 3D normal -- it is measured in 2D after projecting and the loop
    is reversed if it came out clockwise. Ear clipping needs CCW input.
    """
    n = _newell(loop, verts)
    keep = [i for i in range(3) if i != int(np.argmax(np.abs(n)))]
    loop = list(loop)
    p = verts[loop][:, keep]
    signed = _signed_area_2d(p)
    if signed < 0:
        p = p[::-1]
        loop = loop[::-1]
    return p, loop


def _earclip(loop: Sequence[int], verts: np.ndarray) -> List[Tuple[int, int, int]]:
    """Ear-clip a (possibly concave, possibly bridged) planar loop.

    A fan is not usable here: after a hole has been bridged into the outer
    loop the polygon is concave and weakly simple, and a fan from vertex 0
    produces triangles that cross the hole -- measured as a 23.9 m2 surface
    for a wall whose true area is 18.9 m2. Ear clipping respects the
    boundary, so the triangles sum back to the polygon.

    Implementation notes
    --------------------
    A doubly linked list over the vertices plus a maintained set of reflex
    vertices, which is the standard earcut structure. The naive version of
    this (rebuild the reflex list inside the candidate loop, test vetoes one
    at a time in Python) is O(n^3) and fine for the quads and 10-gons that
    dominate a building model -- but a real wall with many bridged openings
    produced a 1227-vertex face, where O(n^3) is ~1.8e9 operations and the
    extraction simply appears to hang. Here the reflex set is updated
    incrementally, only the two vertices adjacent to a clipped ear are
    re-evaluated, and the veto test is a single vectorised NumPy expression
    over all reflex candidates at once.
    """
    loop = list(loop)
    if len(loop) < 3:
        return []
    p, loop = _project_2d(loop, verts)
    n = len(loop)
    if n == 3:
        return [(loop[0], loop[1], loop[2])]

    nxt = [(i + 1) % n for i in range(n)]
    prv = [(i - 1) % n for i in range(n)]
    eps = 1e-9

    def cross(a: int, b: int, c: int) -> float:
        return float(
            (p[b, 0] - p[a, 0]) * (p[c, 1] - p[a, 1])
            - (p[b, 1] - p[a, 1]) * (p[c, 0] - p[a, 0])
        )

    def reflex_at(i: int) -> bool:
        return cross(prv[i], i, nxt[i]) < 0

    reflex = {i for i in range(n) if reflex_at(i)}

    def blocked(a: int, b: int, c: int) -> bool:
        """Is the ear (a, b, c) vetoed by a reflex vertex inside it?

        The containment test is inclusive -- a vertex sitting exactly on an
        ear's edge does veto it, because clipping such an ear leaves a
        self-touching remainder whose triangles cancel out in signed area
        while still covering surface twice (an L-shaped face came out as
        4.0 m2 instead of 3.0 m2 that way).

        The exception is a vertex that *coincides in position* with a, b or
        c. Bridging duplicates vertices by construction, so an inclusive
        test without this carve-out vetoes every ear of a bridged face and
        drops it to the fan fallback.
        """
        cand = [q for q in reflex if q != a and q != b and q != c]
        if not cand:
            return False
        q = p[cand]
        pa, pb, pc = p[a], p[b], p[c]
        coincident = (
            (np.abs(q - pa).max(axis=1) <= eps)
            | (np.abs(q - pb).max(axis=1) <= eps)
            | (np.abs(q - pc).max(axis=1) <= eps)
        )
        d1 = (pb[0] - pa[0]) * (q[:, 1] - pa[1]) - (pb[1] - pa[1]) * (q[:, 0] - pa[0])
        d2 = (pc[0] - pb[0]) * (q[:, 1] - pb[1]) - (pc[1] - pb[1]) * (q[:, 0] - pb[0])
        d3 = (pa[0] - pc[0]) * (q[:, 1] - pc[1]) - (pa[1] - pc[1]) * (q[:, 0] - pc[0])
        inside = (d1 >= -eps) & (d2 >= -eps) & (d3 >= -eps)
        return bool((inside & ~coincident).any())

    tris: List[Tuple[int, int, int]] = []
    remaining = n
    cur = 0
    stalled = 0
    while remaining > 3 and stalled <= remaining:
        a, b, c = prv[cur], cur, nxt[cur]
        if cross(a, b, c) > eps and not blocked(a, b, c):
            tris.append((loop[a], loop[b], loop[c]))
            nxt[a] = c
            prv[c] = a
            reflex.discard(b)
            # Only a and c can change convexity when b goes away.
            for v in (a, c):
                if reflex_at(v):
                    reflex.add(v)
                else:
                    reflex.discard(v)
            remaining -= 1
            cur = a
            stalled = 0
        else:
            cur = nxt[cur]
            stalled += 1

    # Whatever survives (normally the final triangle; occasionally a
    # numerically awkward remnant) is closed with a fan.
    rest = [cur]
    v = nxt[cur]
    while v != cur and len(rest) < remaining:
        rest.append(v)
        v = nxt[v]
    if len(rest) >= 3:
        tris += [
            (loop[rest[0]], loop[rest[i]], loop[rest[i + 1]])
            for i in range(1, len(rest) - 1)
        ]
    return tris


def _drop_degenerate_faces(
    faces: List[List[int]], verts: np.ndarray, min_area: float = 1e-12
) -> Tuple[List[List[int]], int]:
    """Remove faces with no area, and faces spanning under 3 distinct points.

    IfcOpenShell's polyhedral output contains occasional slivers - MeshLab
    reported "4 degenerated faces. Corrected." on a real model. They are
    not merely cosmetic: a zero-area face has no well-defined normal, so a
    ray tracer either divides by zero computing it or silently accepts a
    garbage direction, and HELIOS++ would be shading returns off it.

    Note this is a per-face test. A *bridged* face is not degenerate - its
    zero-width bridge is a pair of coincident edges inside an outline that
    still encloses real area, and it triangulates into strictly positive
    triangles (measured: a 10-gon wall face gives 8 triangles, none of them
    zero-area).
    """
    out: List[List[int]] = []
    dropped = 0
    for face in faces:
        if len(face) < 3 or len(np.unique(verts[list(face)], axis=0)) < 3:
            dropped += 1
            continue
        if 0.5 * float(np.linalg.norm(_newell(face, verts))) <= min_area:
            dropped += 1
            continue
        out.append(face)
    return out, dropped


def _limit_face_degree(
    faces: List[List[int]], verts: np.ndarray, max_degree: int
) -> Tuple[List[List[int]], int]:
    """Split faces that exceed ``max_degree`` into triangles.

    PLY's conventional face record is ``property list uchar int``, so the
    vertex count per face lives in a single byte and 255 is a hard ceiling,
    not a stylistic choice. Bridging pushes real geometry past it: a wall
    with many openings in an actual model came out as one 1227-vertex face
    and the write failed outright.

    Only oversized faces are touched; the quads and small n-gons that make
    up the bulk of a model are untouched. Returns the new face list and how
    many faces had to be split.
    """
    if max_degree <= 0:
        return faces, 0
    out: List[List[int]] = []
    split = 0
    for face in faces:
        if len(face) <= max_degree:
            out.append(face)
            continue
        out.extend(list(t) for t in _earclip(face, verts))
        split += 1
    return out, split


def _dedupe_consecutive(loop: Sequence[int]) -> List[int]:
    out: List[int] = []
    for i in loop:
        if not out or out[-1] != i:
            out.append(i)
    while len(out) > 1 and out[0] == out[-1]:
        out.pop()
    return out


def _normalise_faces(
    raw_faces: Iterable,
    verts: np.ndarray,
    hole_policy: str,
) -> List[List[int]]:
    """Turn IfcOpenShell polyhedron output into a flat list of index loops.

    With ``POLYHEDRON_WITH_HOLES`` each face is a tuple of loops (outer
    first). With ``POLYHEDRON_WITHOUT_HOLES`` each face is a single flat
    tuple. Both shapes are accepted so the module keeps working if the
    setting is downgraded.
    """
    faces: List[List[int]] = []
    for face in raw_faces:
        if face and isinstance(face[0], (tuple, list)):
            loops = [_dedupe_consecutive(l) for l in face]
        else:
            loops = [_dedupe_consecutive(face)]
        loops = [l for l in loops if len(l) >= 3]
        if not loops:
            continue
        outer, holes = loops[0], loops[1:]

        if not holes or hole_policy == "outer":
            faces.append(outer)
        elif hole_policy == "bridge":
            merged = outer
            for h in holes:
                merged = _bridge_hole(merged, h, verts)
            faces.append(merged)
        elif hole_policy == "triangulate":
            merged = outer
            for h in holes:
                merged = _bridge_hole(merged, h, verts)
            faces.extend(list(t) for t in _earclip(merged, verts))
        else:
            raise ValueError(f"unknown hole_policy {hole_policy!r}")
    return faces


def _drop_unused_vertices(
    verts: np.ndarray, faces: List[List[int]]
) -> Tuple[np.ndarray, List[List[int]]]:
    used = np.unique(np.concatenate([np.asarray(f) for f in faces])) if faces else np.empty(0, int)
    remap = -np.ones(len(verts), dtype=np.int64)
    remap[used] = np.arange(len(used))
    return verts[used], [[int(remap[i]) for i in f] for f in faces]


# --------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------

@dataclass
class ExtractedElement:
    """One written PLY and the IFC identity behind it."""

    global_id: str
    ifc_class: str
    name: str
    path: str
    num_vertices: int
    num_faces: int
    max_face_degree: int
    n_parts: int = 1


@dataclass
class IfcExtractor:
    """Extract every geometric IFC element into its own polygonal PLY.

    Parameters
    ----------
    ifc_path, output_dir
        Input model and the sceneparts directory to fill.
    include_classes / exclude_classes
        IFC class filters (``exclude`` defaults to openings, spaces, sites,
        annotations -- see :data:`DEFAULT_EXCLUDED_CLASSES`).
    hole_policy
        ``"bridge"`` | ``"outer"`` | ``"triangulate"`` -- see module docstring.
    use_world_coords
        Bake each element's placement into its vertices (default). Turn off
        only if you intend to carry the local placements yourself.
    linear_deflection / angular_deflection
        Tessellation tolerance for genuinely curved surfaces (metres /
        radians). Planar faces are unaffected. In practice the OpenCASCADE
        backend is driven almost entirely by ``linear_deflection``: on 0.8.5
        a round column went from 8 to 32 to 52 boundary vertices at 5e-3,
        1e-3 and 1e-4, while ``angular_deflection`` and ``circle-segments``
        changed nothing at all. 5e-3 collapsed that column to a square, so
        treat 1e-3 as the sane default and only ever lower it.
    disable_openings
        Skip boolean subtraction of openings. Much faster, but doors and
        windows stay filled in.
    min_faces
        Elements with fewer faces than this are skipped (drops degenerate
        or empty representations).
    binary
        Binary PLY instead of the ASCII default. ASCII is roughly 3x larger
        but is greppable, diffable and survives inspection with `head`.
    origin
        Georeferencing shift subtracted from every vertex. ``"auto"``
        (default) subtracts a rounded origin **only** when the model sits
        far from 0, ``None`` disables it, or pass an explicit (x, y, z).
        See :meth:`IfcExtractor._resolve_origin` for why this matters.
    min_face_area
        Faces at or below this area are dropped as degenerate.
    num_threads
        Parallel geometry evaluation. 0 or negative means "all cores" and is
        resolved to ``os.cpu_count()`` here -- it is **not** passed through.
        IfcOpenShell treats ``num_threads=0`` literally, as zero workers, and
        the iterator then deadlocks: no progress, no error, Ctrl+C useless
        (measured on 0.8.5). Real thread counts do work and do scale --
        400 walls on a 2-core box: 0.31 s at 1 thread, 0.37 s wall / 0.63 s
        CPU at 2, i.e. 1.7x parallelism.
    max_face_degree
        Faces with more vertices than this are ear-clipped into triangles
        before writing. The default 255 is a hard PLY limit, not a
        preference: the standard ``property list uchar int`` face record
        stores the vertex count in one byte. Walls with many bridged
        openings do exceed it -- a real model produced a 1227-vertex face.
        Only the offending faces are split; everything else stays polygonal.
    progress
        Report progress to stderr. ``None`` (default) means "if stderr is a
        terminal". Geometry evaluation on a real building model runs for
        minutes with no natural output, so this defaults to on rather than
        being opt-in.
    """

    ifc_path: str
    output_dir: str
    include_classes: Optional[Sequence[str]] = None
    exclude_classes: Sequence[str] = DEFAULT_EXCLUDED_CLASSES
    hole_policy: str = "bridge"
    use_world_coords: bool = True
    linear_deflection: float = 1e-3
    angular_deflection: float = 0.5
    disable_openings: bool = False
    min_faces: int = 1
    binary: bool = False
    num_threads: int = 0
    max_face_degree: int = 255
    min_face_area: float = 1e-12
    origin: object = "auto"
    progress: Optional[bool] = None
    manifest_name: str = "elements.csv"
    # "element": one mesh per IFC element (default). "assembly": one mesh per top-level
    # IfcElementAssembly, merging all its parts (precast models: a schedule task installs a
    # whole assembly -- a wall panel with its embedded plates and fixings -- not its parts).
    # Parts in no assembly stay single elements.
    group_by: str = "element"
    # Regexes on the element Name: matching elements are skipped (listed in skip_report.txt next to
    # the meshes). For elements whose geometry OpenCASCADE cannot evaluate in bounded memory -- Suvela's
    # 9 "VSS tikkaat" ladder proxies each grow past 12 GB even at 5 cm mesh tolerance, and in the
    # multi-threaded iterator took the 124 GB workstation down (18 Dec). No other knob helps them.
    skip_names: Sequence[str] = ()
    elements: List[ExtractedElement] = field(default_factory=list, init=False)
    n_faces_split: int = field(default=0, init=False)
    n_faces_dropped: int = field(default=0, init=False)
    _origin: Optional[np.ndarray] = field(default=None, init=False)

    # -- settings ---------------------------------------------------------
    def _settings(self):
        _require_ifcopenshell()
        if not hasattr(_w, "POLYHEDRON_WITH_HOLES"):
            raise RuntimeError(
                f"ifcopenshell {getattr(ifcopenshell, 'version', '?')} has no "
                f"POLYHEDRON_WITH_HOLES: polygonal (non-triangulated) output was "
                f"added in 0.8. Upgrade with "
                f"`{sys.executable} -m pip install -U 'ifcopenshell>=0.8'`, or use "
                f"a triangulating exporter if you genuinely want triangles."
            )
        s = ifcopenshell.geom.settings()
        s.set("use-world-coords", self.use_world_coords)
        s.set("weld-vertices", True)
        s.set("apply-default-materials", False)
        s.set("disable-opening-subtractions", self.disable_openings)
        s.set("mesher-linear-deflection", self.linear_deflection)
        s.set("mesher-angular-deflection", self.angular_deflection)
        # The whole point of this module: polygons, not triangles.
        s.set("triangulation-type", _w.POLYHEDRON_WITH_HOLES)
        return s

    def _resolve_origin(self, verts: np.ndarray) -> np.ndarray:
        """Georeferencing shift, decided once from the first element seen.

        Why this exists
        ---------------
        Georeferenced IFC models carry projected-CRS coordinates. A real one
        here sits at easting 525,743 / northing 181,063. Those are perfectly
        fine in the float64 this module writes -- but almost every mesh tool
        downstream stores vertices as **float32**, where the representable
        spacing at that easting is 0.0625 m. Elements in that same model get
        down to 9 mm. Measured consequence: 890 faces across 1918 elements
        collapse to zero area once converted to float32, which is exactly
        the "degenerated faces" MeshLab reports on load.

        Subtracting a rounded origin fixes it outright and is fully
        reversible: the shift is recorded in ``origin.json`` and in every
        PLY header comment, so the model can be put back on the map.

        ``"auto"`` only shifts when it is actually needed (any coordinate
        beyond 10 km, i.e. where float32 can no longer hold millimetres),
        so models already near the origin are left untouched and byte
        comparisons against older output still hold.
        """
        if self._origin is not None:
            return self._origin

        if self.origin is None:
            self._origin = np.zeros(3)
        elif isinstance(self.origin, str):
            if self.origin != "auto":
                raise ValueError(
                    f"origin must be 'auto', None or an (x, y, z) triple, "
                    f"got {self.origin!r}"
                )
            # 2^24 * 1 mm ~= 16.8 km is where float32 stops resolving
            # millimetres; 10 km is the conservative round number below it.
            if np.abs(verts).max() > 1e4:
                self._origin = np.floor(verts.min(axis=0) / 100.0) * 100.0
            else:
                self._origin = np.zeros(3)
        else:
            self._origin = np.asarray(self.origin, dtype=np.float64)
            if self._origin.shape != (3,):
                raise ValueError(f"origin must be 3 numbers, got {self.origin!r}")
        return self._origin

    def _write_origin_sidecar(self) -> Optional[str]:
        """Record the shift so the output can be georeferenced again."""
        if self._origin is None or not self._origin.any():
            return None
        import json

        path = os.path.join(self.output_dir, "origin.json")
        with open(path, "w") as fh:
            json.dump(
                {
                    "origin": [float(v) for v in self._origin],
                    "source": os.path.basename(self.ifc_path),
                    "note": (
                        "Subtracted from every vertex. Add it back to return to "
                        "the model's original projected coordinates. Applied "
                        "because float32 mesh tools cannot resolve millimetres "
                        "at the original magnitude."
                    ),
                },
                fh,
                indent=2,
            )
        return path

    def _wanted(self, element) -> bool:
        if self.skip_names and any(re.search(r, element.Name or "") for r in self.skip_names):
            return False
        if self.include_classes and not any(
            element.is_a(c) for c in self.include_classes
        ):
            return False
        return not any(element.is_a(c) for c in self.exclude_classes)

    # -- main -------------------------------------------------------------
    def run(self) -> List[ExtractedElement]:
        _require_ifcopenshell()
        if not os.path.exists(self.ifc_path):
            raise FileNotFoundError(f"IFC file not found: {self.ifc_path}")

        size_mb = os.path.getsize(self.ifc_path) / 1e6
        bar = Progress(None, enabled=self.progress)
        bar.note(f"reading {os.path.basename(self.ifc_path)} ({size_mb:.1f} MB)")
        t0 = time.monotonic()
        model = ifcopenshell.open(self.ifc_path)
        settings = self._settings()

        if self.group_by not in ("element", "assembly"):
            raise ValueError(f"group_by must be 'element' or 'assembly', got {self.group_by!r}")
        products = [p for p in model.by_type("IfcProduct") if self._wanted(p)]
        if self.skip_names:
            skipped_by_name = [p for p in model.by_type("IfcProduct")
                               if any(re.search(r, p.Name or "") for r in self.skip_names)]
            os.makedirs(self.output_dir, exist_ok=True)
            with open(os.path.join(self.output_dir, "skip_report.txt"), "w") as fh:
                fh.write(f"# skipped by --skip-name {list(self.skip_names)}: {len(skipped_by_name)} elements\n")
                for p in skipped_by_name:
                    fh.write(f"{p.is_a()} {p.GlobalId} {p.Name}\n")
            bar.note(f"  skipped by name: {len(skipped_by_name)} element(s) (skip_report.txt)")
        n_all = len(model.by_type("IfcProduct"))
        bar.note(
            f"  parsed in {fmt_duration(time.monotonic() - t0)}: "
            f"{len(products)} of {n_all} IfcProducts pass the class filters"
        )
        if not products:
            raise ValueError(
                f"{self.ifc_path}: no IfcProduct survived the class filters"
            )

        # Never hand IfcOpenShell a 0: it means zero workers, and the
        # iterator deadlocks silently rather than defaulting to anything.
        threads = self.num_threads if self.num_threads > 0 else (os.cpu_count() or 1)
        it = ifcopenshell.geom.iterator(
            settings,
            model,
            num_threads=threads,
            include=products,
            # CGAL ignores triangulation-type and returns triangles anyway
            # (checked against 0.8.5); OpenCASCADE honours it.
            geometry_library="opencascade",
        )
        os.makedirs(self.output_dir, exist_ok=True)
        self.elements = []

        bar.note(
            f"  evaluating geometry with OpenCASCADE on {threads} thread(s) "
            f"-- first element includes engine start-up"
        )
        if not it.initialize():
            raise ValueError(f"{self.ifc_path}: no geometry could be evaluated")

        seen: Dict[str, int] = {}
        skipped = 0
        owner = self._assembly_owner(model) if self.group_by == "assembly" else None
        groups: Dict[str, list] = {}
        cancelled = False
        # `products` is the ceiling, not the exact count: elements whose
        # representation evaluates to nothing never reach the iterator, so
        # the bar can finish slightly short of 100%.
        with Progress(len(products), "geometry", enabled=self.progress) as bar:
            notice = lambda: bar.note(  # noqa: E731
                "  interrupt received -- stopping after the current element "
                "(Ctrl+C again to abort immediately)"
            )
            with Cancellable(on_request=notice) as cancel:
                while True:
                    shape = it.get()
                    if owner is not None:
                        mesh = self._mesh_of(shape)
                        if mesh is None:
                            skipped += 1
                        else:
                            gid = getattr(shape, "guid", "") or ""
                            groups.setdefault(owner.get(gid, gid), []).append((shape, mesh))
                        rec = None
                    else:
                        rec = self._write_shape(shape, seen)
                        if rec is not None:
                            self.elements.append(rec)
                        else:
                            skipped += 1
                    bar.update(
                        1,
                        f"{len(self.elements)} written"
                        + (f", {skipped} empty" if skipped else ""),
                    )
                    if cancel.requested:
                        cancelled = True
                        break
                    if not it.next():
                        break

        if owner is not None:
            self._write_groups(model, groups, seen)

        # Written even on cancellation: a partial extraction is still a
        # usable sceneparts directory, and without the manifest the IFC
        # identity of everything already on disk would be lost.
        path = self._write_manifest()
        sidecar = self._write_origin_sidecar()
        if sidecar:
            bar.note(
                f"  shifted by -{self._origin.round(1)} and recorded in "
                f"{os.path.basename(sidecar)} (float32 tools cannot resolve mm "
                f"at the model's original coordinates)"
            )
        if self.n_faces_dropped:
            bar.note(f"  dropped {self.n_faces_dropped} degenerate (zero-area) face(s)")
        verb = "cancelled after" if cancelled else "wrote"
        bar.note(
            f"  {verb} {len(self.elements)} elements, {os.path.basename(path)} "
            f"written to {self.output_dir} in {fmt_duration(time.monotonic() - t0)}"
        )
        if cancelled:
            raise KeyboardInterrupt(
                f"extraction cancelled after {len(self.elements)} of "
                f"{len(products)} elements; partial output kept in {self.output_dir}"
            )
        return self.elements

    def _mesh_of(self, shape):
        """(vertices, faces) of an evaluated shape, cleaned; None when nothing usable is left.
        Vertices are in model coordinates (the origin shift is applied when writing)."""
        verts = np.asarray(shape.geometry.verts, dtype=np.float64).reshape(-1, 3)
        if len(verts) == 0:
            return None
        faces = _normalise_faces(shape.geometry.faces, verts, self.hole_policy)
        faces, n_dropped = _drop_degenerate_faces(faces, verts, self.min_face_area)
        self.n_faces_dropped += n_dropped
        faces, n_split = _limit_face_degree(faces, verts, self.max_face_degree)
        self.n_faces_split += n_split
        if not faces:
            return None
        return _drop_unused_vertices(verts, faces)

    def _write_shape(self, shape, seen: Dict[str, int]) -> Optional[ExtractedElement]:
        mesh = self._mesh_of(shape)
        if mesh is None or len(mesh[1]) < self.min_faces:
            return None
        return self._write_mesh(getattr(shape, "guid", "") or "", getattr(shape, "type", "") or "IfcProduct",
                                getattr(shape, "name", "") or "", mesh[0], mesh[1], seen)

    def _write_mesh(self, gid: str, ifc_class: str, name: str, verts: np.ndarray, faces,
                    seen: Dict[str, int], n_parts: int = 1, extra_comments=()) -> ExtractedElement:
        verts = verts - self._resolve_origin(verts)
        base = f"{_slug(ifc_class)}_{_slug(name)}_{_slug(gid, 32)}"
        n = seen.get(base, 0)
        seen[base] = n + 1
        if n:
            base = f"{base}_{n}"
        path = os.path.join(self.output_dir, base + ".ply")
        write_ply(
            path,
            verts,
            faces,
            binary=self.binary,
            comments=[
                f"IfcGlobalId {gid}",
                f"IfcClass {ifc_class}",
                f"IfcName {name}",
                f"source {os.path.basename(self.ifc_path)}",
                "origin_offset " + " ".join(repr(float(v)) for v in self._resolve_origin(verts)),
                *extra_comments,
            ],
        )
        return ExtractedElement(
            global_id=gid,
            ifc_class=ifc_class,
            name=name,
            path=path,
            num_vertices=len(verts),
            num_faces=len(faces),
            max_face_degree=max(len(f) for f in faces),
            n_parts=n_parts,
        )

    @staticmethod
    def _assembly_owner(model) -> Dict[str, str]:
        """GlobalId of each part -> GlobalId of its TOP-LEVEL IfcElementAssembly (assemblies nest:
        a wall element contains sub-assemblies of fixings). Parts in no assembly are absent."""
        owner: Dict[str, str] = {}

        def walk(assembly, top):
            for rel in getattr(assembly, "IsDecomposedBy", None) or ():
                for o in rel.RelatedObjects:
                    if o.is_a("IfcElementAssembly"):
                        walk(o, top)
                    else:
                        owner[o.GlobalId] = top
        for a in model.by_type("IfcElementAssembly"):
            if not getattr(a, "Decomposes", None):
                walk(a, a.GlobalId)
        return owner

    def _write_groups(self, model, groups: Dict[str, list], seen: Dict[str, int]) -> None:
        """One mesh per assembly: the parts' meshes concatenated (faces re-indexed)."""
        for key in sorted(groups):
            parts = groups[key]
            ent = model.by_guid(key) if key else None
            if ent is not None and ent.is_a("IfcElementAssembly"):
                cls, name = "IfcElementAssembly", ent.Name or ""
            else:                       # a part in no assembly: written as itself
                shape = parts[0][0]
                cls, name = getattr(shape, "type", "") or "IfcProduct", getattr(shape, "name", "") or ""
            V, F, off = [], [], 0
            for _shape, (v, f) in parts:
                V.append(v)
                F.extend([[i + off for i in face] for face in f])
                off += len(v)
            if len(F) < self.min_faces:
                continue
            classes = sorted({getattr(sh, "type", "") for sh, _ in parts})
            extra = [f"parts {len(parts)}", "part_classes " + " ".join(classes)] if cls == "IfcElementAssembly" else []
            self.elements.append(self._write_mesh(key, cls, name, np.concatenate(V), F, seen,
                                                  n_parts=len(parts), extra_comments=extra))

    def _write_manifest(self) -> str:
        """Write the element <-> file table.

        ``scene.py`` assigns HELIOS++ part ids by sorted filename, and those
        ids are what come back as ``hitObjectId`` in the scan output. This
        manifest is the other half of that chain: part id -> file -> IFC
        GlobalId, i.e. the label for every simulated point.
        """
        path = os.path.join(self.output_dir, self.manifest_name)
        with open(path, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(
                ["filename", "global_id", "ifc_class", "name", "num_vertices", "num_faces", "max_face_degree",
                 "n_parts"]
            )
            for e in sorted(self.elements, key=lambda e: os.path.basename(e.path)):
                wr.writerow(
                    [
                        os.path.basename(e.path),
                        e.global_id,
                        e.ifc_class,
                        e.name,
                        e.num_vertices,
                        e.num_faces,
                        e.max_face_degree,
                        e.n_parts,
                    ]
                )
        return path


# Set by extract_ifc_to_ply so the CLI can report it without the caller
# having to hold on to the extractor instance.
_LAST_SPLIT_COUNT = [0]
_LAST_DROP_COUNT = [0]


def extract_ifc_to_ply(
    ifc_path: str, output_dir: str, **kwargs
) -> List[ExtractedElement]:
    """Convenience wrapper around :class:`IfcExtractor`."""
    extractor = IfcExtractor(ifc_path, output_dir, **kwargs)
    try:
        return extractor.run()
    finally:
        _LAST_SPLIT_COUNT[0] = extractor.n_faces_split
        _LAST_DROP_COUNT[0] = extractor.n_faces_dropped


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(
        prog="python -m asbuiltbench.ifc_to_ply",
        description="Split an IFC model into one polygonal PLY per element.",
    )
    p.add_argument("ifc_path")
    p.add_argument("-o", "--output-dir", required=True)
    p.add_argument("--include", nargs="*", default=None, metavar="IfcClass")
    p.add_argument("--exclude", nargs="*", default=list(DEFAULT_EXCLUDED_CLASSES))
    p.add_argument("--skip-name", action="append", default=[], metavar="REGEX",
                   help="skip elements whose Name matches (repeatable); listed in skip_report.txt. "
                        "For geometry that cannot be evaluated in bounded memory")
    p.add_argument(
        "--hole-policy", choices=["bridge", "outer", "triangulate"], default="bridge"
    )
    p.add_argument("--linear-deflection", type=float, default=1e-3)
    p.add_argument("--angular-deflection", type=float, default=0.5)
    p.add_argument("--disable-openings", action="store_true")
    p.add_argument("--min-faces", type=int, default=1)
    p.add_argument("--binary", action="store_true",
                   help="binary PLY instead of the ASCII default (~3x smaller, "
                        "not human-readable)")
    p.add_argument("--origin", default="auto",
                   help="'auto' (default, shifts only far-from-zero models), "
                        "'none', or 'x,y,z' to subtract a specific offset")
    p.add_argument("--min-face-area", type=float, default=1e-12,
                   help="drop faces at or below this area as degenerate")
    p.add_argument("--threads", type=int, default=0,
                   help="geometry threads; 0 (default) = all cores")
    p.add_argument("--max-face-degree", type=int, default=255,
                   help="split faces above this many vertices into triangles "
                        "(255 is PLY's hard limit; 0 disables the check)")
    p.add_argument("--local-coords", action="store_true", help="do not bake placements")
    p.add_argument("--group-by", choices=["element", "assembly"], default="element",
                   help="one mesh per IFC element (default) or per top-level IfcElementAssembly "
                        "(precast models, whose schedule installs whole assemblies)")
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--progress",
        dest="progress",
        action="store_true",
        default=None,
        help="force progress output (default: on when stderr is a terminal)",
    )
    g.add_argument("-q", "--quiet", dest="progress", action="store_false",
                   help="suppress progress output")
    a = p.parse_args(argv)

    try:
        elements = extract_ifc_to_ply(
            a.ifc_path,
            a.output_dir,
            include_classes=a.include,
            exclude_classes=a.exclude,
            hole_policy=a.hole_policy,
            linear_deflection=a.linear_deflection,
            angular_deflection=a.angular_deflection,
            disable_openings=a.disable_openings,
            min_faces=a.min_faces,
            binary=a.binary,
            num_threads=a.threads,
            max_face_degree=a.max_face_degree,
            min_face_area=a.min_face_area,
            origin=(
                None
                if a.origin.lower() in ("none", "")
                else "auto"
                if a.origin == "auto"
                else tuple(float(x) for x in a.origin.replace(",", " ").split())
            ),
            use_world_coords=not a.local_coords,
            progress=a.progress,
            group_by=a.group_by,
            skip_names=a.skip_name,
        )
    except KeyboardInterrupt as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 130  # conventional exit code for SIGINT
    from collections import Counter

    faces = sum(e.num_faces for e in elements)
    tri = sum(1 for e in elements if e.max_face_degree == 3)
    degrees = Counter(e.max_face_degree for e in elements)
    by_class = Counter(e.ifc_class for e in elements)

    print(f"wrote {len(elements)} elements to {a.output_dir}")
    print(f"  vertices : {sum(e.num_vertices for e in elements)}")
    print(f"  faces    : {faces}")
    print(f"  purely-triangular elements: {tri} (curved/tessellated geometry)")
    print(
        "  max face degree: "
        + ", ".join(f"{d}->{n}" for d, n in sorted(degrees.items())[:8])
        + (" ..." if len(degrees) > 8 else "")
    )
    print("  by class: " + ", ".join(f"{c} {n}" for c, n in by_class.most_common(8)))
    if _LAST_DROP_COUNT[0]:
        print(f"  {_LAST_DROP_COUNT[0]} degenerate face(s) dropped (zero area)")
    if _LAST_SPLIT_COUNT[0]:
        print(
            f"  {_LAST_SPLIT_COUNT[0]} face(s) exceeded {a.max_face_degree} vertices "
            f"and were triangulated (PLY list-count limit)"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
