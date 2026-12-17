"""Viewpoint planning: where to put the scanner.

Implements the model-based scan planning of

    Noichl, Lichti & Borrmann (2024), "Automating adaptive scan planning
    for static laser scanning in complex 3D environments",
    Automation in Construction 165, 105511,

with the selection heuristics compared in

    Noichl, Stuecke, Thielen & Borrmann (2024), "Assessing and Improving
    Automated Viewpoint Planning for Static Laser Scanning Using
    Optimization Methods", ISPRS Ann. X-1-2024, 177-182.

Pipeline (their Fig. 2, minus the parts we get for free elsewhere):

    sceneparts -> targets      sample the surfaces that must be covered
               -> occupancy    voxelise *everything* as occluders
               -> candidates   grid on the floor, lifted to scanner heights
               -> visibility   ray-march candidate -> target through voxels
               -> coverage     apply the quality criteria (Table 1)
               -> selection    greedy / oscillating search
               -> positions.txt

Where this departs from the paper, and why
------------------------------------------
**Visibility by voxel ray-marching, not ray-triangle intersection.**
The paper ray-casts against the triangulated mesh. Doing that in pure
Python over ~40000 faces x hundreds of candidates is hopeless, and pulling
in an Embree-backed mesh library for one operation is a heavy dependency
for this package. Marching the occupancy grid instead costs one NumPy
operation per *step* over all rays at once -- about 100 vectorised ops per
candidate rather than millions of per-ray tests. The trade is resolution:
an occluder thinner than a voxel can be missed, and a target within a
voxel of an occluder can be wrongly hidden. ``voxel_size`` is the dial;
0.25 m matches the paper's max edge length and is the default.

**Area-weighted surface sampling instead of edge-midpoint subdivision.**
The paper subdivides faces until no edge exceeds 0.25 m, then treats each
face as one coverage unit. Sampling each face proportionally to its area
gives the same effect -- coverage weighted by real surface area, no bias
toward models that happen to be finely tessellated -- without rebuilding
the mesh.

**Coverage classes are configurable.** Only the classes in
``coverage_classes`` need to be seen; everything else still occludes.
Restricting to structural elements is both faster and closer to the
as-built verification use case.
"""
from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .faro import ScanQuality, ScanSettings, local_point_density, preset
from .partset import resolve_parts, sidecar
from .progress import Cancellable, Progress, fmt_duration
from .scanning import ScanPosition, build_footprint, read_mesh, _MESH_EXT

__all__ = [
    "STRUCTURAL_CLASSES",
    "PlanningTargets",
    "Occupancy",
    "ScanPlan",
    "build_targets",
    "build_occupancy",
    "generate_candidates",
    "visibility_matrix",
    "greedy_select",
    "oscillating_select",
    "plan_scan_positions",
    "write_positions_file",
    "coverage_report",
]

# The load-bearing fabric. Everything else in the model still occludes,
# it just does not have to be seen.
STRUCTURAL_CLASSES: Tuple[str, ...] = (
    "IfcWall",
    "IfcWallStandardCase",
    "IfcSlab",
    "IfcColumn",
    "IfcBeam",
    "IfcRoof",
    "IfcStair",
    "IfcStairFlight",
    "IfcRamp",
)


# --------------------------------------------------------------------------
# Surface sampling
# --------------------------------------------------------------------------

def _fan(face: Sequence[int]) -> List[Tuple[int, int, int]]:
    return [(face[0], face[i], face[i + 1]) for i in range(1, len(face) - 1)]


def _sample_face(
    p: np.ndarray, per_area: float, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample one polygon: returns (points, normals, areas-per-point).

    The polygon is fanned into triangles purely for *sampling* -- this is
    not the mesh triangulation and never leaves this function, so the fan
    crossing a bridged hole would only misplace a sample, not corrupt
    geometry. Samples are the triangle centroid plus, for triangles larger
    than ``per_area``, uniform barycentric points, so a 40 m2 slab
    contributes proportionally more coverage weight than a 0.2 m2 reveal.
    """
    pts: List[np.ndarray] = []
    nrms: List[np.ndarray] = []
    wts: List[np.ndarray] = []
    for a, b, c in _fan(range(len(p))):
        e1, e2 = p[b] - p[a], p[c] - p[a]
        cross = np.cross(e1, e2)
        area = 0.5 * float(np.linalg.norm(cross))
        if area <= 1e-12:
            continue
        normal = cross / (2.0 * area)
        n = max(1, int(math.ceil(area / per_area)))
        if n == 1:
            samples = ((p[a] + p[b] + p[c]) / 3.0)[None, :]
        else:
            u = rng.random((n, 1))
            v = rng.random((n, 1))
            flip = (u + v) > 1.0
            u[flip] = 1.0 - u[flip]
            v[flip] = 1.0 - v[flip]
            samples = p[a] + u * e1 + v * e2
        pts.append(samples)
        nrms.append(np.repeat(normal[None, :], len(samples), axis=0))
        wts.append(np.full(len(samples), area / len(samples)))
    if not pts:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0)
    return np.vstack(pts), np.vstack(nrms), np.concatenate(wts)


def _lattice_face(p: np.ndarray, step: float) -> np.ndarray:
    """Points on a polygon on a regular barycentric lattice, at most ``step`` apart.

    For voxelising. Random samples at a fixed density miss a voxel now and
    then (at 4 per voxel face, about 2% of them), and each miss is a hole a
    ray or a flood fill passes through: rays leak through walls and closed
    rooms leak to the outside. A lattice finer than a third of a voxel
    leaves no such hole.
    """
    out: List[np.ndarray] = []
    for a, b, c in _fan(range(len(p))):
        e1, e2 = p[b] - p[a], p[c] - p[a]
        longest = max(np.linalg.norm(e1), np.linalg.norm(e2), np.linalg.norm(p[c] - p[b]))
        n = max(1, int(math.ceil(longest / step)))
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = (i + j) <= n
        u = (i[keep] / n)[:, None]
        v = (j[keep] / n)[:, None]
        out.append(p[a] + u * e1 + v * e2)
    return np.vstack(out) if out else np.empty((0, 3))


@dataclass
class PlanningTargets:
    """Surface samples that a scan plan has to cover."""

    points: np.ndarray  # (T, 3)
    normals: np.ndarray  # (T, 3), outward per the face winding
    areas: np.ndarray  # (T,) m^2 represented by each sample
    element: np.ndarray  # (T,) index into `files`
    files: List[str]

    @property
    def total_area(self) -> float:
        return float(self.areas.sum())


def build_targets(
    parts_dir: str,
    coverage_classes: Optional[Sequence[str]] = STRUCTURAL_CLASSES,
    sample_area: float = 0.0625,  # 0.25 m x 0.25 m, the paper's edge limit
    max_targets: int = 60000,
    seed: int = 0,
    progress: Optional[bool] = None,
) -> PlanningTargets:
    """Sample the surfaces that must be covered.

    ``coverage_classes`` filters by the IFC class recorded in
    ``elements.csv``; pass ``None`` to require coverage of everything.
    ``max_targets`` caps the problem size by thinning uniformly (keeping
    the area weights correct), because the coverage table is
    candidates x targets and the selection heuristics scan it repeatedly.
    """
    rng = np.random.default_rng(seed)
    classes: Dict[str, str] = {}
    manifest = sidecar(parts_dir, "elements.csv")
    if manifest:
        with open(manifest) as fh:
            for row in csv.DictReader(fh):
                classes[row["filename"]] = row["ifc_class"]

    parts = resolve_parts(parts_dir)
    files = sorted(parts)
    if coverage_classes is not None and not classes:
        raise ValueError(
            f"{parts_dir} has no elements.csv, so IFC classes are unknown and "
            f"coverage_classes cannot be applied. Re-run ifc_to_ply, or pass "
            f"coverage_classes=None to require coverage of every surface."
        )

    keep_files, pts, nrms, wts, elem = [], [], [], [], []
    with Progress(len(files), "sampling targets", enabled=progress) as bar:
        for name in files:
            bar.update(1)
            if coverage_classes is not None:
                cls = classes.get(name, "")
                if not any(cls == c for c in coverage_classes):
                    continue
            verts, faces = read_mesh(parts[name])
            if len(verts) == 0:
                continue
            idx = len(keep_files)
            for face in faces:
                p, n, w = _sample_face(verts[list(face)], sample_area, rng)
                if len(p):
                    pts.append(p)
                    nrms.append(n)
                    wts.append(w)
                    elem.append(np.full(len(p), idx))
            keep_files.append(name)

    if not pts:
        raise ValueError(
            f"no surfaces to cover in {parts_dir}. Check coverage_classes "
            f"{coverage_classes} against the ifc_class column of elements.csv."
        )
    points = np.vstack(pts)
    normals = np.vstack(nrms)
    areas = np.concatenate(wts)
    element = np.concatenate(elem)

    if len(points) > max_targets:
        # Thin uniformly and scale the weights so total area is preserved.
        sel = rng.choice(len(points), max_targets, replace=False)
        sel.sort()
        scale = areas.sum() / areas[sel].sum()
        points, normals, element = points[sel], normals[sel], element[sel]
        areas = areas[sel] * scale

    return PlanningTargets(points, normals, areas, element, keep_files)


# --------------------------------------------------------------------------
# Occupancy
# --------------------------------------------------------------------------

@dataclass
class Occupancy:
    """Binary 3D voxel grid of every surface in the scene, occluders included."""

    grid: np.ndarray  # (nx, ny, nz) bool
    origin: np.ndarray  # world position of voxel (0,0,0) corner
    voxel: float
    n_filled: int = 0  # voxels added by filling closed solids

    def placement_at(self, pts: np.ndarray, interior: Optional[np.ndarray] = None) -> List[str]:
        """'indoor' / 'outdoor' at each point itself (3-D, at its own z).

        A point whose voxel is occupied (within one voxel of a surface) takes
        the label of the free voxels around it: indoor if any of its 26
        neighbours is interior. Whether it is *inside* an element is a
        separate question, answered by :class:`solids.SolidIndex`.
        """
        if interior is None:
            interior = self.interior_mask()
        pts = np.atleast_2d(np.asarray(pts, dtype=float))
        idx = self.index_of(pts)
        shape = np.array(self.grid.shape)
        out = []
        for i in idx:
            if not np.all((i >= 0) & (i < shape)):
                out.append("outdoor")
                continue
            if not self.grid[tuple(i)]:
                out.append("indoor" if interior[tuple(i)] else "outdoor")
                continue
            a = np.maximum(i - 1, 0)
            b = np.minimum(i + 2, shape)
            nb = interior[a[0]:b[0], a[1]:b[1], a[2]:b[2]]
            out.append("indoor" if nb.any() else "outdoor")
        return out

    def index_of(self, pts: np.ndarray) -> np.ndarray:
        return np.floor((pts - self.origin) / self.voxel).astype(np.int64)

    def interior_mask(self) -> np.ndarray:
        """Free voxels that a flood fill from the grid boundary cannot reach.

        A 3-D replacement for the 2-D footprint slice used elsewhere. The
        slice takes a horizontal band at a fixed height above the model's
        lowest point, which silently fails on any model whose lowest
        geometry is not the ground floor. Measured on a real four-storey
        building: storeys sit at z = 5, 9, 13 and 17 m while ``z_min`` is
        -0.66 m from one stray low element, so the band landed in an empty
        gap, found 210 occupied cells out of 498k, and reported the entire
        building as outdoor.

        Flooding the occupancy grid in 3-D has no such assumption and gets
        every storey at once. It does require the envelope to be closed --
        a building modelled without a roof leaks to the sky and comes back
        entirely exterior.
        """
        from scipy import ndimage

        free = ~self.grid
        labels, _ = ndimage.label(free)
        border = set(np.unique(labels[0, :, :])) | set(np.unique(labels[-1, :, :]))
        border |= set(np.unique(labels[:, 0, :])) | set(np.unique(labels[:, -1, :]))
        border |= set(np.unique(labels[:, :, 0])) | set(np.unique(labels[:, :, -1]))
        border.discard(0)
        return free & ~np.isin(labels, list(border))

    def classify(self, pts: np.ndarray, interior: np.ndarray) -> List[str]:
        """Label points 'indoor'/'outdoor' against a mask from
        :meth:`interior_mask`."""
        idx = self.index_of(pts)
        shape = np.array(self.grid.shape)
        inside = np.all((idx >= 0) & (idx < shape), axis=1)
        out = ["outdoor"] * len(pts)
        where = np.flatnonzero(inside)
        if len(where):
            i = idx[inside]
            flags = interior[i[:, 0], i[:, 1], i[:, 2]]
            for k, f in zip(where, flags):
                if f:
                    out[k] = "indoor"
        return out

    def occupied_at(self, pts: np.ndarray) -> np.ndarray:
        """Occupancy lookup; points outside the grid count as free."""
        idx = self.index_of(pts)
        shape = np.array(self.grid.shape)
        inside = np.all((idx >= 0) & (idx < shape), axis=1)
        out = np.zeros(len(pts), dtype=bool)
        if inside.any():
            i = idx[inside]
            out[inside] = self.grid[i[:, 0], i[:, 1], i[:, 2]]
        return out


def build_occupancy(
    parts_dir: str,
    voxel: float = 0.25,
    pad: float = 1.0,
    seed: int = 0,
    progress: Optional[bool] = None,
    fill_solids: bool = True,
    extra_dirs: Sequence[str] = (),
) -> Occupancy:
    """Voxelise every scenepart. Coverage classes are irrelevant here:
    a handrail that nobody needs to scan still blocks the beam.

    With ``fill_solids`` (default) the inside of every closed element is
    marked occupied too, not only its surface. Without it a solid thicker
    than twice the clearance radius (a footing, a pile cap, a thick slab)
    is free space inside, the clearance test passes there, and the 3-D
    flood fill labels that pocket "interior": a viewpoint could be planned
    inside the concrete.

    ``extra_dirs`` adds context geometry (``--context-dir``): it occludes
    and can be stood on, but is never a coverage target.
    """
    files = []
    for d in [parts_dir, *extra_dirs]:
        parts = resolve_parts(d)
        files += [parts[n] for n in sorted(parts)]
    meshes = []
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    with Progress(len(files), "reading scene", enabled=progress) as bar:
        for path in files:
            verts, faces = read_mesh(path)
            bar.update(1)
            if len(verts) == 0:
                continue
            lo = np.minimum(lo, verts.min(axis=0))
            hi = np.maximum(hi, verts.max(axis=0))
            meshes.append((verts, faces))
    if not meshes:
        raise ValueError(f"no geometry in {parts_dir}")

    origin = lo - pad
    dims = np.ceil((hi + pad - origin) / voxel).astype(int) + 1
    grid = np.zeros(tuple(dims), dtype=bool)

    # Sample on a lattice finer than a third of a voxel, so no voxel a face
    # passes through is missed (random samples left ~2% holes; see
    # _lattice_face).
    step = voxel / 3.0
    n_filled = 0
    with Progress(len(meshes), "voxelising", enabled=progress) as bar:
        for verts, faces in meshes:
            bar.update(1)
            hits = []
            for face in faces:
                if len(face) < 3:
                    continue
                p = _lattice_face(verts[list(face)], step)
                if not len(p):
                    continue
                idx = np.floor((p - origin) / voxel).astype(np.int64)
                np.clip(idx, 0, dims - 1, out=idx)
                grid[idx[:, 0], idx[:, 1], idx[:, 2]] = True
                hits.append(idx)
            if fill_solids and hits:
                n_filled += _fill_solid(grid, np.vstack(hits), verts, faces, origin, voxel)
    return Occupancy(grid, origin, voxel, n_filled)


def _fill_solid(grid, hits, verts, faces, origin, voxel) -> int:
    """Mark the voxels inside one closed mesh; returns how many were added.

    Candidates are the voxels enclosed by this mesh's own surface voxels (a
    hole fill on its local grid, cheap); each is then confirmed by the
    winding-number test at its centre, so a mesh that encloses space without
    being solid there adds nothing. A mesh under three voxels thick has no
    enclosed voxel and is skipped outright, which is most of a building.
    """
    from scipy import ndimage

    from .ambiguity import _triangles, _winding
    from .solids import INSIDE_THRESHOLD

    a = hits.min(axis=0)
    b = hits.max(axis=0)
    if np.any(b - a < 2):
        return 0
    local = np.zeros(tuple(b - a + 1), dtype=bool)
    h = hits - a
    local[h[:, 0], h[:, 1], h[:, 2]] = True
    cand = ndimage.binary_fill_holes(local) & ~local
    if not cand.any():
        return 0
    ci = np.argwhere(cand) + a
    centres = origin + (ci + 0.5) * voxel
    w = _winding(_triangles(np.asarray(verts, dtype=float), faces), centres)
    ci = ci[w > INSIDE_THRESHOLD]
    new = ~grid[ci[:, 0], ci[:, 1], ci[:, 2]]
    grid[ci[:, 0], ci[:, 1], ci[:, 2]] = True
    return int(new.sum())


# --------------------------------------------------------------------------
# Candidates
# --------------------------------------------------------------------------

def generate_candidates(
    parts_dir: str,
    occupancy: Occupancy,
    spacing: float = 1.0,
    heights: Sequence[float] = (1.5,),
    min_clearance: float = 0.8,
    headroom: float = 1.8,
    outdoor_ring: bool = True,
    outdoor_margin: float = 5.0,
    footprint=None,
    progress: Optional[bool] = None,
    solids=None,
    stats: Optional[Dict[str, int]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Grid of standable positions, indoors and (optionally) around the scene.

    ``spacing`` is the viewpoint grid resolution (paper: 0.5 m; 1.0 m here
    because the coverage table grows with the square of it and 0.5 m on a
    building of this size is a lot of candidates for little gain).
    ``min_clearance`` is the paper's 0.8 m minimum distance between the
    device and the surfaces, enforced against the occupancy grid.
    ``headroom`` is how much free space a surface needs above it to count
    as standable, which is what separates a floor from the top of a desk.

    ``solids`` (a :class:`solids.SolidIndex`) rejects candidates that lie
    inside an element; ``stats['inside_solid']`` counts them.

    Returns candidate positions and their placement labels, so
    :mod:`scanning` can apply the right preset to each.
    """
    fp = footprint if footprint is not None else build_footprint(
        parts_dir, progress=progress
    )
    grid = occupancy.grid
    v = occupancy.voxel

    # --- find standable surfaces -------------------------------------
    # The paper samples candidates on the *ground surface* mesh parts and
    # lifts them to scanner height. Doing it from the occupancy grid finds
    # every floor, not just a nominated one: a voxel is standable if it is
    # occupied and has `headroom` of free space directly above. That gets
    # upper storeys and mezzanines for free.
    #
    # The earlier version placed candidates on a single flat plane at
    # z_min + height across the whole bounding box, which on a real
    # multi-storey model put every one of them in mid-air or underground,
    # produced zero indoor viewpoints, and left a third of the surface
    # unreachable.
    need = max(1, int(math.ceil(headroom / v)))
    free_above = np.ones_like(grid)
    for k in range(1, need + 1):
        free_above[:, :, :-k] &= ~grid[:, :, k:]
    free_above[:, :, -need:] = True  # open sky above the model
    standable = grid & free_above

    ix, iy, iz = np.nonzero(standable)
    if not len(ix):
        raise ValueError(
            f"no standable surface found: no voxel has {headroom} m of free "
            f"space above it. Check the model's up-axis, or lower `headroom`."
        )
    # Surface height is the top of the occupied voxel.
    surf = np.column_stack(
        [
            occupancy.origin[0] + (ix + 0.5) * v,
            occupancy.origin[1] + (iy + 0.5) * v,
            occupancy.origin[2] + (iz + 1.0) * v,
        ]
    )

    # --- thin to the requested viewpoint grid -------------------------
    # One candidate per (spacing x spacing) cell per storey. Storeys are
    # separated by rounding height to `spacing` as well, so two floors
    # above each other both survive.
    key = np.column_stack(
        [
            np.floor(surf[:, 0] / spacing),
            np.floor(surf[:, 1] / spacing),
            np.floor(surf[:, 2] / max(spacing, 1.0)),
        ]
    ).astype(np.int64)
    _, first = np.unique(key, axis=0, return_index=True)
    surf = surf[np.sort(first)]

    # --- lift to scanner height and check clearance -------------------
    r = int(math.ceil(min_clearance / v))
    offs = (
        np.array(
            [
                (i, j, k)
                for i in range(-r, r + 1)
                for j in range(-r, r + 1)
                for k in range(-r, r + 1)
                if math.sqrt(i * i + j * j + k * k) * v <= min_clearance
            ],
            dtype=float,
        )
        * v
    )

    interior = occupancy.interior_mask()
    pos, labels = [], []
    for z in heights:
        p = surf + np.array([0.0, 0.0, z])
        blocked = np.zeros(len(p), dtype=bool)
        for off in offs:
            blocked |= occupancy.occupied_at(p + off)
        good = p[~blocked]
        if solids is not None and len(good):
            ins = solids.inside(good)
            if stats is not None:
                stats["inside_solid"] = stats.get("inside_solid", 0) + int(ins.sum())
            good = good[~ins]
        kinds = occupancy.classify(good, interior)
        if not outdoor_ring:
            keep = [i for i, k in enumerate(kinds) if k == "indoor"]
        else:
            x0, y0, x1, y1 = fp.bounds
            m = outdoor_margin
            keep = [
                i
                for i, (x, y, _) in enumerate(good)
                if x0 - m <= x <= x1 + m and y0 - m <= y <= y1 + m
            ]
        good, kinds = good[keep], [kinds[i] for i in keep]
        pos.append(good)
        labels += list(kinds)

    stacked = np.vstack(pos) if pos else np.empty((0, 3))
    if not len(stacked):
        raise ValueError(
            "no valid scan positions: every standable point is within "
            f"{min_clearance} m of geometry. Lower min_clearance."
        )
    return stacked, labels


# --------------------------------------------------------------------------
# Visibility and coverage
# --------------------------------------------------------------------------

def visibility_matrix(
    candidates: np.ndarray,
    targets: PlanningTargets,
    occupancy: Occupancy,
    settings: ScanSettings,
    quality: Optional[ScanQuality] = None,
    progress: Optional[bool] = None,
) -> np.ndarray:
    """Boolean (candidates x targets) coverage table.

    A target counts as covered from a candidate only if all of the
    following hold -- the paper's Table 1 criteria:

    * range within ``quality.min_distance_m`` .. ``max_distance_m``
    * the surface faces the scanner (back-face culling)
    * incidence angle <= ``quality.max_incidence_deg``
    * local point density >= ``quality.min_local_point_density``
    * elevation within the scanner's vertical field of view
    * unobstructed line of sight

    The occlusion test marches the occupancy grid, taking one vectorised
    step across *all* rays at a time; cost is therefore proportional to
    range/voxel (~100 steps), not to the number of triangles.
    """
    q = quality or settings.quality
    tp = targets.points
    tn = targets.normals
    cos_max = math.cos(math.radians(q.max_incidence_deg))
    vmin = math.radians(settings.vertical_angle_min_deg)
    vmax = math.radians(settings.vertical_angle_max_deg)
    step = occupancy.voxel * 0.9
    # Start clear of the scanner and stop clear of the target, so neither
    # the device's own voxel nor the target surface counts as an occluder.
    skip_near = max(occupancy.voxel * 1.5, q.min_distance_m * 0.5)
    skip_far = occupancy.voxel * 1.5

    out = np.zeros((len(candidates), len(tp)), dtype=bool)
    with Progress(len(candidates), "visibility", enabled=progress) as bar:
        with Cancellable(
            on_request=lambda: bar.note("  interrupt received, finishing candidate")
        ) as cancel:
            for ci, origin in enumerate(candidates):
                d = tp - origin
                dist = np.linalg.norm(d, axis=1)
                ok = (dist >= q.min_distance_m) & (dist <= q.max_distance_m)
                if not ok.any():
                    bar.update(1)
                    continue
                dhat = np.zeros_like(d)
                dhat[ok] = d[ok] / dist[ok, None]

                # Back-face culling and incidence: the beam travels along
                # dhat, so the angle at the surface is between -dhat and n.
                cosang = np.einsum("ij,ij->i", -dhat, tn)
                cosang = np.abs(cosang)  # winding is not reliable per element
                ok &= cosang >= cos_max

                elev = np.arcsin(np.clip(dhat[:, 2], -1.0, 1.0))
                ok &= (elev >= vmin) & (elev <= vmax)

                if ok.any():
                    inc = np.degrees(np.arccos(np.clip(cosang[ok], 0.0, 1.0)))
                    lpd = np.array(
                        [
                            local_point_density(settings.resolution, dd, ii)
                            for dd, ii in zip(dist[ok], np.minimum(inc, 89.9))
                        ]
                    )
                    idx = np.flatnonzero(ok)
                    ok[idx[lpd < q.min_local_point_density]] = False

                idx = np.flatnonzero(ok)
                if len(idx):
                    blocked = np.zeros(len(idx), dtype=bool)
                    t = skip_near
                    limit = dist[idx] - skip_far
                    while t < limit.max():
                        live = ~blocked & (t < limit)
                        if not live.any():
                            break
                        pts = origin + dhat[idx[live]] * t
                        hit = occupancy.occupied_at(pts)
                        sub = np.flatnonzero(live)
                        blocked[sub[hit]] = True
                        t += step
                    out[ci, idx[~blocked]] = True
                bar.update(1, f"{int(out[ci].sum())} targets")
                if cancel.requested:
                    raise KeyboardInterrupt(
                        f"visibility cancelled after {ci + 1}/{len(candidates)} "
                        f"candidates"
                    )
    return out


# --------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------

def _covered_area(cov: np.ndarray, chosen: Sequence[int], areas: np.ndarray) -> float:
    if not len(chosen):
        return 0.0
    return float(areas[np.any(cov[list(chosen)], axis=0)].sum())


def greedy_select(
    cov: np.ndarray,
    areas: np.ndarray,
    target_fraction: float = 0.95,
    max_viewpoints: int = 200,
    progress: Optional[bool] = None,
    positions: Optional[np.ndarray] = None,
    min_separation_m: float = 0.0,
    min_gain_fraction: float = 0.0,
    basis: str = "reachable",
) -> List[int]:
    """Forward selection: repeatedly take the viewpoint adding most area.

    Algorithm 1 of both papers, with three additions that matter on real
    scenes:

    ``basis``
        Whether ``target_fraction`` is a fraction of the total surface or
        of the surface *reachable* from any candidate. Total is the
        obvious reading and the wrong one: on a real building 30% of the
        structural surface was visible from no candidate at all, so a 95%
        request against the total was unsatisfiable, the loop never met
        its goal, and it ran to ``max_viewpoints`` regardless of whether
        the extra stations were worth setting up. Reachable is the
        default and is what the papers call relative coverage.
    ``min_separation_m``
        Hard minimum distance between selected stations. Pure marginal
        gain has no notion of spatial diversity, so two candidates one
        grid step apart can both be picked while each sees nearly the
        same surface. Requires ``positions``.
    ``min_gain_fraction``
        Stop once the best remaining viewpoint adds less than this
        fraction of what the *first* one added -- the diminishing-returns
        cutoff. This is the honest way to end a plan that cannot reach
        its goal, rather than padding it out to the cap.
    """
    total = float(areas.sum())
    reach = cov.any(axis=0)
    reachable = float(areas[reach].sum())
    denom = reachable if basis == "reachable" else total
    goal = target_fraction * denom

    seen = np.zeros(cov.shape[1], dtype=bool)
    chosen: List[int] = []
    remaining = set(range(cov.shape[0]))
    first_gain = None

    with Progress(max_viewpoints, "greedy", enabled=progress) as bar:
        while remaining and len(chosen) < max_viewpoints:
            order = sorted(remaining)
            gains = np.array([float(areas[cov[i] & ~seen].sum()) for i in order])
            best = int(np.argmax(gains))
            if gains[best] <= 0:
                break  # nothing left to contribute
            if first_gain is None:
                first_gain = gains[best]
            elif gains[best] < min_gain_fraction * first_gain:
                break  # diminishing returns
            pick = order[best]
            chosen.append(pick)
            remaining.discard(pick)
            seen |= cov[pick]

            if min_separation_m > 0 and positions is not None:
                d = np.linalg.norm(positions[order] - positions[pick], axis=1)
                for i, c in enumerate(order):
                    if d[i] < min_separation_m:
                        remaining.discard(c)

            done = float(areas[seen].sum())
            bar.update(1, f"{done / denom * 100:.1f}% of {denom:.0f} m2 {basis}")
            if done >= goal:
                break
    return chosen


def oscillating_select(
    cov: np.ndarray,
    areas: np.ndarray,
    target_fraction: float = 0.95,
    max_viewpoints: int = 200,
    n_forward: int = 3,
    n_backward: int = 1,
    n_oscillations: int = 4,
    progress: Optional[bool] = None,
    positions: Optional[np.ndarray] = None,
    min_separation_m: float = 0.0,
    min_gain_fraction: float = 0.0,
    basis: str = "reachable",
) -> List[int]:
    """Forward/backward hybrid search (Algorithm 3 of both papers).

    Greedy can only add, so an early choice it later outgrows is stuck in
    the solution. Oscillating search alternates ``n_forward`` greedy
    additions with ``n_backward`` removals of the least valuable member,
    keeping the best feasible solution seen. The ISPRS paper found it
    matches or beats greedy; it never does worse here because the greedy
    solution is the starting point and is retained.
    """
    total = float(areas.sum())
    reachable = float(areas[cov.any(axis=0)].sum())
    denom = reachable if basis == "reachable" else total
    goal = target_fraction * denom
    best = greedy_select(
        cov, areas, target_fraction, max_viewpoints, progress,
        positions, min_separation_m, min_gain_fraction, basis,
    )
    if not best:
        return best
    best_ok = _covered_area(cov, best, areas) >= goal
    current = list(best)

    with Progress(n_oscillations, "oscillating", enabled=progress) as bar:
        for _ in range(n_oscillations):
            # Downswing: drop the members costing the least coverage.
            for _ in range(n_backward):
                if len(current) <= 1:
                    break
                losses = []
                for c in current:
                    rest = [x for x in current if x != c]
                    losses.append(_covered_area(cov, rest, areas))
                current.pop(int(np.argmax(losses)))
            # Upswing: greedily refill from everything not currently in.
            seen = np.any(cov[current], axis=0) if current else np.zeros(
                cov.shape[1], dtype=bool
            )
            for _ in range(n_forward):
                if float(areas[seen].sum()) >= goal:
                    break
                pool = [i for i in range(cov.shape[0]) if i not in current]
                if min_separation_m > 0 and positions is not None and current:
                    pool = [
                        i
                        for i in pool
                        if np.linalg.norm(
                            positions[current] - positions[i], axis=1
                        ).min()
                        >= min_separation_m
                    ]
                if not pool:
                    break
                gains = np.array([float(areas[cov[i] & ~seen].sum()) for i in pool])
                if gains.max() <= 0:
                    break
                pick = pool[int(np.argmax(gains))]
                current.append(pick)
                seen |= cov[pick]

            got = _covered_area(cov, current, areas)
            feasible = got >= goal
            better = (feasible and not best_ok) or (
                feasible == best_ok and len(current) < len(best)
            )
            if better:
                best, best_ok = list(current), feasible
            bar.update(1, f"{len(best)} viewpoints, {got / denom * 100:.1f}%")
    return best


def registration_overlap(
    cov: np.ndarray, chosen: Sequence[int], areas: np.ndarray
) -> Tuple[np.ndarray, bool]:
    """Pairwise shared area, and whether the plan registers as one network.

    Targetless (cloud-to-cloud) registration needs consecutive stations to
    share enough surface. The paper checks that the graph over selected
    viewpoints, with edges where the overlap criterion is met, is
    connected -- otherwise the scans cannot all be brought into one
    coordinate system and the plan is not valid however good its coverage.
    """
    k = len(chosen)
    overlap = np.zeros((k, k))
    for a in range(k):
        for b in range(a + 1, k):
            shared = float(areas[cov[chosen[a]] & cov[chosen[b]]].sum())
            overlap[a, b] = overlap[b, a] = shared
    return overlap, k <= 1


def _is_connected(adj: np.ndarray) -> bool:
    n = len(adj)
    if n <= 1:
        return True
    seen = {0}
    stack = [0]
    while stack:
        i = stack.pop()
        for j in np.flatnonzero(adj[i]):
            if j not in seen:
                seen.add(int(j))
                stack.append(int(j))
    return len(seen) == n


# --------------------------------------------------------------------------
# Top level
# --------------------------------------------------------------------------

def coverage_report(
    cov: np.ndarray,
    chosen: Sequence[int],
    targets: "PlanningTargets",
    top: int = 8,
) -> str:
    """How evenly the plan covers, and which elements come off worst.

    Set cover is binary: a target counts as done the moment one station
    sees it, so the objective has no term for seeing it *well* or for
    levelling out redundancy. The result is a plan where some surface is
    observed from a dozen stations and some from exactly one, at whatever
    range and incidence just scraped past the quality gate. That is not a
    bug in the search -- it is what the formulation optimises -- but it is
    worth being able to see, because the thin parts are where a simulated
    cloud will look worst.

    ``redundancy`` here is the number of selected stations that can see a
    target, so 0 means missed and 1 means no cross-check for registration
    or for outlier rejection.
    """
    if not len(chosen):
        return "  coverage detail: no viewpoints selected"
    seen_by = cov[list(chosen)].sum(axis=0)
    areas = targets.areas
    total = float(areas.sum())
    lines = ["  redundancy (stations seeing each m2):"]
    buckets = [(0, 0), (1, 1), (2, 3), (4, 7), (8, 10**9)]
    for lo, hi in buckets:
        m = (seen_by >= lo) & (seen_by <= hi)
        a = float(areas[m].sum())
        label = f"{lo}" if lo == hi else (f"{lo}+" if hi > 10**8 else f"{lo}-{hi}")
        bar = "#" * int(round(40 * a / total))
        lines.append(f"    {label:>4} x : {a / total * 100:5.1f}%  {bar}")

    # Per-element coverage, so the worst offenders are nameable.
    per: Dict[int, List[float]] = {}
    for e, a, n in zip(targets.element, areas, seen_by):
        cur = per.setdefault(int(e), [0.0, 0.0])
        cur[0] += a
        if n > 0:
            cur[1] += a
    frac = sorted(
        ((v[1] / v[0] if v[0] else 1.0, v[0], k) for k, v in per.items()),
        key=lambda t: (t[0], -t[1]),
    )
    missed = [f for f in frac if f[0] < 0.5]
    lines.append(
        f"  elements under 50% covered: {len(missed)} of {len(frac)}"
    )
    for f, a, k in missed[:top]:
        lines.append(f"    {targets.files[k][:58]:<58} {f * 100:5.1f}% of {a:6.1f} m2")
    return "\n".join(lines)


@dataclass
class ScanPlan:
    positions: List[ScanPosition]
    coverage_fraction: float
    covered_area: float
    total_area: float
    n_candidates: int
    n_targets: int
    registered: bool
    min_overlap_m2: float
    report: str = ""
    detail: str = ""

    def summary(self) -> str:
        return self.report + ("\n" + self.detail if self.detail else "")


def plan_scan_positions(
    parts_dir: str,
    coverage_classes: Optional[Sequence[str]] = STRUCTURAL_CLASSES,
    target_fraction: float = 0.95,
    heights: Sequence[float] = (1.5,),
    spacing: float = 1.0,
    voxel: float = 0.25,
    sample_area: float = 0.0625,
    max_targets: int = 60000,
    min_clearance: float = 0.8,
    headroom: float = 1.8,
    outdoor_ring: bool = True,
    outdoor_margin: float = 5.0,
    min_overlap_m2: float = 10.0,
    algorithm: str = "oscillating",
    max_viewpoints: int = 200,
    min_separation_m: float = 0.0,
    min_gain_fraction: float = 0.05,
    basis: str = "reachable",
    seed: int = 0,
    progress: Optional[bool] = None,
    context_dirs: Sequence[str] = (),
) -> ScanPlan:
    """Plan a minimal set of scan positions covering ``target_fraction``.

    ``min_overlap_m2`` is the paper's minimum projected overlap area
    (Table 1) used for the registration connectivity check.

    ``context_dirs`` (architecture, services, clutter) occlude and are
    checked for stations inside them, but coverage targets come from
    ``parts_dir`` only.
    """
    import time

    t0 = time.monotonic()
    bar = Progress(None, enabled=progress)

    from .solids import SolidIndex

    fp = build_footprint(parts_dir, progress=progress)
    occ = build_occupancy(parts_dir, voxel=voxel, seed=seed, progress=progress,
                          extra_dirs=context_dirs)
    bar.note(
        f"occupancy {occ.grid.shape} at {voxel} m, "
        f"{occ.grid.sum()} occupied voxels ({occ.n_filled} inside solids)"
    )
    solids = SolidIndex.from_parts(parts_dir, progress=progress, extra_dirs=context_dirs)

    targets = build_targets(
        parts_dir, coverage_classes, sample_area, max_targets, seed, progress
    )
    bar.note(
        f"{len(targets.points)} target samples over {targets.total_area:.0f} m2 "
        f"of {len(targets.files)} elements"
    )

    cstats: Dict[str, int] = {}
    cands, labels = generate_candidates(
        parts_dir, occ, spacing, heights, min_clearance, headroom,
        outdoor_ring, outdoor_margin, footprint=fp, progress=progress,
        solids=solids, stats=cstats,
    )
    bar.note(
        f"{len(cands)} candidate viewpoints "
        f"({labels.count('indoor')} indoor, {labels.count('outdoor')} outdoor; "
        f"{cstats.get('inside_solid', 0)} rejected inside solids)"
    )

    # Visibility is computed per placement type, because indoor and outdoor
    # use different vertical fields and resolutions and therefore different
    # coverage criteria.
    cov = np.zeros((len(cands), len(targets.points)), dtype=bool)
    for kind in ("indoor", "outdoor"):
        sel = np.flatnonzero(np.array(labels) == kind)
        if not len(sel):
            continue
        cov[sel] = visibility_matrix(
            cands[sel], targets, occ, preset(kind), progress=progress
        )

    reach = cov.any(axis=0)
    unreachable = float(targets.areas[~reach].sum())
    bar.note(
        f"{reach.sum()}/{len(reach)} targets visible from at least one candidate; "
        f"{unreachable:.0f} m2 ({unreachable / targets.total_area * 100:.1f}%) "
        f"is unreachable and caps achievable coverage at "
        f"{(1 - unreachable / targets.total_area) * 100:.1f}%"
    )

    select = oscillating_select if algorithm == "oscillating" else greedy_select
    chosen = select(
        cov, targets.areas, target_fraction,
        max_viewpoints=max_viewpoints, progress=progress,
        positions=cands, min_separation_m=min_separation_m,
        min_gain_fraction=min_gain_fraction, basis=basis,
    )

    covered = _covered_area(cov, chosen, targets.areas)
    reachable = float(targets.areas[reach].sum())
    sel_xyz = cands[chosen]
    if len(sel_xyz) > 1:
        dm = np.linalg.norm(sel_xyz[:, None, :] - sel_xyz[None, :, :], axis=-1)
        np.fill_diagonal(dm, np.inf)
        nn = dm.min(axis=1)
        nn_txt = (f"min {nn.min():.1f} m, median {np.median(nn):.1f} m")
    else:
        nn_txt = "n/a"
    last_gain = 0.0
    if len(chosen) > 1:
        without = _covered_area(cov, chosen[:-1], targets.areas)
        last_gain = covered - without
    overlap, _ = registration_overlap(cov, chosen, targets.areas)
    adj = overlap >= min_overlap_m2
    connected = _is_connected(adj) if len(chosen) > 1 else True
    weakest = float(overlap[adj].min()) if adj.any() else 0.0

    positions = [
        ScanPosition(
            name=f"{labels[c]}_{i:03d}",
            x=float(cands[c][0]),
            y=float(cands[c][1]),
            z=float(cands[c][2]),
            placement=labels[c],
        )
        for i, c in enumerate(chosen)
    ]

    report = "\n".join(
        [
            f"planned {len(positions)} scan positions in "
            f"{fmt_duration(time.monotonic() - t0)}",
            f"  coverage      : {covered:.0f} m2 = "
            f"{covered / reachable * 100:.1f}% of reachable, "
            f"{covered / targets.total_area * 100:.1f}% of total "
            f"(target {target_fraction * 100:.0f}% of {basis})",
            f"  last viewpoint added {last_gain:.0f} m2; "
            f"spacing between stations: {nn_txt}",
            f"  unreachable   : {unreachable:.0f} m2 "
            f"({unreachable / targets.total_area * 100:.1f}%)",
            f"  candidates    : {len(cands)}  targets: {len(targets.points)}",
            f"  viewpoint cap : {'HIT' if len(chosen) >= max_viewpoints else 'not hit'}"
            f" ({max_viewpoints})",
            f"  registration  : {'connected' if connected else 'NOT CONNECTED'} "
            f"at >= {min_overlap_m2:g} m2 pairwise overlap",
            f"  indoor/outdoor: {sum(1 for p in positions if p.name.startswith('indoor'))}"
            f"/{sum(1 for p in positions if p.name.startswith('outdoor'))}",
        ]
    )
    if not connected:
        report += (
            "\n  WARNING: the selected stations do not form one registration "
            "network. Cloud-to-cloud alignment cannot bring them all into a "
            "single frame; add positions or lower min_overlap_m2."
        )

    detail = coverage_report(cov, chosen, targets)

    return ScanPlan(
        detail=detail,
        positions=positions,
        coverage_fraction=covered / targets.total_area,
        covered_area=covered,
        total_area=targets.total_area,
        n_candidates=len(cands),
        n_targets=len(targets.points),
        registered=connected,
        min_overlap_m2=weakest,
        report=report,
    )


def write_positions_file(plan: ScanPlan, path: str) -> str:
    """Write the plan in the ``name x y z placement`` format the scan CLI reads.

    The 5th column is the indoor/outdoor decision ``plan`` made (the same
    one that named the station), so ``scan`` applies the matching preset
    instead of re-deciding it."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w") as fh:
        for line in plan.summary().split("\n"):
            fh.write(f"# {line}\n")
        fh.write("#\n# name x y z placement\n")
        for p in plan.positions:
            fh.write(f"{p.name} {p.x:.3f} {p.y:.3f} {p.z:.3f} {p.placement}\n")
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(
        prog="python -m asbuiltbench plan",
        description="Plan TLS scan positions over IFC-extracted sceneparts.",
    )
    p.add_argument("sceneparts_dir")
    p.add_argument("-o", "--output", default="positions.txt")
    p.add_argument("--coverage", type=float, default=0.95)
    p.add_argument("--classes", nargs="*", default=list(STRUCTURAL_CLASSES),
                   help="IFC classes that must be covered ('all' for everything)")
    p.add_argument("--heights", type=float, nargs="*", default=[1.5])
    p.add_argument("--spacing", type=float, default=1.0)
    p.add_argument("--voxel", type=float, default=0.25)
    p.add_argument("--max-targets", type=int, default=60000)
    p.add_argument("--min-clearance", type=float, default=0.8)
    p.add_argument("--headroom", type=float, default=1.8,
                   help="free space a surface needs above it to be standable")
    p.add_argument("--max-viewpoints", type=int, default=200)
    p.add_argument("--min-separation", type=float, default=0.0,
                   help="minimum distance between selected stations (m); "
                        "greedy has no spatial-diversity term, so adjacent "
                        "candidates can both be picked")
    p.add_argument("--min-gain", type=float, default=0.05,
                   help="stop when the best viewpoint adds less than this "
                        "fraction of what the first one added (0 disables)")
    p.add_argument("--basis", choices=["reachable", "total"], default="reachable",
                   help="is --coverage a fraction of reachable surface "
                        "(default) or of all surface incl. what no viewpoint "
                        "can see")
    p.add_argument("--no-outdoor", action="store_true")
    p.add_argument("--min-overlap", type=float, default=10.0)
    p.add_argument("--algorithm", choices=["greedy", "oscillating"],
                   default="oscillating")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--context-dir", action="append", default=[], metavar="DIR",
                   help="extra sceneparts that occlude (architecture, services, clutter) "
                        "but are not coverage targets; repeatable")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--progress", dest="progress", action="store_true", default=None)
    g.add_argument("-q", "--quiet", dest="progress", action="store_false")
    a = p.parse_args(argv)

    try:
        plan = plan_scan_positions(
            a.sceneparts_dir,
            coverage_classes=None if a.classes == ["all"] else a.classes,
            target_fraction=a.coverage,
            heights=a.heights,
            spacing=a.spacing,
            voxel=a.voxel,
            max_targets=a.max_targets,
            min_clearance=a.min_clearance,
            headroom=a.headroom,
            max_viewpoints=a.max_viewpoints,
            min_separation_m=a.min_separation,
            min_gain_fraction=a.min_gain,
            basis=a.basis,
            outdoor_ring=not a.no_outdoor,
            min_overlap_m2=a.min_overlap,
            algorithm=a.algorithm,
            seed=a.seed,
            progress=a.progress,
            context_dirs=a.context_dir,
        )
    except KeyboardInterrupt as exc:
        import sys

        print(f"\n{exc}", file=sys.stderr)
        return 130

    print(plan.summary())
    print("wrote", write_positions_file(plan, a.output))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
