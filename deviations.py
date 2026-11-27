"""As-built deviations: perturb elements, and record exactly what was done.

The point of this package is evaluating object-detection and as-built
verification methods. That needs two things this module provides:

1. A *plausible* as-built model -- elements displaced, out of plumb, and
   slightly the wrong size relative to the design.
2. A complete, machine-readable record of every change, keyed by IFC
   GlobalId, so a method's output can be scored against the truth.

Why not HELIOS++'s own scene transforms
---------------------------------------
HELIOS++ scene parts accept ``translate``, ``rotation`` and ``scale``
filters, so the obvious implementation is to leave the meshes alone and
write the deviation into ``scene.xml`` per part. That was considered and
rejected for four reasons, in increasing order of severity.

1. **The rotation filter turns about the scene origin, not the element.**
   It is a plain rotation of the part's coordinates, so a 2 deg tilt
   applied to an element standing 100 m from the origin swings it several
   metres sideways instead of leaning it in place. Getting a *base-pivot*
   tilt -- the physically correct one, where a column leans from where it
   is cast in -- needs translate-to-origin, rotate, translate-back, and
   the filter chain applies filters in file order without a way to
   express that composition cleanly per part.

2. **The scale filter is uniform and origin-centred.** Cross-section
   deviation means scaling an element's *thickness* while leaving its
   length alone, in the element's own frame. A single scalar about the
   scene origin cannot express that: it changes the element's size and
   its position at once, and scales the column's height along with its
   width.

3. **The planner would see the wrong building.** :mod:`planning` computes
   occlusion and visibility from the meshes. If deviations lived only in
   ``scene.xml``, the planner would place viewpoints against the
   as-designed geometry while HELIOS++ scanned the as-built -- so a
   column that moved 0.5 m would still be treated as visible from a
   station it no longer faces. Every stage must agree on where things
   are, and the mesh is the only representation all of them read.

4. **The deviated model would not exist as an artefact.** Nothing could
   be opened in a viewer, diffed, or handed to a colleague; the as-built
   state would be implicit in an XML file that only HELIOS++ interprets.

So deviations are written into the geometry. What is *not* done is
duplicating the whole model to do it -- see the layering note below.

Layering: only what changed is stored
-------------------------------------
``apply_deviations`` writes an **overlay** (:mod:`partset`): the modified
meshes go in ``<out>/parts/``, and ``layer.json`` names the base
directory. Unmodified elements are not copied; they resolve through to
the as-designed layer. On a real model that is 600 stored meshes instead
of 1918, and the as-designed directory is never touched.

Every stage resolves layers transparently, so an overlay is accepted
anywhere a plain directory is. :func:`partset.materialise` flattens one
into a self-contained directory when something needs that, and
``--full-copy`` skips layering entirely.

Deviation model
---------------
Each element gets, at most:

* **translation** in world axes -- separate XY and Z bounds, because they
  are physically different. A column can be set out 25 mm off its
  gridline; it cannot float 25 mm above its footing.
* **tilt**, a rotation about a horizontal axis -- deviation from plumb for
  a column or wall, from level for a slab. Applied about the element's
  **base**, not its centroid: a column leans from where it is cast in,
  which moves the top while the base stays put. Rotating about the
  centroid would move the base into the slab below.
* **spin**, a rotation about vertical -- setting-out rotation.
* **shape**: independent scale on the element's own thickness / width /
  length axes, from a PCA of its vertices. That is what makes a column
  narrower or fatter without also making it shorter.

Tolerances
----------
``as_built`` defaults follow the order of magnitude of the execution
tolerances in EN 13670 and ACI 117 -- position ~25 mm, plumb ~H/400,
section ~2%. These are what a real structure looks like, and they are
*small*: mostly sub-centimetre at the point cloud level.

``detection_test`` is deliberately larger (up to 0.5 m lateral on a
column, 2 deg of lean, +/-10% section) so deviations are unambiguously
visible in a simulated scan. Use it for evaluating whether a method finds
displaced objects at all; use ``as_built`` for whether it can measure real
construction tolerances. They answer different questions and the preset
name is recorded in the output so results cannot be confused.
"""
from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .ifc_to_ply import write_ply
from .partset import PARTS_SUBDIR, resolve_parts, root_dir, sidecar, write_layer
from .progress import Progress
from .scanning import read_mesh, _MESH_EXT

__all__ = [
    "DeviationRule",
    "RuleSet",
    "AppliedDeviation",
    "AS_BUILT",
    "DETECTION_TEST",
    "RULESETS",
    "element_axes",
    "apply_deviations",
    "write_ground_truth_table",
    "load_ground_truth",
]


# --------------------------------------------------------------------------
# Rules
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class DeviationRule:
    """Bounds for one family of elements. All maxima are half-widths.

    Values are sampled uniformly in ``[-max, +max]`` (or ``[min, max]``
    for scales), independently per axis.
    """

    name: str
    classes: Tuple[str, ...]
    probability: float = 0.3
    max_xy_m: float = 0.025
    max_z_m: float = 0.0
    max_tilt_deg: float = 0.5
    max_spin_deg: float = 0.5
    thickness_scale: Tuple[float, float] = (0.98, 1.02)
    width_scale: Tuple[float, float] = (0.99, 1.01)
    length_scale: Tuple[float, float] = (1.0, 1.0)
    pivot: str = "base"  # "base" | "centroid"


@dataclass(frozen=True)
class RuleSet:
    name: str
    rules: Tuple[DeviationRule, ...]
    note: str = ""

    def for_class(self, ifc_class: str) -> Optional[DeviationRule]:
        for r in self.rules:
            if ifc_class in r.classes:
                return r
        return None


# Execution-tolerance scale. EN 13670 / ACI 117 territory: position of a
# column ~25 mm, plumb about H/400, cross-section a couple of percent.
AS_BUILT = RuleSet(
    name="as_built",
    note=(
        "Realistic construction tolerances (EN 13670 / ACI 117 order of "
        "magnitude). Deviations are mostly sub-centimetre and will be at or "
        "below the noise floor of a simulated Focus scan at range."
    ),
    rules=(
        DeviationRule(
            name="column",
            classes=("IfcColumn",),
            probability=0.35,
            max_xy_m=0.025,
            max_z_m=0.0,  # a column does not move vertically
            max_tilt_deg=0.5,  # ~H/400 over a 3 m storey
            max_spin_deg=1.0,
            thickness_scale=(0.98, 1.02),
            width_scale=(0.98, 1.02),
            pivot="base",  # leans from the base, top swings
        ),
        DeviationRule(
            name="wall",
            classes=("IfcWall", "IfcWallStandardCase"),
            probability=0.3,
            max_xy_m=0.025,
            max_z_m=0.0,
            max_tilt_deg=0.4,
            max_spin_deg=0.3,
            thickness_scale=(0.97, 1.03),
            pivot="base",
        ),
        DeviationRule(
            name="slab",
            classes=("IfcSlab", "IfcRoof"),
            probability=0.3,
            max_xy_m=0.025,
            max_z_m=0.020,  # level deviation is the one that matters
            max_tilt_deg=0.2,
            max_spin_deg=0.1,
            thickness_scale=(0.97, 1.03),
            pivot="centroid",
        ),
        DeviationRule(
            name="beam",
            classes=("IfcBeam",),
            probability=0.3,
            max_xy_m=0.025,
            max_z_m=0.015,
            max_tilt_deg=0.3,
            max_spin_deg=0.3,
            thickness_scale=(0.98, 1.02),
            pivot="centroid",
        ),
    ),
)

# Large enough to be unambiguous in a point cloud. The user-facing bound
# here is the 0.5 m lateral displacement for columns.
DETECTION_TEST = RuleSet(
    name="detection_test",
    note=(
        "Exaggerated deviations for evaluating whether a method detects "
        "displaced/resized objects at all. NOT representative of real "
        "construction tolerances - see the as_built ruleset for those."
    ),
    rules=(
        DeviationRule(
            name="column",
            classes=("IfcColumn",),
            probability=0.35,
            max_xy_m=0.50,
            max_z_m=0.0,
            max_tilt_deg=2.0,
            max_spin_deg=5.0,
            thickness_scale=(0.90, 1.10),
            width_scale=(0.90, 1.10),
            pivot="base",
        ),
        DeviationRule(
            name="wall",
            classes=("IfcWall", "IfcWallStandardCase"),
            probability=0.3,
            max_xy_m=0.20,
            max_z_m=0.0,
            max_tilt_deg=1.5,
            max_spin_deg=1.0,
            thickness_scale=(0.85, 1.15),
            pivot="base",
        ),
        DeviationRule(
            name="slab",
            classes=("IfcSlab", "IfcRoof"),
            probability=0.3,
            max_xy_m=0.10,
            max_z_m=0.08,
            max_tilt_deg=0.5,
            max_spin_deg=0.3,
            thickness_scale=(0.90, 1.10),
            pivot="centroid",
        ),
        DeviationRule(
            name="beam",
            classes=("IfcBeam",),
            probability=0.3,
            max_xy_m=0.15,
            max_z_m=0.05,
            max_tilt_deg=1.0,
            max_spin_deg=1.0,
            thickness_scale=(0.90, 1.10),
            pivot="centroid",
        ),
    ),
)

RULESETS: Dict[str, RuleSet] = {r.name: r for r in (AS_BUILT, DETECTION_TEST)}


# --------------------------------------------------------------------------
# Local axes
# --------------------------------------------------------------------------

def element_axes(verts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Principal axes of an element, ordered thin -> wide -> long.

    A PCA of the vertices, which for the box-like elements that make up a
    structural model recovers the natural thickness/width/length frame.
    "Make this column narrower" then means scaling the two short axes and
    leaving the long one, rather than shrinking the whole element -- which
    is what an axis-aligned scale would do to anything not aligned to the
    project grid.

    Returns ``(axes (3,3) as rows, extents (3,))`` sorted by extent
    ascending, so ``axes[0]`` is the thickness direction.
    """
    c = verts.mean(axis=0)
    x = verts - c
    if len(verts) < 3:
        return np.eye(3), np.ptp(verts, axis=0) if len(verts) else np.zeros(3)
    # SVD of the centred vertices; right singular vectors are the axes.
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    proj = x @ vt.T
    extents = proj.max(axis=0) - proj.min(axis=0)
    order = np.argsort(extents)
    return vt[order], extents[order]


# --------------------------------------------------------------------------
# Applying
# --------------------------------------------------------------------------

@dataclass
class AppliedDeviation:
    """Exactly what was done to one element. This is the ground truth."""

    filename: str
    global_id: str
    ifc_class: str
    rule: str
    modified: bool
    dx: float = 0.0
    dy: float = 0.0
    dz: float = 0.0
    tilt_x_deg: float = 0.0
    tilt_y_deg: float = 0.0
    spin_z_deg: float = 0.0
    scale_thickness: float = 1.0
    scale_width: float = 1.0
    scale_length: float = 1.0
    pivot_x: float = 0.0
    pivot_y: float = 0.0
    pivot_z: float = 0.0
    # Derived, so a comparison script does not have to recompute them.
    translation_mm: float = 0.0
    tilt_deg: float = 0.0
    max_vertex_shift_mm: float = 0.0
    thickness_change_mm: float = 0.0


def _rotation(tilt_x: float, tilt_y: float, spin_z: float) -> np.ndarray:
    rx, ry, rz = map(math.radians, (tilt_x, tilt_y, spin_z))
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _deviate_one(
    verts: np.ndarray, rule: DeviationRule, rng: np.random.Generator
) -> Tuple[np.ndarray, Dict[str, float]]:
    axes, extents = element_axes(verts)
    centroid = verts.mean(axis=0)
    pivot = centroid.copy()
    if rule.pivot == "base":
        pivot[2] = float(verts[:, 2].min())

    s_t = rng.uniform(*rule.thickness_scale)
    s_w = rng.uniform(*rule.width_scale)
    s_l = rng.uniform(*rule.length_scale)
    tilt_x = rng.uniform(-rule.max_tilt_deg, rule.max_tilt_deg)
    tilt_y = rng.uniform(-rule.max_tilt_deg, rule.max_tilt_deg)
    spin_z = rng.uniform(-rule.max_spin_deg, rule.max_spin_deg)
    # Sample the horizontal offset *radially*, not per axis. Drawing dx and
    # dy independently from [-max, +max] puts the corners of a square in
    # play, so the resultant reaches max*sqrt(2): with a 0.5 m bound, 21% of
    # columns came out beyond 0.5 m and the worst was 0.676 m. Position
    # tolerances are specified as a radius, so sample one.
    theta = rng.uniform(0.0, 2.0 * math.pi)
    # sqrt of a uniform gives a uniform *area* density within the disc,
    # rather than piling samples up near the centre.
    r_xy = rule.max_xy_m * math.sqrt(rng.random())
    dx, dy = r_xy * math.cos(theta), r_xy * math.sin(theta)
    dz = rng.uniform(-rule.max_z_m, rule.max_z_m) if rule.max_z_m > 0 else 0.0

    # Shape: scale in the element's own frame, about its centroid, so the
    # section changes without the element sliding.
    local = (verts - centroid) @ axes.T
    local *= np.array([s_t, s_w, s_l])
    shaped = local @ axes + centroid

    # Rigid: rotate about the pivot, then translate.
    R = _rotation(tilt_x, tilt_y, spin_z)
    out = (shaped - pivot) @ R.T + pivot + np.array([dx, dy, dz])

    shift = np.linalg.norm(out - verts, axis=1)
    info = {
        "dx": dx, "dy": dy, "dz": dz,
        "tilt_x_deg": tilt_x, "tilt_y_deg": tilt_y, "spin_z_deg": spin_z,
        "scale_thickness": s_t, "scale_width": s_w, "scale_length": s_l,
        "pivot_x": pivot[0], "pivot_y": pivot[1], "pivot_z": pivot[2],
        "translation_mm": math.sqrt(dx * dx + dy * dy + dz * dz) * 1000.0,
        "tilt_deg": math.sqrt(tilt_x * tilt_x + tilt_y * tilt_y),
        "max_vertex_shift_mm": float(shift.max()) * 1000.0,
        "thickness_change_mm": float(extents[0]) * (s_t - 1.0) * 1000.0,
    }
    return out, info


def apply_deviations(
    parts_dir: str,
    out_dir: str,
    ruleset: RuleSet = AS_BUILT,
    seed: int = 0,
    probability_scale: float = 1.0,
    binary: bool = False,
    overlay: bool = True,
    progress: Optional[bool] = None,
) -> List[AppliedDeviation]:
    """Write an as-built *layer* over ``parts_dir``, plus ``deviations.csv``.

    ``overlay=True`` (default) stores only the meshes it actually changed,
    in ``<out_dir>/parts/``, plus a ``layer.json`` naming the base. The
    ~69% of elements left as designed are not duplicated; they resolve
    through to the base directory. ``overlay=False`` writes every element,
    giving a self-contained directory at the cost of a full second copy.

    Filenames are preserved exactly. That matters: HELIOS++ part ids are
    assigned in sorted filename order, so an as-designed and an as-built
    scene produce **the same id for the same element**, and a detection
    result can be compared across the two without a remapping step.

    Elements with no matching rule are copied unchanged and recorded with
    ``modified=False``, so the table covers every element rather than only
    the interesting ones.
    """
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    mesh_dir = os.path.join(out_dir, PARTS_SUBDIR) if overlay else out_dir
    os.makedirs(mesh_dir, exist_ok=True)

    classes: Dict[str, Dict[str, str]] = {}
    manifest = sidecar(parts_dir, "elements.csv")
    if manifest:
        with open(manifest) as fh:
            for row in csv.DictReader(fh):
                classes[row["filename"]] = row
    else:
        raise ValueError(
            f"{parts_dir}/elements.csv is missing, so IFC classes are unknown "
            f"and class-specific rules cannot be applied. Re-run ifc_to_ply."
        )

    parts = resolve_parts(parts_dir)
    files = sorted(parts)
    applied: List[AppliedDeviation] = []

    with Progress(len(files), "deviating", enabled=progress) as bar:
        for name in files:
            meta = classes.get(name, {})
            ifc_class = meta.get("ifc_class", "")
            rule = ruleset.for_class(ifc_class)
            verts, faces = read_mesh(parts[name])

            do_it = (
                rule is not None
                and len(verts) > 0
                and rng.random() < min(1.0, rule.probability * probability_scale)
            )
            rec = AppliedDeviation(
                filename=name,
                global_id=meta.get("global_id", ""),
                ifc_class=ifc_class,
                rule=rule.name if rule else "",
                modified=bool(do_it),
            )
            if do_it:
                verts, info = _deviate_one(verts, rule, rng)
                for k, v in info.items():
                    setattr(rec, k, float(v))

            if overlay and not do_it:
                # Unchanged elements are not copied; they resolve through
                # layer.json to the base directory.
                applied.append(rec)
                bar.update(1, f"{sum(a.modified for a in applied)} modified")
                continue

            stem = os.path.splitext(name)[0]
            write_ply(
                os.path.join(mesh_dir, stem + ".ply"),
                verts,
                faces,
                binary=binary,
                comments=[
                    f"IfcGlobalId {rec.global_id}",
                    f"IfcClass {ifc_class}",
                    f"IfcName {meta.get('name', '')}",
                    f"deviation_ruleset {ruleset.name}",
                    f"deviated {rec.modified}",
                    f"translation_mm {rec.translation_mm:.3f}",
                    f"tilt_deg {rec.tilt_deg:.4f}",
                ],
            )
            applied.append(rec)
            bar.update(1, f"{sum(a.modified for a in applied)} modified")

    write_layer(
        out_dir,
        base=parts_dir if overlay else None,
        ruleset=ruleset.name,
        seed=seed,
        probability_scale=probability_scale,
        modified=sum(a.modified for a in applied),
        total=len(applied),
    )

    # Carry the identity manifest across so the deviated directory is a
    # drop-in replacement for the original.
    with open(os.path.join(out_dir, "elements.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(
            ["filename", "global_id", "ifc_class", "name", "num_vertices",
             "num_faces", "max_face_degree"]
        )
        for a in applied:
            m = classes.get(a.filename, {})
            wr.writerow([
                os.path.splitext(a.filename)[0] + ".ply",
                a.global_id, a.ifc_class, m.get("name", ""),
                m.get("num_vertices", ""), m.get("num_faces", ""),
                m.get("max_face_degree", ""),
            ])
    for extra in ("origin.json",):
        src = sidecar(parts_dir, extra)
        if src:
            import shutil

            shutil.copy(src, os.path.join(out_dir, extra))

    path = os.path.join(out_dir, "deviations.csv")
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(asdict(applied[0]).keys()))
        wr.writeheader()
        for a in applied:
            wr.writerow(asdict(a))
    with open(os.path.join(out_dir, "deviations.json"), "w") as fh:
        json.dump(
            {
                "ruleset": ruleset.name,
                "note": ruleset.note,
                "seed": seed,
                "probability_scale": probability_scale,
                "source": os.path.abspath(parts_dir),
                "rules": [asdict(r) for r in ruleset.rules],
            },
            fh,
            indent=2,
        )
    return applied


def summarise(applied: Sequence[AppliedDeviation]) -> str:
    mod = [a for a in applied if a.modified]
    lines = [
        f"{len(mod)} of {len(applied)} elements deviated "
        f"({len(mod) / max(len(applied), 1) * 100:.1f}%)"
    ]
    by_rule: Dict[str, List[AppliedDeviation]] = {}
    for a in mod:
        by_rule.setdefault(a.rule, []).append(a)
    for rule, items in sorted(by_rule.items()):
        t = np.array([a.translation_mm for a in items])
        k = np.array([a.tilt_deg for a in items])
        # Section change is signed and symmetric, so its mean is ~0 and
        # says nothing; report the magnitude.
        s = np.abs([a.thickness_change_mm for a in items])
        v = np.array([a.max_vertex_shift_mm for a in items])
        lines.append(
            f"  {rule:<8} n={len(items):<5} "
            f"shift {t.mean():6.1f} mm (max {t.max():6.1f}), "
            f"tilt {k.mean():5.2f} deg (max {k.max():5.2f}), "
            f"|section| {s.mean():5.1f} mm (max {s.max():5.1f}), "
            f"worst vertex move {v.max():7.1f} mm"
        )
    unmatched = {a.ifc_class for a in applied if not a.rule}
    if unmatched:
        lines.append(
            f"  no rule (left as designed): {', '.join(sorted(unmatched)[:6])}"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Ground truth for per-point identification
# --------------------------------------------------------------------------

def write_ground_truth_table(
    scene_dir: str, parts_dir: str, out_path: Optional[str] = None
) -> str:
    """One table joining HELIOS++ part id -> IFC identity -> deviation.

    This is the file a detection benchmark actually needs: every simulated
    point carries ``object_id``, which is the scene part id, and this maps
    that integer to the element's GlobalId, its class, and precisely how
    far it was moved from the design.

    ``scene_dir`` is the generated scene directory (containing
    ``links.csv``), ``parts_dir`` the sceneparts the scene was built from
    (containing ``deviations.csv`` if it is an as-built set).
    """
    links = os.path.join(scene_dir, "links.csv")
    if not os.path.exists(links):
        raise FileNotFoundError(f"{links} not found; write the scene first")

    dev: Dict[str, Dict[str, str]] = {}
    dpath = os.path.join(parts_dir, "deviations.csv")
    if os.path.exists(dpath):
        with open(dpath) as fh:
            for row in csv.DictReader(fh):
                dev[os.path.splitext(row["filename"])[0]] = row

    # Where each element's mesh actually lives, and where its as-designed
    # original lives. Without these the only way back to the geometry is to
    # know which sceneparts directory the scene was built from and to
    # reconstruct the layer stack by hand.
    as_built = resolve_parts(parts_dir)
    root = root_dir(parts_dir)
    as_designed = resolve_parts(root) if root != os.path.abspath(parts_dir) else as_built

    out_path = out_path or os.path.join(scene_dir, "ground_truth.csv")
    extra = [
        "modified", "dx", "dy", "dz", "tilt_x_deg", "tilt_y_deg", "spin_z_deg",
        "scale_thickness", "scale_width", "scale_length",
        "translation_mm", "tilt_deg", "max_vertex_shift_mm",
        "thickness_change_mm", "rule",
        # The point dx/dy/dz is measured at (rotation pivot). Needed to compare a method's
        # displacement at the same point; 0,0,0 on unmodified rows.
        "pivot_x", "pivot_y", "pivot_z",
    ]
    with open(links) as fh, open(out_path, "w", newline="") as out:
        rd = csv.DictReader(fh)
        wr = csv.writer(out)
        wr.writerow(
            ["object_id", "master_id", "file", "global_id", "ifc_class", "name"]
            + extra
            + ["as_built_path", "as_designed_path"]
        )
        for row in rd:
            stem = os.path.splitext(row["file"])[0]
            d = dev.get(stem, {})
            ply = stem + ".ply"
            wr.writerow(
                [row["part_id"], row.get("master_id", row["part_id"]),
                 row["file"], row["global_id"],
                 row["ifc_class"], row["name"]]
                + [d.get(k, "") for k in extra]
                + [as_built.get(ply, ""), as_designed.get(ply, "")]
            )
    return out_path


def load_ground_truth(path: str) -> Dict[int, Dict[str, str]]:
    """Read the table back, keyed by ``object_id`` for point lookup."""
    out: Dict[int, Dict[str, str]] = {}
    with open(path) as fh:
        for row in csv.DictReader(fh):
            out[int(row["object_id"])] = row
    return out


def points_per_object(
    object_ids: np.ndarray, table: Dict[int, Dict[str, str]]
) -> str:
    """Coverage of the *ground truth* by a collected point cloud.

    Objects with zero points cannot be detected by anything, so they must
    be excluded from a benchmark's denominator rather than counted as
    misses. Deviated objects with zero points are worse: the scan contains
    no evidence of a deviation the truth table says is there.
    """
    ids, counts = np.unique(object_ids.astype(np.int64), return_counts=True)
    seen = dict(zip(ids.tolist(), counts.tolist()))
    total = len(table)
    hit = sum(1 for k in table if seen.get(k, 0) > 0)
    mod = [k for k, v in table.items() if str(v.get("modified", "")).lower() == "true"]
    mod_hit = sum(1 for k in mod if seen.get(k, 0) > 0)
    n = np.array([seen.get(k, 0) for k in table]) if table else np.zeros(1)
    return "\n".join(
        [
            f"objects with points : {hit}/{total} "
            f"({hit / max(total, 1) * 100:.1f}%)",
            f"deviated objects hit: {mod_hit}/{len(mod)}"
            + (
                f"  ({len(mod) - mod_hit} deviated objects have no points and "
                f"cannot be scored)"
                if mod_hit < len(mod)
                else ""
            ),
            f"points per object   : median {np.median(n):.0f}, "
            f"min {n.min():.0f}, max {n.max():.0f}",
        ]
    )


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(
        prog="python -m asbuiltbench deviate",
        description="Create an as-built copy of extracted sceneparts.",
    )
    p.add_argument("parts_dir")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--ruleset", choices=sorted(RULESETS), default="as_built")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--probability-scale", type=float, default=1.0,
        help="multiply every rule's probability (2.0 deviates twice as many, "
             "0 deviates none)",
    )
    p.add_argument("--binary", action="store_true")
    p.add_argument("--full-copy", action="store_true",
                   help="write every element instead of only the modified ones "
                        "(self-contained directory, full second copy on disk)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--progress", dest="progress", action="store_true", default=None)
    g.add_argument("-q", "--quiet", dest="progress", action="store_false")
    a = p.parse_args(argv)

    applied = apply_deviations(
        a.parts_dir,
        a.output,
        RULESETS[a.ruleset],
        seed=a.seed,
        probability_scale=a.probability_scale,
        binary=a.binary,
        overlay=not a.full_copy,
        progress=a.progress,
    )
    print(f"ruleset '{a.ruleset}' seed {a.seed}")
    print(RULESETS[a.ruleset].note)
    print(summarise(applied))
    import glob

    stored = len(glob.glob(os.path.join(a.output, "parts", "*.ply"))) or len(
        glob.glob(os.path.join(a.output, "*.ply"))
    )
    print(
        f"wrote {a.output}/ : {stored} mesh files stored "
        f"({'overlay over ' + a.parts_dir if not a.full_copy else 'full copy'}), "
        f"+ layer.json, deviations.csv, deviations.json"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
