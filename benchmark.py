"""Score a detection method against the ground truth this package generates.

The framework produces a labelled scan and an exact record of what was
done to every element. This module turns that into a scorecard, so two
methods -- or two parameter settings of one method -- can be compared on
the same footing.

Method independence
-------------------
Nothing here knows about any particular detector. A method participates
by writing a **detections table** with the columns below; everything else
is derived. Any method that can name an element and say "found / not
found, and here is its pose" can be scored.

Required
    ``element``     identifies the element. Matched against ground truth
                    by IFC GlobalId, then by ``object_id``/``master_id``,
                    then by mesh filename stem -- whichever the method
                    finds easiest to emit.
    ``detected``    1/0, true/false, yes/no.

Optional -- each unlocks a scoring category, and is skipped if absent
    ``dx, dy, dz``          estimated translation from design (m)
    ``rotation_deg``        estimated rotation magnitude
    ``rx_deg, ry_deg, rz_deg``  per-axis rotation, if the method has it
    ``d_thickness_mm``      estimated change in section
    ``confidence``          0..1, used for ranking, not thresholding
    ``n_points``            points the method assigned to the element
    ``points_file``         per-element point cloud, for point-level IoU
    ``runtime_s``           per-element wall time

Scoring
-------
Six categories, each scored 0-100 and reported separately, plus a
weighted overall. Categories with no data are marked ``n/a`` and dropped
from the overall rather than scored as zero -- a method that does not
estimate rotation should not be penalised as though it estimated it
wrongly.

Continuous quantities are scored on a tolerance ramp: full marks at or
below ``tol_pass``, zero at or above ``tol_fail``, linear in between.
Both tolerances are explicit in the output, because a "translation score
of 82" means nothing without them.

What is deliberately *not* rewarded
-----------------------------------
Elements with **no points in the scan** are excluded from the detection
denominator. They carry no evidence, so counting them as missed detections
measures the scan plan, not the method. The count of such elements is
reported separately -- it is a property of the dataset that a reader needs
in order to interpret the rest.
"""
from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "DetectionRecord",
    "CategoryScore",
    "BenchmarkResult",
    "Tolerances",
    "load_detections",
    "load_detections_mapped",
    "COLUMN_ALIASES",
    "benchmark",
    "write_report",
    "class_breakdown",
]


#: Point labels at or above this are context geometry (``scan --context-dir``): partitions,
#: services, clutter. They are not in the ground truth, so never scored; in point IoU a context
#: point claimed by a method is simply "not this element". Same value as scanning.CONTEXT_ID_BASE
#: (repeated: this module is loaded as a standalone file).
CONTEXT_ID_BASE = 1_000_000


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------

@dataclass
class Tolerances:
    """Where full marks stop and zero marks begin, per quantity."""

    translation_pass_m: float = 0.010   # at or below this: full marks
    translation_fail_m: float = 0.250   # at or above this: zero
    rotation_pass_deg: float = 0.10
    rotation_fail_deg: float = 2.00
    thickness_pass_mm: float = 2.0
    thickness_fail_mm: float = 50.0
    # A deviation is "real" (should be flagged) above this.
    deviation_threshold_m: float = 0.020
    iou_pass: float = 0.90              # point labelling: IoU for full marks
    iou_fail: float = 0.10
    # SCOPE. Construction tolerance: an element built further than this from its design position
    # is out of tolerance by definition, and a method is not expected to find it at the design
    # position. Such elements are excluded from every score (reported separately), so a method is
    # optimised for -- and judged on -- elements within tolerance. None = no scope (old behaviour).
    scope_m: Optional[float] = 0.5
    # what "further than scope_m" is measured on: "translation" (the pivot's displacement, the
    # ground truth's dx/dy/dz) or "max_vertex_shift" (the worst vertex, which includes tilt)
    scope_measure: str = "translation"


@dataclass
class DetectionRecord:
    element: str
    detected: bool
    dx: Optional[float] = None
    dy: Optional[float] = None
    dz: Optional[float] = None
    rotation_deg: Optional[float] = None
    d_thickness_mm: Optional[float] = None
    confidence: Optional[float] = None
    n_points: Optional[float] = None
    points_file: Optional[str] = None
    runtime_s: Optional[float] = None
    raw: Dict[str, str] = field(default_factory=dict)


_TRUE = {"1", "true", "yes", "y", "t", "detected", "strong", "weak"}
_FALSE = {"0", "false", "no", "n", "f", "", "none", "no detection",
          "false positive", "not detected"}


def _read_csv(path: str) -> List[Dict[str, str]]:
    """All rows of a CSV file as dicts (the file is closed again)."""
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _as_bool(v: str) -> bool:
    s = str(v).strip().lower()
    if s in _TRUE:
        return True
    if s in _FALSE:
        return False
    try:
        return float(s) != 0.0
    except ValueError:
        return False


def _as_float(v) -> Optional[float]:
    try:
        f = float(v)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


def _abs_or_none(v: Optional[float]) -> Optional[float]:
    # Rotation is scored as a magnitude (truth: sqrt(tilt^2 + spin^2)); a signed angle must not
    # count as an error of twice its size.
    return None if v is None else abs(v)


def load_detections(path: str) -> List[DetectionRecord]:
    """Read a detections table in the documented schema."""
    out: List[DetectionRecord] = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            low = {k.strip().lower(): v for k, v in row.items() if k}
            key = low.get("element") or low.get("global_id") or low.get("object_id")
            if key is None:
                raise ValueError(
                    f"{path}: no 'element' column (nor 'global_id'/'object_id'). "
                    f"Found: {sorted(low)}"
                )
            out.append(
                DetectionRecord(
                    element=str(key).strip(),
                    detected=_as_bool(low.get("detected", "1")),
                    dx=_as_float(low.get("dx")),
                    dy=_as_float(low.get("dy")),
                    dz=_as_float(low.get("dz")),
                    rotation_deg=_abs_or_none(_as_float(low.get("rotation_deg"))),
                    d_thickness_mm=_as_float(low.get("d_thickness_mm")),
                    confidence=_as_float(low.get("confidence")),
                    n_points=_as_float(low.get("n_points")),
                    points_file=(low.get("points_file") or None),
                    runtime_s=_as_float(low.get("runtime_s")),
                    raw=dict(row),
                )
            )
    return out


# A method that already emits a table under different column names does not
# need to be modified: describe the mapping instead. Keys are the schema
# names, values the column titles in the file.
COLUMN_ALIASES: Dict[str, Sequence[str]] = {
    "element": ("element", "global_id", "object_id", "id", "name", "mesh",
                "design_file", "as_designed_file"),
    "detected": ("detected", "found", "present", "decision", "status",
                 "result", "label"),
    "dx": ("dx", "x_shift", "tx", "shift_x", "dx_m"),
    "dy": ("dy", "y_shift", "ty", "shift_y", "dy_m"),
    "dz": ("dz", "z_shift", "tz", "shift_z", "dz_m"),
    "rotation_deg": ("rotation_deg", "angle_rotation", "rotation", "angle",
                     "yaw", "yaw_deg"),
    "d_thickness_mm": ("d_thickness_mm", "thickness_change_mm", "d_section_mm"),
    "confidence": ("confidence", "score", "area_agreement", "probability"),
    "n_points": ("n_points", "num_points", "points", "point_count"),
    "points_file": ("points_file", "output_path", "cloud", "output"),
    "runtime_s": ("runtime_s", "elapsed_s", "time_s", "seconds"),
}


def load_detections_mapped(
    path: str,
    mapping: Optional[Dict[str, str]] = None,
    detected_true: Sequence[str] = (),
    element_from_path: bool = True,
) -> List[DetectionRecord]:
    """Read a table whose columns are named differently from the schema.

    The point of this function is that a method need not be modified to be
    benchmarked. Point it at whatever the method already writes and either
    let it guess (``COLUMN_ALIASES`` covers the obvious spellings) or state
    the mapping explicitly::

        load_detections_mapped(
            "my_output.csv",
            mapping={"element": "MESH", "detected": "STATUS",
                     "dx": "TX", "dy": "TY", "dz": "TZ"},
            detected_true=("FOUND", "PARTIAL"),
        )

    ``detected_true`` lists the values in the detection column that mean
    "found", for methods that report a label rather than a boolean.
    ``element_from_path`` reduces a path in the element column to its
    filename stem, which is usually what identifies the element.
    """
    mapping = {k: v.strip().lower() for k, v in (mapping or {}).items()}
    truthy = {str(v).strip().lower() for v in detected_true}
    out: List[DetectionRecord] = []

    with open(path, newline="") as fh:
        rd = csv.DictReader(fh)
        cols = [c.strip().lower() for c in (rd.fieldnames or [])]

        def column_for(field: str) -> Optional[str]:
            if field in mapping:
                return mapping[field]
            for alias in COLUMN_ALIASES.get(field, ()):
                if alias in cols:
                    return alias
            return None

        picked = {f: column_for(f) for f in COLUMN_ALIASES}
        if not picked.get("element"):
            raise ValueError(
                f"{path}: cannot tell which column identifies the element. "
                f"Columns present: {cols}. Pass mapping={{'element': '<column>'}}."
            )

        for row in rd:
            low = {k.strip().lower(): v for k, v in row.items() if k}
            key = str(low.get(picked["element"], "")).strip()
            if element_from_path and key:
                key = _stem(key)

            det_col = picked.get("detected")
            raw_det = low.get(det_col, "1") if det_col else "1"
            if truthy:
                detected = str(raw_det).strip().lower() in truthy
            else:
                detected = _as_bool(raw_det)

            def num(field: str) -> Optional[float]:
                col = picked.get(field)
                return _as_float(low.get(col)) if col else None

            rot = num("rotation_deg")
            out.append(
                DetectionRecord(
                    element=key,
                    detected=detected,
                    dx=num("dx"), dy=num("dy"), dz=num("dz"),
                    rotation_deg=_abs_or_none(rot),
                    d_thickness_mm=num("d_thickness_mm"),
                    confidence=num("confidence"),
                    n_points=num("n_points"),
                    points_file=(
                        low.get(picked["points_file"]) or None
                        if picked.get("points_file") else None
                    ),
                    runtime_s=num("runtime_s"),
                    raw=dict(row),
                )
            )
    return out


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def _ramp(err: np.ndarray, tol_pass: float, tol_fail: float) -> np.ndarray:
    """1.0 at or below tol_pass, 0.0 at or above tol_fail, linear between."""
    if tol_fail <= tol_pass:
        return (err <= tol_pass).astype(float)
    return np.clip((tol_fail - err) / (tol_fail - tol_pass), 0.0, 1.0)


@dataclass
class CategoryScore:
    name: str
    score: Optional[float]           # 0-100, or None when not applicable
    n: int                           # elements the score is based on
    detail: Dict[str, float] = field(default_factory=dict)
    note: str = ""

    @property
    def applicable(self) -> bool:
        return self.score is not None


@dataclass
class BenchmarkResult:
    categories: List[CategoryScore]
    per_element: List[Dict[str, object]]
    overall: Optional[float]
    meta: Dict[str, object] = field(default_factory=dict)
    # Kept so a category added after scoring (point labelling, see add_point_iou) can be folded
    # into the overall with the same weights and tolerances.
    weights: Optional[Dict[str, float]] = None
    tol: Optional["Tolerances"] = None
    # Decoy (absent) elements and whether each was claimed (see decoys.py). Empty = not measured.
    decoys: List[Dict[str, object]] = field(default_factory=list)

    def summary(self) -> str:
        w = max(len(c.name) for c in self.categories)
        lines = [f"{'category':<{w}}  {'score':>7}  {'n':>6}  detail"]
        for c in self.categories:
            s = f"{c.score:7.1f}" if c.applicable else "    n/a"
            det = ", ".join(f"{k}={v:.4g}" for k, v in list(c.detail.items())[:4])
            if "skill" in c.detail:
                det += f", skill={c.detail['skill']:+.2f}"
            lines.append(f"{c.name:<{w}}  {s}  {c.n:>6}  {det}")
            if c.note.startswith("NO SKILL"):
                lines.append(f"{'':<{w}}  {'':>7}  {'':>6}  ! {c.note}")
        if self.overall is not None:
            lines.append(f"{'OVERALL':<{w}}  {self.overall:7.1f}")
        for k, v in self.meta.items():
            lines.append(f"  {k}: {v}")
        return "\n".join(lines)


#: Extensions ``_stem`` will strip. A whitelist, not ``os.path.splitext``.
_MESH_EXT = (".ply", ".obj", ".stl", ".off", ".xyz", ".pcd", ".las", ".laz",
             ".txt", ".csv")


def _stem(path: str) -> str:
    """Filename without directory or *mesh* extension.

    ``os.path.splitext`` cannot be used here. IFC element names routinely
    contain dots -- "150mm THICK R.C. SLAB" is a real one -- and splitext
    strips from the *last* dot regardless of what follows it, turning
    ``IfcSlab_Floor_150mm_THICK_R.C._SLAB_4000488_0XxAHjrg.ply`` into
    ``IfcSlab_Floor_150mm_THICK_R.C``. Every slab of a given thickness then
    collapses onto one key. Measured on a real run: 1918 detection rows
    became 1331 distinct keys, 111 slabs collided into a single entry, and
    the benchmark reported 1.6% recall for a class the method had actually
    detected 34 times.

    Matching on a whitelist of extensions leaves anything else alone.
    """
    base = os.path.basename(str(path))
    low = base.lower()
    for ext in _MESH_EXT:
        if low.endswith(ext):
            return base[: -len(ext)]
    return base


def _match_key(gt_row: Dict[str, str]) -> List[str]:
    """Every string a method might plausibly use to name this element."""
    keys = []
    for k in ("global_id", "object_id", "master_id"):
        if gt_row.get(k):
            keys.append(str(gt_row[k]).strip())
    f = gt_row.get("file", "")
    if f:
        stem = _stem(f)
        keys.append(stem)
        # Our filenames end in the GlobalId; a method that renamed the file
        # may still carry that suffix.
        if "_" in stem:
            keys.append(stem.rsplit("_", 1)[-1])
    return keys


DEFAULT_WEIGHTS: Dict[str, float] = {
    "detection": 2.0, "point_labelling": 1.0, "translation": 2.0,
    "rotation": 1.0, "dimension": 1.0, "deviation_flagging": 2.0,
}


def _overall(cats: Sequence["CategoryScore"], weights: Dict[str, float]) -> Optional[float]:
    live = [(c, weights.get(c.name, 1.0)) for c in cats if c.applicable]
    return sum(c.score * w for c, w in live) / sum(w for _, w in live) if live else None


def _point_labelling_category(per: Sequence[Dict[str, object]], tol: "Tolerances") -> "CategoryScore":
    ious = [r["point_iou"] for r in per if isinstance(r.get("point_iou"), float)]
    if not ious:
        return CategoryScore("point_labelling", None, 0, {},
                             note="no per-element point files supplied")
    arr = np.asarray(ious)
    s = float(np.mean(_ramp(1.0 - arr, 1.0 - tol.iou_pass, 1.0 - tol.iou_fail)))
    return CategoryScore(
        "point_labelling", 100.0 * s, len(ious),
        {"mean_iou": float(arr.mean()), "median_iou": float(np.median(arr))},
    )


_POSE_COLS = [f"pose_m{r}{c}" for r in range(3) for c in range(4)]


def _pose_of(det: "DetectionRecord"):
    """The detection's full as-built pose (3x4 row-major, design -> as-built), or None."""
    if det is None or not det.raw:
        return None
    low = {str(k).strip().lower(): v for k, v in det.raw.items() if k}
    vals = [_as_float(low.get(c)) for c in _POSE_COLS]
    if any(v is None for v in vals):
        return None
    return vals


def _load_pivots(gt_rows, deviations_csv: Optional[str] = None) -> Dict[str, Tuple[float, float, float]]:
    """Pivot of each DEVIATED element (the point the ground-truth dx/dy/dz is measured at).

    The deviation step rotates each element about a pivot (base or centroid, per class) and
    then translates it, so dx/dy/dz is the displacement OF THAT PIVOT. A method reporting the
    displacement at a different point of the element is off by the rotation's lever arm even
    when its pose is exact. Pivots come from the ground truth's own pivot_x/y/z columns when
    present, otherwise from the as-built layer's deviations.csv (found next to the as-built
    meshes, or given explicitly). Keyed by the mesh file stem.
    """
    piv: Dict[str, Tuple[float, float, float]] = {}
    for r in gt_rows:
        if str(r.get("modified", "")).strip().lower() != "true":
            continue
        xs = [_as_float(r.get(k)) for k in ("pivot_x", "pivot_y", "pivot_z")]
        if None not in xs:
            piv[_stem(r.get("file", ""))] = tuple(xs)
    if not deviations_csv:
        for r in gt_rows:
            ab = r.get("as_built_path") or ""
            if not ab:
                continue
            for cand in (os.path.join(os.path.dirname(ab), "deviations.csv"),
                         os.path.join(os.path.dirname(os.path.dirname(ab)), "deviations.csv")):
                if os.path.exists(cand):
                    deviations_csv = cand
                    break
            if deviations_csv:
                break
    if deviations_csv and os.path.exists(deviations_csv):
        for r in _read_csv(deviations_csv):
            if str(r.get("modified", "")).strip().lower() != "true":
                continue   # undeviated rows carry a dummy (0,0,0) pivot
            xs = [_as_float(r.get(k)) for k in ("pivot_x", "pivot_y", "pivot_z")]
            if None in xs:
                continue
            piv.setdefault(_stem(r.get("filename", "")), tuple(xs))
    return piv


def _truth_shift(row: Dict[str, str], tol: "Tolerances") -> float:
    """How far the element was built from its design position (m), for the scope test."""
    if tol.scope_measure == "max_vertex_shift":
        v = _as_float(row.get("max_vertex_shift_mm"))
        if v is not None:
            return v / 1000.0
    v = _as_float(row.get("translation_mm"))
    if v is not None:
        return v / 1000.0
    dx, dy, dz = (_as_float(row.get(k)) or 0.0 for k in ("dx", "dy", "dz"))
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _load_points_per_object(path: Optional[str]) -> Dict[str, float]:
    """Simulated points per element, keyed by every id the scan step wrote."""
    npts: Dict[str, float] = {}
    if path and os.path.exists(path):
        for r in _read_csv(path):
            for k in ("global_id", "object_id", "master_id"):
                if r.get(k):
                    npts[str(r[k]).strip()] = float(r.get("n_points", 0) or 0)
    return npts


def _load_ambiguous(path: Optional[str]) -> set:
    """File stems and GlobalIds of the elements `asbuiltbench ambiguous` marked ambiguous."""
    out: set = set()
    if path and os.path.exists(path):
        for r in _read_csv(path):
            if str(r.get("ambiguous", "0")).strip().lower() in ("1", "true", "yes"):
                out.add(_stem(r.get("file", "")))
                if r.get("global_id"):
                    out.add(str(r["global_id"]).strip())
    return out


def _element_record(row: Dict[str, str], det: Optional[DetectionRecord], n_points: Optional[float],
                    pivot, ambiguous: set, tol: Tolerances, min_points: int) -> Dict[str, object]:
    """Truth and prediction of one ground-truth element, with its errors and scoring flags."""
    truth_dev = str(row.get("modified", "")).strip().lower() == "true"
    tdx = _as_float(row.get("dx")) or 0.0
    tdy = _as_float(row.get("dy")) or 0.0
    tdz = _as_float(row.get("dz")) or 0.0
    ttilt = _as_float(row.get("tilt_deg")) or 0.0
    tspin = _as_float(row.get("spin_z_deg")) or 0.0
    ttrue_rot = math.sqrt(ttilt * ttilt + tspin * tspin)
    tthick = _as_float(row.get("thickness_change_mm")) or 0.0

    rec: Dict[str, object] = {
        "global_id": row.get("global_id", ""),
        "object_id": row.get("object_id", ""),
        "master_id": row.get("master_id", ""),
        "ifc_class": row.get("ifc_class", ""),
        "file": row.get("file", ""),
        "n_points": n_points if n_points is not None else "",
        "scannable": (n_points is None) or (n_points >= min_points),
        "truth_shift_m": _truth_shift(row, tol),
        "in_scope": True,
        "truth_deviated": truth_dev,
        "truth_dx": tdx, "truth_dy": tdy, "truth_dz": tdz,
        "truth_translation_m": math.sqrt(tdx * tdx + tdy * tdy + tdz * tdz),
        "truth_rotation_deg": ttrue_rot,
        "truth_thickness_mm": tthick,
        "reported": det is not None,
        "detected": bool(det.detected) if det else False,
        "pred_dx": det.dx if det else None,
        "pred_dy": det.dy if det else None,
        "pred_dz": det.dz if det else None,
        "pred_rotation_deg": det.rotation_deg if det else None,
        "pred_thickness_mm": det.d_thickness_mm if det else None,
        "confidence": det.confidence if det else None,
        "runtime_s": det.runtime_s if det else None,
    }
    # Compare at the SAME point as the truth: if the method gave its full pose and the
    # element's deviation pivot is known, evaluate the predicted displacement there.
    rec["pred_ref"] = "method" if det else ""
    pose = _pose_of(det) if (det and det.detected) else None
    if pose is not None and pivot is not None:
        px, py, pz = pivot
        rec["pred_dx"] = pose[0] * px + pose[1] * py + pose[2] * pz + pose[3] - px
        rec["pred_dy"] = pose[4] * px + pose[5] * py + pose[6] * pz + pose[7] - py
        rec["pred_dz"] = pose[8] * px + pose[9] * py + pose[10] * pz + pose[11] - pz
        rec["pred_ref"] = "pivot"
    pdx, pdy, pdz = rec["pred_dx"], rec["pred_dy"], rec["pred_dz"]
    if det and None not in (pdx, pdy, pdz):
        rec["translation_error_m"] = math.sqrt((pdx - tdx) ** 2 + (pdy - tdy) ** 2 + (pdz - tdz) ** 2)
    if det and det.rotation_deg is not None:
        rec["rotation_error_deg"] = abs(det.rotation_deg - ttrue_rot)
    if det and det.d_thickness_mm is not None:
        rec["thickness_error_mm"] = abs(det.d_thickness_mm - tthick)
    rec["in_scope"] = (tol.scope_m is None) or (rec["truth_shift_m"] <= tol.scope_m + 1e-9)
    rec["ambiguous"] = bool(ambiguous) and (_stem(row.get("file", "")) in ambiguous
                                            or str(row.get("global_id", "")).strip() in ambiguous)
    # SCORED = the element can be judged: it received points, is within tolerance, and its
    # surface is not hidden on/inside other elements.
    rec["scored"] = bool(rec["scannable"] and rec["in_scope"] and not rec["ambiguous"])
    return rec


def _decoy_records(decoys_csv: Optional[str], by_key: Dict[str, DetectionRecord],
                   unmatched: set) -> List[Dict[str, object]]:
    """Decoys (design elements that were NOT built) and whether the method claimed each.
    Matched keys are removed from ``unmatched``."""
    out: List[Dict[str, object]] = []
    if not decoys_csv:
        return out
    for row in _read_csv(decoys_csv):
        stem = _stem(row.get("file", ""))
        det = by_key.get(stem) or by_key.get(row.get("global_id", ""))
        unmatched.discard(stem)
        unmatched.discard(row.get("global_id", ""))
        out.append({
            "decoy": stem, "ifc_class": row.get("ifc_class", ""),
            "source_file": row.get("source_file", ""), "offset_m": _as_float(row.get("offset_m")),
            "spin_deg": _as_float(row.get("spin_deg")),
            "reported": det is not None,
            "claimed": bool(det.detected) if det else False,
            "confidence": det.confidence if det else None,
            "decision": (det.raw or {}).get("decision", "") if det else "",
        })
    return out


def _detection_category(per, decoy_recs, unmatched_claimed: int, tol: Tolerances) -> CategoryScore:
    """F1 of the detection decision over the scored elements, with every exclusion explained."""
    # A method that was never run on the decoys has no rows for them. Counting those as "not
    # claimed" would credit it with a perfect false-detection score, so only the decoys the
    # method actually REPORTED are scored; with none reported, decoys are "not run".
    decoys_reported = [d for d in decoy_recs if d["reported"]]
    decoys_claimed = sum(1 for d in decoys_reported if d["claimed"])
    scored = [r for r in per if r["scored"]]
    out_scope = [r for r in per if r["scannable"] and not r["in_scope"] and not r.get("ambiguous")]
    amb = [r for r in per if r.get("ambiguous")]
    tp = sum(1 for r in scored if r["detected"])
    fn = len(scored) - tp
    unscannable_claimed = sum(1 for r in per if not r["scannable"] and r["detected"] and not r.get("ambiguous"))
    # Out-of-scope elements exist, so claiming one is not a false detection; it is not credited
    # either. Decoys are absent, so claiming one is. So is a claim on an element that is not in
    # the ground truth at all (a row the method reported as "not detected" is no claim).
    fp = unscannable_claimed + unmatched_claimed + decoys_claimed
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec_ = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec_ / (prec + rec_) if (prec + rec_) else 0.0
    m = {"precision": prec, "recall": rec_, "f1": f1, "tp": tp, "fp": fp, "fn": fn}
    if decoys_reported:
        m.update({"decoys": len(decoys_reported), "decoys_claimed": decoys_claimed,
                  "false_detection_rate": decoys_claimed / len(decoys_reported)})
    if amb:
        m.update({"ambiguous": len(amb), "ambiguous_claimed": sum(1 for r in amb if r["detected"])})
    if tol.scope_m is not None:
        m.update({"out_of_scope": len(out_scope),
                  "out_of_scope_detected": sum(1 for r in out_scope if r["detected"])})
    note = (f"{sum(1 for r in per if not r['scannable'])} element(s) had no simulated points and "
            f"were excluded from the denominator")
    if tol.scope_m is not None:
        note += f"; {len(out_scope)} moved > {tol.scope_m} m ({tol.scope_measure}) were out of scope (excluded)"
    if amb:
        note += (f"; {len(amb)} ambiguous element(s) (surface on/inside other elements) excluded, "
                 f"{sum(1 for r in amb if r['detected'])} of them claimed (not counted as false)")
    if decoys_reported:
        note += f"; {decoys_claimed}/{len(decoys_reported)} decoys (absent elements) claimed"
        if len(decoys_reported) < len(decoy_recs):
            note += f" ({len(decoy_recs) - len(decoys_reported)} decoys not reported by the method)"
    elif decoy_recs:
        note += "; method was NOT run on the decoys: false detections not measured"
    else:
        note += "; NO decoys: precision cannot be measured (every element exists)"
    return CategoryScore("detection", 100.0 * f1, len(scored), m, note=note)


def _continuous_category(per, name: str, key: str, tol_pass: float, tol_fail: float, unit: str,
                         truth_key: Optional[str] = None) -> CategoryScore:
    """Ramp score of an error quantity over the scored, detected elements, with a null baseline."""
    # Restricted to scored elements, like the detection category: an element the scan never hit
    # gives the method nothing to estimate from, so scoring its pose measures the scan plan.
    vals = [r[key] for r in per if r["scored"] and r["detected"] and isinstance(r.get(key), float)]
    if not vals:
        return CategoryScore(name, None, 0, {}, note="method did not report this quantity")
    e = np.asarray(vals)
    score = 100.0 * float(np.mean(_ramp(e, tol_pass, tol_fail)))
    detail = {
        f"mae_{unit}": float(e.mean()),
        f"rmse_{unit}": float(np.sqrt((e ** 2).mean())),
        f"p95_{unit}": float(np.percentile(e, 95)),
        f"max_{unit}": float(e.max()),
        "tol_pass": tol_pass, "tol_fail": tol_fail,
    }
    note = ""
    # Null baseline: what an estimator with no skill would score, by predicting zero deviation
    # everywhere; its error on each element is the true magnitude. Without it a method can post a
    # respectable score while being worse than saying nothing (measured on a real run: translation
    # 64.6 with mean error 0.120 m against a zero-baseline 0.081 m).
    if truth_key:
        base_vals = [r[truth_key] for r in per
                     if r["scored"] and r["detected"] and isinstance(r.get(key), float)
                     and isinstance(r.get(truth_key), float)]
        if base_vals:
            b = np.abs(np.asarray(base_vals))
            detail[f"baseline_mae_{unit}"] = float(b.mean())
            detail["baseline_score"] = round(100.0 * float(np.mean(_ramp(b, tol_pass, tol_fail))), 1)
            # Skill: fraction of the baseline's error removed. 1 = perfect, 0 = no better than
            # predicting zero, negative = worse.
            skill = 1.0 - (e.mean() / b.mean()) if b.mean() > 0 else 0.0
            detail["skill"] = round(float(skill), 3)
            if skill <= 0:
                note = (f"NO SKILL: predicting zero would give {b.mean():.4g} {unit} error, this "
                        f"method gives {e.mean():.4g} {unit}. The score is not evidence the "
                        f"quantity is being measured.")
    return CategoryScore(name, score, len(e), detail, note=note)


def _pred_shift(r: Dict[str, object]) -> float:
    return math.sqrt((r["pred_dx"] or 0) ** 2 + (r["pred_dy"] or 0) ** 2 + (r["pred_dz"] or 0) ** 2)


def _deviation_flagging_category(per, tol: Tolerances) -> CategoryScore:
    """Did the method identify WHICH elements are out of tolerance? (the QC question; separate
    from pose accuracy: a method can estimate poses well on average and still flag wrong ones)"""
    flagged = [r for r in per if r["scored"] and r["detected"] and isinstance(r.get("translation_error_m"), float)]
    if not flagged:
        return CategoryScore("deviation_flagging", None, 0, {}, note="needs reported translations")
    truth = np.array([r["truth_translation_m"] > tol.deviation_threshold_m for r in flagged])
    pred = np.array([_pred_shift(r) > tol.deviation_threshold_m for r in flagged])
    tp = int((truth & pred).sum())
    fp = int((~truth & pred).sum())
    fn = int((truth & ~pred).sum())
    tn = int((~truth & ~pred).sum())
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r_ = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r_ / (p + r_) if (p + r_) else 0.0
    return CategoryScore("deviation_flagging", 100.0 * f, len(flagged),
                         {"precision": p, "recall": r_, "f1": f, "tp": tp, "fp": fp, "fn": fn,
                          "tn": tn, "threshold_m": tol.deviation_threshold_m})


def _mesh_area(path: str) -> Optional[float]:
    """Total surface area (m2) of a PLY (ascii / binary) or OBJ mesh; None if unreadable.

    Self-contained on purpose: this module is loaded as a standalone file by other tools.
    """
    import struct

    try:
        if path.lower().endswith(".obj"):
            V, F = [], []
            with open(path) as fh:
                for ln in fh:
                    if ln.startswith("v "):
                        V.append([float(x) for x in ln.split()[1:4]])
                    elif ln.startswith("f "):
                        F.append([int(t.split("/")[0]) - 1 for t in ln.split()[1:]])
            V = np.asarray(V, dtype=float)
        else:
            with open(path, "rb") as fh:
                header = []
                while True:
                    line = fh.readline()
                    if not line:
                        return None
                    header.append(line.decode("ascii", "replace").strip())
                    if header[-1] == "end_header":
                        break
                fmt = next((h.split()[1] for h in header if h.startswith("format")), "ascii")
                elems, cur = [], None
                for h in header:
                    t = h.split()
                    if t[:1] == ["element"]:
                        cur = [t[1], int(t[2]), []]
                        elems.append(cur)
                    elif t[:1] == ["property"] and cur is not None:
                        cur[2].append(t[1:])
                np_map = {"double": "f8", "float64": "f8", "float": "f4", "float32": "f4",
                          "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
                          "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
                          "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2"}
                V, F = np.zeros((0, 3)), []
                if fmt == "ascii":
                    toks = fh.read().decode("ascii", "replace").split()
                    i = 0
                    vs: List[List[float]] = []
                    for name, n, props in elems:
                        for _ in range(n):
                            row = []
                            for pr in props:
                                if pr[0] == "list":
                                    k = int(toks[i]); i += 1
                                    row.append([int(x) for x in toks[i:i + k]]); i += k
                                else:
                                    row.append(float(toks[i])); i += 1
                            if name == "vertex":
                                vs.append(row[:3])
                            elif name == "face":
                                F.append(row[0])
                    V = np.asarray(vs, dtype=float)
                else:
                    end = "<" if fmt.startswith("binary_little") else ">"
                    for name, n, props in elems:
                        if all(pr[0] != "list" for pr in props):
                            dt = np.dtype([(pr[-1], end + np_map[pr[0]]) for pr in props])
                            rec = np.frombuffer(fh.read(dt.itemsize * n), dtype=dt, count=n)
                            if name == "vertex":
                                V = np.column_stack([rec["x"], rec["y"], rec["z"]]).astype(float)
                        else:
                            for _ in range(n):
                                row = None
                                for pr in props:
                                    if pr[0] == "list":
                                        cdt, idt = np_map[pr[1]], np_map[pr[2]]
                                        k = int(np.frombuffer(fh.read(np.dtype(cdt).itemsize),
                                                              dtype=end + cdt)[0])
                                        row = np.frombuffer(fh.read(np.dtype(idt).itemsize * k),
                                                            dtype=end + idt).astype(int)
                                    else:
                                        fh.read(np.dtype(np_map[pr[0]]).itemsize)
                                if name == "face" and row is not None:
                                    F.append(list(row))
    except (OSError, ValueError, KeyError, IndexError, struct.error):
        return None
    if not len(V) or not F:
        return None
    area = 0.0
    for f in F:
        if len(f) < 3:
            continue
        P = V[f]
        area += 0.5 * float(np.linalg.norm(np.cross(P[1:-1] - P[0], P[2:] - P[0]).sum(axis=0)))
    return area


def _design_mesh_path(row: Dict[str, str], design_dir: Optional[str]) -> Optional[str]:
    if design_dir:
        stem = _stem(row.get("file", ""))
        for ext in (".ply", ".obj"):
            q = os.path.join(design_dir, stem + ext)
            if os.path.exists(q):
                return q
    for k in ("as_designed_path", "as_built_path"):
        q = str(row.get(k, "") or "").strip()
        if q and os.path.exists(q):
            return q
    return None


def _floor_stats(per, decoy_recs, unmatched_claimed: int, passes) -> Dict[str, float]:
    """Detection recall / precision / F1 over the scored elements that ``passes`` the floor.

    Elements with points but below the floor are left out like out-of-scope ones: not in the
    denominator, and a claim on one is neither credited nor counted false. False detections are
    the main score's (claims on elements with no points, on elements not in the ground truth,
    on decoys), so the floor moves recall only.
    """
    decoys_claimed = sum(1 for d in decoy_recs if d["reported"] and d["claimed"])
    sc = [r for r in per if r["scored"] and passes(r)]
    below = [r for r in per if r["scored"] and not passes(r)]
    tp = sum(1 for r in sc if r["detected"])
    fn = len(sc) - tp
    fp = (sum(1 for r in per if not r["scannable"] and r["detected"] and not r.get("ambiguous"))
          + unmatched_claimed + decoys_claimed)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec_ = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec_ / (prec + rec_) if (prec + rec_) else 0.0
    return {"n": len(sc), "below": len(below), "tp": tp, "fn": fn, "fp": fp,
            "precision": prec, "recall": rec_, "f1": f1}


def benchmark(
    ground_truth_csv: str,
    detections: Sequence[DetectionRecord],
    points_per_object_csv: Optional[str] = None,
    tol: Optional[Tolerances] = None,
    weights: Optional[Dict[str, float]] = None,
    min_points_for_scoring: int = 1,
    deviations_csv: Optional[str] = None,
    decoys_csv: Optional[str] = None,
    ambiguous_csv: Optional[str] = None,
    report_floor: int = 200,
    report_density_floor: Optional[float] = None,
    design_dir: Optional[str] = None,
) -> BenchmarkResult:
    """Score ``detections`` against ``ground_truth_csv``.

    ``points_per_object_csv`` (written by the scan step) supplies how many simulated points each
    element actually received. Elements with fewer than ``min_points_for_scoring`` are excluded
    from the detection denominator: they carry no evidence, so scoring them measures the scan plan
    rather than the method. ``decoys_csv`` lists absent elements (claims on them are false
    detections); ``ambiguous_csv`` lists elements no scan can separate (left out of recall, claims
    on them not counted as false).

    ``report_floor`` changes no score: it adds a second headline, recall / precision / F1 over the
    scored elements with at least that many simulated points (``*_at_floor`` in the detection
    detail and in ``meta``), because elements with a handful of points are not observable by any
    method. ``report_density_floor`` (points per m2 of design surface, opt-in) does the same on
    area-normalised density, since 200 points on a column and on a slab are not equally
    observable; the area is the design mesh's total surface (an upper bound on what is visible),
    read from ``design_dir`` or the ground truth's as_designed_path.
    """
    tol = tol or Tolerances()
    gt_rows = _read_csv(ground_truth_csv)
    if not gt_rows:
        raise ValueError(f"{ground_truth_csv} is empty")
    npts = _load_points_per_object(points_per_object_csv)
    pivots = _load_pivots(gt_rows, deviations_csv)
    ambiguous = _load_ambiguous(ambiguous_csv)

    by_key: Dict[str, DetectionRecord] = {}
    for d in detections:
        by_key.setdefault(d.element, d)

    per: List[Dict[str, object]] = []
    unmatched = set(by_key)
    for row in gt_rows:
        keys = _match_key(row)
        det = next((by_key[k] for k in keys if k in by_key), None)
        unmatched.difference_update(keys)
        n_points = next((npts[k] for k in keys if k in npts), None)
        per.append(_element_record(row, det, n_points, pivots.get(_stem(row.get("file", ""))),
                                   ambiguous, tol, min_points_for_scoring))
        if report_density_floor is not None:
            mp = _design_mesh_path(row, design_dir)
            area = _mesh_area(mp) if mp else None
            per[-1]["design_area_m2"] = round(area, 4) if area else ""
            per[-1]["points_per_m2"] = (round(n_points / area, 3)
                                        if area and n_points is not None else "")
    decoy_recs = _decoy_records(decoys_csv, by_key, unmatched)
    unmatched_claimed = sum(1 for k in unmatched if by_key[k].detected)

    cats = [
        _detection_category(per, decoy_recs, unmatched_claimed, tol),
        # Only applicable once add_point_iou() has filled per-element IoUs; it then recomputes
        # this category and the overall.
        _point_labelling_category(per, tol),
        _continuous_category(per, "translation", "translation_error_m", tol.translation_pass_m,
                             tol.translation_fail_m, "m", truth_key="truth_translation_m"),
        _continuous_category(per, "rotation", "rotation_error_deg", tol.rotation_pass_deg,
                             tol.rotation_fail_deg, "deg", truth_key="truth_rotation_deg"),
        _continuous_category(per, "dimension", "thickness_error_mm", tol.thickness_pass_mm,
                             tol.thickness_fail_mm, "mm", truth_key="truth_thickness_mm"),
        _deviation_flagging_category(per, tol),
    ]
    # Second headline at a stated observability floor (adds outputs, changes no score).
    have_points = bool(npts)
    fl = _floor_stats(per, decoy_recs, unmatched_claimed,
                      lambda r: (not isinstance(r["n_points"], (int, float)))
                      or r["n_points"] >= report_floor)
    floor_detail = {"report_floor_points": report_floor, "n_at_floor": fl["n"],
                    "below_floor": fl["below"], "recall_at_floor": fl["recall"],
                    "precision_at_floor": fl["precision"], "f1_at_floor": fl["f1"]}
    if report_density_floor is not None:
        fd = _floor_stats(per, decoy_recs, unmatched_claimed,
                          lambda r: isinstance(r.get("points_per_m2"), float)
                          and r["points_per_m2"] >= report_density_floor)
        floor_detail.update({"report_density_floor": report_density_floor,
                             "n_at_density_floor": fd["n"],
                             "below_density_floor": fd["below"],
                             "recall_at_density_floor": fd["recall"],
                             "precision_at_density_floor": fd["precision"],
                             "f1_at_density_floor": fd["f1"]})
    if have_points:
        cats[0].detail.update(floor_detail)
    weights = weights or dict(DEFAULT_WEIGHTS)
    det_detail = cats[0].detail
    runtimes = [r["runtime_s"] for r in per if isinstance(r.get("runtime_s"), float)]
    meta = {
        "elements_in_ground_truth": len(per),
        "elements_with_points": cats[0].n,
        "detections_supplied": len(detections),
        "detections_not_in_ground_truth": len(unmatched),
        "truth_deviated_elements": sum(1 for r in per if r["truth_deviated"]),
        "scope_m": tol.scope_m if tol.scope_m is not None else "",
        "out_of_scope_elements": det_detail.get("out_of_scope", 0),
        "decoys": det_detail.get("decoys", 0),
        "decoys_claimed": det_detail.get("decoys_claimed", 0),
        "total_runtime_s": round(float(np.sum(runtimes)), 3) if runtimes else "",
        "recall_all_with_points": det_detail.get("recall"),
        "f1_all_with_points": det_detail.get("f1"),
    }
    if have_points:
        meta.update({
            "report_floor_points": report_floor,
            f"elements_at_floor_{report_floor}": fl["n"],
            f"recall_at_floor_{report_floor}": round(fl["recall"], 4),
            f"f1_at_floor_{report_floor}": round(fl["f1"], 4),
        })
        if report_density_floor is not None:
            d = report_density_floor
            meta.update({
                "report_density_floor_pts_per_m2": d,
                f"elements_at_density_floor_{d:g}": floor_detail["n_at_density_floor"],
                f"recall_at_density_floor_{d:g}": round(floor_detail["recall_at_density_floor"], 4),
                f"f1_at_density_floor_{d:g}": round(floor_detail["f1_at_density_floor"], 4),
            })
    else:
        meta["report_floor_points"] = "n/a (no points-per-object file)"
    return BenchmarkResult(cats, per, _overall(cats, weights), meta, weights=weights, tol=tol,
                           decoys=decoy_recs)


DETECTABILITY_BINS: Sequence[Tuple[int, int]] = (
    (1, 50), (50, 200), (200, 1000), (1000, 5000), (5000, 1 << 62),
)


def detectability_curve(
    result: "BenchmarkResult",
    bins: Sequence[Tuple[int, int]] = DETECTABILITY_BINS,
) -> List[Dict[str, object]]:
    """Recall as a function of how many points the element actually received.

    A simulated scan is not a perfect observation. Occlusion, grazing
    incidence and range make some elements land in the cloud as a handful of
    points on one face -- not enough for any method to fit a surface to. When
    a method declines those, it is *right* to decline, but a plain recall
    figure records each one as a miss and quietly charges the method for the
    scan plan's blind spots.

    This table separates the two. If recall is flat across the bins, missed
    elements are a property of the method. If it climbs steeply with point
    count -- measured on a real run: 5.7% below 50 points rising to 68.8%
    above 5000 -- then the low bins are mostly unobservable geometry and the
    honest headline number comes from re-scoring with ``--min-points`` set
    above the floor (or reading the ``--report-floor`` headline).

    Only scored elements are binned (the detection category's population);
    ``n_excluded`` counts the out-of-scope and ambiguous ones in each bin.

    Reporting the curve rather than hard-coding a threshold is deliberate:
    the right floor depends on the element size and the scan density, so it
    is a judgement the user must make and state, not a constant this module
    can pick for them.
    """
    per = result.per_element
    rows: List[Dict[str, object]] = []
    for lo, hi in bins:
        inbin = [r for r in per
                 if isinstance(r.get("n_points"), (int, float))
                 and lo <= r["n_points"] < hi]
        # Same population as the detection category: out-of-scope and ambiguous elements are
        # excluded from recall there, so they are excluded here too (and counted).
        b = [r for r in inbin if r.get("scored", r["scannable"])]
        if not inbin:
            continue
        det = sum(1 for r in b if r["detected"])
        rows.append({
            "n_points_min": lo,
            "n_points_max": "" if hi >= (1 << 61) else hi,
            "n_elements": len(b),
            "n_detected": det,
            "recall": round(det / len(b), 4) if b else 0.0,
            "n_excluded": len(inbin) - len(b),
        })
    return rows


def class_breakdown(
    result: "BenchmarkResult", tol: Optional[Tolerances] = None
) -> List[Dict[str, object]]:
    """Per-IFC-class scores, one row per class.

    An overall score hides which *kind* of element a method struggles with,
    and that is usually the actionable finding. Measured on a real run:
    columns showed 0.025 m of spurious shift on elements that had not moved,
    beams showed 0.138 m -- a five-fold difference pointing straight at
    elongated elements with ambiguous parallel neighbours. The headline
    translation figure averaged the two into one uninformative number.

    ``noise_on_undeviated_m`` is that diagnostic: the displacement reported
    for elements whose true displacement is exactly zero. It needs no
    tolerance to interpret -- the correct answer is 0, so whatever appears
    is the method's own error floor for that class.
    """
    tol = tol or Tolerances()
    by: Dict[str, List[Dict[str, object]]] = {}
    for r in result.per_element:
        by.setdefault(str(r.get("ifc_class") or "(unknown)"), []).append(r)

    def mean(vals):
        return float(np.mean(vals)) if len(vals) else None

    rows: List[Dict[str, object]] = []
    for cls, items in sorted(by.items()):
        scannable = [r for r in items if r.get("scored", r["scannable"])]
        det = [r for r in scannable if r["detected"]]
        tp = len(det)
        # No per-class precision: false claims (decoys, elements not in the ground truth) are
        # not attributable to a class, so it would always read 1 and the F1 built on it would
        # flatter every class. Recall is the per-class detection figure.
        recall = tp / len(scannable) if scannable else 0.0

        terr = [r["translation_error_m"] for r in det
                if isinstance(r.get("translation_error_m"), float)]
        ttru = [r["truth_translation_m"] for r in det
                if isinstance(r.get("translation_error_m"), float)]
        rerr = [r["rotation_error_deg"] for r in det
                if isinstance(r.get("rotation_error_deg"), float)]
        # The error floor: what it reports for elements that did not move.
        still = [
            math.sqrt((r["pred_dx"] or 0) ** 2 + (r["pred_dy"] or 0) ** 2
                      + (r["pred_dz"] or 0) ** 2)
            for r in det
            if not r["truth_deviated"] and r.get("pred_dx") is not None
        ]

        def skill(err, truth):
            if not err or not truth or np.mean(np.abs(truth)) <= 0:
                return None
            return round(1.0 - float(np.mean(err)) / float(np.mean(np.abs(truth))), 3)

        rows.append({
            "ifc_class": cls,
            "n_elements": len(items),
            "n_with_points": len(scannable),
            "n_deviated": sum(1 for r in items if r["truth_deviated"]),
            "n_detected": tp,
            "recall": round(recall, 4),
            "translation_mae_m": mean(terr),
            "translation_score": round(
                100.0 * float(np.mean(_ramp(np.asarray(terr),
                                            tol.translation_pass_m,
                                            tol.translation_fail_m))), 1
            ) if terr else None,
            "translation_skill": skill(terr, ttru),
            "noise_on_undeviated_m": mean(still),
            "rotation_mae_deg": mean(rerr),
            "mean_truth_shift_m": mean(ttru),
        })
    return rows


# --------------------------------------------------------------------------
# Point-level IoU
# --------------------------------------------------------------------------

def _quantise(xyz, tol_m, origin, dims):
    """Map coordinates onto an integer voxel grid, packed into one int64.

    Set intersection over 25 million points cannot be done with Python sets
    of tuples -- that alone is several gigabytes before any comparison. A
    mixed-radix pack into a single int64 turns the whole problem into a sort
    and a searchsorted, which is both exact (no hashing collisions, unlike
    multiplying by primes) and a few hundred megabytes.

    Points outside the truth cloud's bounding box are returned as -1: they
    cannot correspond to any labelled point, which is the right answer.
    """
    packed = np.empty(len(xyz), dtype=np.int64)
    # Chunked: the intermediate integer grid is the same size as the cloud,
    # and materialising it whole alongside the coordinates is what pushes a
    # 25-million-point survey into swap.
    step = 1 << 21
    for a in range(0, len(xyz), step):
        b = min(a + step, len(xyz))
        q = np.floor((xyz[a:b] - origin) / tol_m + 0.5).astype(np.int64)
        inside = np.all((q >= 0) & (q < dims), axis=1)
        np.multiply(q[:, 0], dims[1], out=q[:, 0])
        np.add(q[:, 0], q[:, 1], out=q[:, 0])
        np.multiply(q[:, 0], dims[2], out=q[:, 0])
        np.add(q[:, 0], q[:, 2], out=q[:, 0])
        packed[a:b] = np.where(inside, q[:, 0], -1)
    return packed


def add_point_iou(
    result: BenchmarkResult,
    merged_cloud: str,
    detections: Sequence[DetectionRecord],
    id_field: str = "object_id",
    tol_m: float = 0.01,
    points_root: Optional[str] = None,
    cloud_ids: str = "master",
) -> BenchmarkResult:
    """Point-level agreement between the method's clouds and the truth labels.

    The simulated cloud labels every point with the element it came from, so
    a method that writes "the points I think belong to element X" can be
    scored directly, without trusting its own pose estimate. Four numbers per
    element, and they answer different questions:

    ``point_recall``    of the points that truly belong to this element, what
                        fraction did the method pick up? Low means it latched
                        onto one face and ignored the rest.
    ``point_precision`` of the points it claimed, what fraction really belong?
                        This is *purity*.
    ``point_ratio``     claimed / true count. Near 1 with low precision is the
                        interesting failure: the method took about the right
                        number of points, but the wrong ones.
    ``point_contamination`` fraction of claimed points that carry a *different*
                        element's label. Distinct from ``1 - precision``, which
                        also counts points matching no label at all. Context
                        points (labels >= ``CONTEXT_ID_BASE``) count here too;
                        ``point_context_share`` is the part of it that is
                        context (partitions, services, clutter).

    ``top_contaminant`` names the element that donated the most wrong points.
    On elongated members surrounded by parallel faces this is usually the
    neighbour whose surface was mistaken for the target, and it turns "the
    pose estimate is noisy" into a specific, fixable association error.

    ``points_root`` resolves relative ``points_file`` entries -- methods
    commonly record a bare filename rather than a path.
    """
    truth_xyz, truth_id = _read_point_cloud(merged_cloud, id_field)
    if truth_xyz is None or truth_id is None:
        return result

    origin = truth_xyz.min(axis=0) - tol_m
    dims = np.maximum(
        np.floor((truth_xyz.max(axis=0) - origin) / tol_m + 0.5).astype(np.int64) + 2,
        1,
    )
    tpack = _quantise(truth_xyz, tol_m, origin, dims)
    # The coordinates are dead once packed, and on a full survey they are the
    # single largest array in the process (600 MB at 25 million points).
    # Holding them through the sort below is what turns a comfortable run
    # into an out-of-memory kill.
    del truth_xyz
    truth_id = np.asarray(truth_id, dtype=np.int64)

    # One occupied voxel may hold several points; collapse to unique voxels so
    # a dense patch does not count more than a sparse one.
    order = np.argsort(tpack, kind="stable")
    tsorted = tpack[order]
    tid_sorted = truth_id[order]
    uniq_mask = np.empty(len(tsorted), dtype=bool)
    uniq_mask[0] = True
    np.not_equal(tsorted[1:], tsorted[:-1], out=uniq_mask[1:])
    tvox = tsorted[uniq_mask]
    tvox_id = tid_sorted[uniq_mask]
    truth_count = dict(zip(*np.unique(tvox_id, return_counts=True)))

    by_elem = {d.element: d for d in detections}
    for rec in result.per_element:
        det = None
        for key in (str(rec.get("global_id", "")), str(rec.get("object_id", "")),
                    _stem(str(rec.get("file", "")))):
            if key in by_elem:
                det = by_elem[key]
                break
        if det is None or not det.points_file:
            continue
        pf = det.points_file
        if not os.path.isabs(pf) and points_root:
            pf = os.path.join(points_root, pf)
        if not os.path.exists(pf):
            continue
        pxyz, _ = _read_point_cloud(pf, None)
        if pxyz is None or not len(pxyz):
            continue

        ppack = np.unique(_quantise(pxyz, tol_m, origin, dims))
        ppack = ppack[ppack >= 0]
        # FIX: the merged cloud's object_id property holds the MASTER id by default (scan
        # --id-field master), while ground_truth.csv's object_id is the scene-local PART id. Those
        # differ as soon as a scene is a scheduled epoch, and then every element was scored
        # against another element's points. Use the id the cloud was written with.
        raw_id = rec.get("master_id") if cloud_ids == "master" else rec.get("object_id")
        if raw_id in (None, ""):
            raw_id = rec.get("object_id")
        try:
            oid = int(raw_id)
        except (TypeError, ValueError):
            oid = -1
        n_true = int(truth_count.get(oid, 0))
        n_pred = int(len(ppack))
        if not n_pred and not n_true:
            continue

        idx = np.searchsorted(tvox, ppack)
        idx = np.clip(idx, 0, len(tvox) - 1)
        hit = tvox[idx] == ppack
        labels = np.where(hit, tvox_id[idx], -1)

        tp = int(np.count_nonzero(labels == oid))
        wrong = labels[(labels != oid) & (labels >= 0)]
        union = n_true + n_pred - tp

        rec["point_iou"] = float(tp / union) if union else 0.0
        rec["point_recall"] = float(tp / n_true) if n_true else None
        rec["point_precision"] = float(tp / n_pred) if n_pred else None
        rec["point_ratio"] = float(n_pred / n_true) if n_true else None
        rec["point_contamination"] = float(len(wrong) / n_pred) if n_pred else None
        rec["point_context_share"] = (float(np.count_nonzero(wrong >= CONTEXT_ID_BASE) / n_pred)
                                      if n_pred else None)
        rec["point_truth_count"] = n_true
        rec["point_pred_count"] = n_pred
        rec["point_tp"] = tp
        rec["point_fp"] = n_pred - tp
        rec["point_fn"] = n_true - tp
        if len(wrong):
            vals, counts = np.unique(wrong, return_counts=True)
            top = int(vals[int(np.argmax(counts))])
            rec["top_contaminant_id"] = top
            rec["top_contaminant_points"] = int(counts.max())
            rec["top_contaminant_is_context"] = top >= CONTEXT_ID_BASE
    # FIX: the point_labelling category (and so the overall) was computed in benchmark(), before
    # any IoU existed, and was never updated -- it always read n/a. Recompute both here.
    tol = result.tol or Tolerances()
    cat = _point_labelling_category(result.per_element, tol)
    result.categories = [cat if c.name == "point_labelling" else c for c in result.categories]
    result.overall = _overall(result.categories, result.weights or DEFAULT_WEIGHTS)
    return result


def _read_point_cloud(path: str, id_field: Optional[str]):
    """Minimal PLY point reader returning ``(xyz, ids)``."""
    import struct

    try:
        fh = open(path, "rb")
    except OSError:
        return None, None
    with fh:
        header, line = [], b""
        while True:
            line = fh.readline()
            if not line:
                return None, None
            header.append(line.decode("ascii", "replace").strip())
            if header[-1] == "end_header":
                break
        fmt = next((h.split()[1] for h in header if h.startswith("format")), "ascii")
        n = int(next(h for h in header if h.startswith("element vertex")).split()[-1])
        props = [h.split()[1:] for h in header if h.startswith("property")]
        names = [p[-1] for p in props]
        # both PLY spellings of each type (HELIOS++ and others write float32 / int32 / uint8 ...)
        np_map = {"double": "f8", "float64": "f8", "float": "f4", "float32": "f4",
                  "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
                  "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
                  "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2"}
        if fmt.startswith("binary"):
            end = "<" if fmt.startswith("binary_little") else ">"
            dt = np.dtype([(p[-1], end + np_map[p[0]]) for p in props])
            # memmap, not read(): a merged survey is routinely 25 million
            # points, and reading the body into a bytes object first costs a
            # gigabyte that is immediately redundant with the array built from
            # it. Mapping the file lets the OS page it and lets us pull out
            # only the three or four columns we need.
            rec = np.memmap(fh, dtype=dt, mode="r",
                            offset=fh.tell(), shape=(n,))
            xyz = np.empty((n, 3), dtype=np.float64)
            for i, c in enumerate("xyz"):
                xyz[:, i] = rec[c]
            ids = (np.asarray(rec[id_field], dtype=np.int64)
                   if id_field in names else None)
            del rec
        else:
            rows = [ln.split() for ln in fh.read().decode().split("\n") if ln.strip()][:n]
            arr = np.array(rows, dtype=np.float64)
            xyz = arr[:, :3]
            ids = (arr[:, names.index(id_field)].astype(np.int64)
                   if id_field in names else None)
    return xyz, ids


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def write_report(
    result: BenchmarkResult,
    out_base: str,
    xlsx: bool = True,
    tol: Optional[Tolerances] = None,
) -> List[str]:
    """Write ``<base>_scores.csv``, ``<base>_by_class.csv``,
    ``<base>_per_element.csv`` and, if openpyxl is available, a multi-sheet
    ``<base>.xlsx``."""
    os.makedirs(os.path.dirname(os.path.abspath(out_base)) or ".", exist_ok=True)
    written = []

    scores_path = out_base + "_scores.csv"
    with open(scores_path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["category", "score_0_100", "n_elements", "detail", "note"])
        for c in result.categories:
            wr.writerow([
                c.name,
                "" if c.score is None else round(c.score, 2),
                c.n,
                "; ".join(f"{k}={v:g}" for k, v in c.detail.items()),
                c.note,
            ])
        wr.writerow([])
        wr.writerow(["OVERALL", "" if result.overall is None
                     else round(result.overall, 2)])
        for k, v in result.meta.items():
            wr.writerow([k, v])
    written.append(scores_path)

    by_class = class_breakdown(result, tol)
    class_path = out_base + "_by_class.csv"
    if by_class:
        with open(class_path, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(by_class[0]))
            wr.writeheader()
            for row in by_class:
                wr.writerow(row)
        written.append(class_path)

    curve = detectability_curve(result)
    curve_path = out_base + "_detectability.csv"
    if curve:
        with open(curve_path, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(curve[0]))
            wr.writeheader()
            for row in curve:
                wr.writerow(row)
        written.append(curve_path)

    if result.decoys:
        with open(out_base + "_decoys.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(result.decoys[0]))
            wr.writeheader()
            wr.writerows(result.decoys)
        written.append(out_base + "_decoys.csv")
    per_path = out_base + "_per_element.csv"
    cols: List[str] = []
    for r in result.per_element:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(per_path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        for r in result.per_element:
            wr.writerow(r)
    written.append(per_path)

    if xlsx:
        try:
            from openpyxl import Workbook
            from openpyxl.styles import Font
        except ImportError:
            return written
        wb = Workbook()
        ws = wb.active
        ws.title = "scores"
        ws.append(["category", "score (0-100)", "n elements", "note"])
        for cell in ws[1]:
            cell.font = Font(bold=True)
        for c in result.categories:
            ws.append([c.name, None if c.score is None else round(c.score, 2),
                       c.n, c.note])
        ws.append([])
        row = ["OVERALL", None if result.overall is None else round(result.overall, 2)]
        ws.append(row)
        ws.cell(ws.max_row, 1).font = Font(bold=True)
        ws.cell(ws.max_row, 2).font = Font(bold=True)
        ws.append([])
        for k, v in result.meta.items():
            ws.append([k, v])
        for col, width in zip("ABCD", (24, 14, 12, 70)):
            ws.column_dimensions[col].width = width

        wd = wb.create_sheet("detail")
        wd.append(["category", "metric", "value"])
        for cell in wd[1]:
            cell.font = Font(bold=True)
        for c in result.categories:
            for k, v in c.detail.items():
                wd.append([c.name, k, v])
        for col, width in zip("ABC", (24, 20, 16)):
            wd.column_dimensions[col].width = width

        if by_class:
            wc = wb.create_sheet("by_class")
            wc.append(list(by_class[0]))
            for cell in wc[1]:
                cell.font = Font(bold=True)
            for row in by_class:
                wc.append(list(row.values()))
            wc.freeze_panes = "B2"
            wc.column_dimensions["A"].width = 26

        if curve:
            wv = wb.create_sheet("detectability")
            wv.append(list(curve[0]))
            for cell in wv[1]:
                cell.font = Font(bold=True)
            for row in curve:
                wv.append(list(row.values()))
            wv.column_dimensions["A"].width = 14

        wp = wb.create_sheet("per_element")
        wp.append(cols)
        for cell in wp[1]:
            cell.font = Font(bold=True)
        for r in result.per_element:
            wp.append([r.get(c, "") for c in cols])
        wp.freeze_panes = "A2"

        path = out_base + ".xlsx"
        wb.save(path)
        written.append(path)
    return written


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(
        prog="python -m asbuiltbench benchmark",
        description="Score a detection method against generated ground truth.",
    )
    p.add_argument("ground_truth", help="ground_truth.csv from the scan step")
    p.add_argument("detections", help="the method's detections table")
    p.add_argument("-o", "--output", default="benchmark",
                   help="output base name (default: ./benchmark)")
    p.add_argument("--map", action="append", default=[], metavar="FIELD=COLUMN",
                   help="map a schema field to a differently-named column, e.g. "
                        "--map element=MESH --map dx=TX; repeatable. Without it, "
                        "common spellings are recognised automatically.")
    p.add_argument("--detected-true", nargs="*", default=None, metavar="VALUE",
                   help="values in the detection column meaning 'found', for "
                        "methods reporting a label rather than 0/1")
    p.add_argument("--points-per-object", default=None,
                   help="<job>_points_per_object.csv, to exclude elements the "
                        "scan never hit from the detection denominator")
    p.add_argument("--merged-cloud", default=None,
                   help="labelled merged cloud, enables point-level IoU")
    p.add_argument("--translation-pass", type=float, default=0.010)
    p.add_argument("--translation-fail", type=float, default=0.250)
    p.add_argument("--rotation-pass", type=float, default=0.10)
    p.add_argument("--rotation-fail", type=float, default=2.0)
    p.add_argument("--deviation-threshold", type=float, default=0.020)
    p.add_argument("--points-root", default=None, metavar="DIR",
                   help="directory that relative points_file entries are "
                        "resolved against. Defaults to the directory holding "
                        "the detections table. Only used with --merged-cloud.")
    p.add_argument("--min-points", type=int, default=1, metavar="N",
                   help="elements receiving fewer than N simulated points are "
                        "excluded from the detection denominator. The default "
                        "of 1 excludes only elements the scan never hit at all. "
                        "Raise it when the detectability table shows recall "
                        "climbing with point count -- that means the low bins "
                        "are unobservable geometry, and counting them as misses "
                        "scores the scan plan rather than the method. Requires "
                        "--points-per-object.")
    p.add_argument("--report-floor", type=int, default=200, metavar="N",
                   help="also report recall / F1 over the scored elements with at least N "
                        "simulated points (default 200), next to the all-with-points headline. "
                        "Changes no score; needs --points-per-object")
    p.add_argument("--report-density-floor", type=float, default=None, metavar="PTS_PER_M2",
                   help="also report recall / F1 at a floor on points per m2 of design "
                        "surface (opt-in; reads the design meshes)")
    p.add_argument("--design-dir", default=None, metavar="DIR",
                   help="as-designed meshes, for the design area behind "
                        "--report-density-floor (default: the ground truth's as_designed_path)")
    p.add_argument("--cloud-ids", choices=["master", "part"], default="master",
                   help="which id the merged cloud's object_id property holds; must "
                        "match the scan step's --id-field (default master)")
    p.add_argument("--decoys", default=None, metavar="CSV",
                   help="decoys.csv from `asbuiltbench decoys`: absent design elements; any the "
                        "method claims is a FALSE detection. Without decoys precision cannot be "
                        "measured (every element in the scene exists).")
    p.add_argument("--ambiguous", default=None, metavar="CSV",
                   help="ambiguous.csv from `asbuiltbench ambiguous`: elements whose surface lies on or "
                        "inside other elements; left out of recall, claims on them not counted as false")
    p.add_argument("--scope", type=float, default=0.5, metavar="M",
                   help="construction tolerance (m): elements built further than this from their "
                        "design position are out of scope and excluded from every score "
                        "(reported separately). 0 disables. Default 0.5")
    p.add_argument("--scope-measure", choices=["translation", "max_vertex_shift"],
                   default="translation",
                   help="what the scope is measured on: the pivot's translation (default) or "
                        "the worst vertex displacement (includes tilt)")
    p.add_argument("--deviations", default=None, metavar="CSV",
                   help="as-built layer's deviations.csv, for the deviation pivots. Found "
                        "automatically next to the as-built meshes when omitted. With it, a "
                        "detection that reports its full pose (pose_m00..pose_m23) is scored "
                        "at the truth's own pivot instead of the method's reference point.")
    p.add_argument("--no-xlsx", action="store_true")
    a = p.parse_args(argv)

    mapping = dict(m.split("=", 1) for m in a.map) if a.map else None
    dets = load_detections_mapped(
        a.detections, mapping, tuple(a.detected_true or ())
    )

    tol = Tolerances(
        translation_pass_m=a.translation_pass,
        translation_fail_m=a.translation_fail,
        rotation_pass_deg=a.rotation_pass,
        rotation_fail_deg=a.rotation_fail,
        deviation_threshold_m=a.deviation_threshold,
        scope_m=(a.scope if a.scope and a.scope > 0 else None),
        scope_measure=a.scope_measure,
    )
    if a.min_points > 1 and not a.points_per_object:
        p.error("--min-points needs --points-per-object to know the counts")
    res = benchmark(a.ground_truth, dets, a.points_per_object, tol,
                    min_points_for_scoring=a.min_points, deviations_csv=a.deviations,
                    decoys_csv=a.decoys, ambiguous_csv=a.ambiguous,
                    report_floor=a.report_floor, report_density_floor=a.report_density_floor,
                    design_dir=a.design_dir)
    if a.merged_cloud:
        root = a.points_root
        if root is None:
            root = os.path.dirname(os.path.abspath(a.detections))
        res = add_point_iou(res, a.merged_cloud, dets, points_root=root,
                            cloud_ids=a.cloud_ids)

    print(f"read {len(dets)} detection rows from {a.detections}")
    print(res.summary())
    dd = {c.name: c for c in res.categories}["detection"].detail
    if "recall_at_floor" in dd:
        print(f"\nheadline recall / F1: all with points {dd['recall']:.3f} / {dd['f1']:.3f} "
              f"(n={dd['tp'] + dd['fn']}); >= {a.report_floor} points "
              f"{dd['recall_at_floor']:.3f} / {dd['f1_at_floor']:.3f} (n={dd['n_at_floor']})")
        if "recall_at_density_floor" in dd:
            print(f"                      >= {a.report_density_floor:g} points/m2 "
                  f"{dd['recall_at_density_floor']:.3f} / {dd['f1_at_density_floor']:.3f} "
                  f"(n={dd['n_at_density_floor']})")
    rows = class_breakdown(res, tol)
    if rows:
        print()
        print(f"{'by IFC class':<26}{'n':>5}{'recall':>7}{'transl':>8}{'skill':>7}"
              f"{'MAE m':>8}{'noise m':>9}")
        for r in rows:
            if not r["n_with_points"]:
                continue
            f_ = lambda v, w, p=2: (f"{v:{w}.{p}f}" if isinstance(v, float) else " " * (w - 1) + "-")
            print(f"{r['ifc_class']:<26}{r['n_with_points']:>5}"
                  f"{r['recall'] * 100:>6.1f}%"
                  f"{f_(r['translation_score'], 8, 1)}{f_(r['translation_skill'], 7)}"
                  f"{f_(r['translation_mae_m'], 8, 3)}"
                  f"{f_(r['noise_on_undeviated_m'], 9, 3)}")
    pl = [r for r in res.per_element if isinstance(r.get("point_iou"), float)]
    if pl:
        print()
        print(f"{'point labelling':<26}{'n':>5}{'IoU':>7}{'recall':>8}"
              f"{'purity':>8}{'ratio':>8}{'contam':>8}")
        groups: Dict[str, list] = {}
        for r in pl:
            groups.setdefault(str(r.get("ifc_class", "")), []).append(r)
        for cls in sorted(groups) + ["ALL"]:
            g = pl if cls == "ALL" else groups[cls]
            m = lambda k: ([r[k] for r in g if isinstance(r.get(k), float)] or [None])
            avg = lambda k: (sum(v for v in m(k)) / len(m(k))
                             if m(k)[0] is not None else float("nan"))
            print(f"{cls:<26}{len(g):>5}{avg('point_iou'):>7.2f}"
                  f"{avg('point_recall'):>8.2f}{avg('point_precision'):>8.2f}"
                  f"{avg('point_ratio'):>8.2f}{avg('point_contamination'):>8.2f}")

    curve = detectability_curve(res)
    if curve:
        print()
        print(f"{'points on element':<20}{'n':>7}{'detected':>10}{'recall':>9}{'excluded':>10}")
        for r in curve:
            rng = f"{r['n_points_min']}-{r['n_points_max'] or '+'}"
            print(f"{rng:<20}{r['n_elements']:>7}{r['n_detected']:>10}"
                  f"{r['recall'] * 100:>8.1f}%{r['n_excluded']:>10}")
        if len(curve) > 1 and curve[-1]["recall"] > 2 * max(
                curve[0]["recall"], 1e-9):
            print("  recall rises steeply with point count: the sparse bins are "
                  "likely\n  unobservable rather than missed. Consider "
                  "re-scoring with --min-points.")

    for f in write_report(res, a.output, xlsx=not a.no_xlsx, tol=tol):
        print("wrote", f)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
