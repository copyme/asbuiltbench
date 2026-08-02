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
]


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
                    rotation_deg=_as_float(low.get("rotation_deg")),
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
                key = os.path.splitext(os.path.basename(key))[0]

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
                    rotation_deg=None if rot is None else abs(rot),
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


def _match_key(gt_row: Dict[str, str]) -> List[str]:
    """Every string a method might plausibly use to name this element."""
    keys = []
    for k in ("global_id", "object_id", "master_id"):
        if gt_row.get(k):
            keys.append(str(gt_row[k]).strip())
    f = gt_row.get("file", "")
    if f:
        stem = os.path.splitext(os.path.basename(f))[0]
        keys.append(stem)
        # Our filenames end in the GlobalId; a method that renamed the file
        # may still carry that suffix.
        if "_" in stem:
            keys.append(stem.rsplit("_", 1)[-1])
    return keys


def benchmark(
    ground_truth_csv: str,
    detections: Sequence[DetectionRecord],
    points_per_object_csv: Optional[str] = None,
    tol: Optional[Tolerances] = None,
    weights: Optional[Dict[str, float]] = None,
    min_points_for_scoring: int = 1,
) -> BenchmarkResult:
    """Score ``detections`` against ``ground_truth_csv``.

    ``points_per_object_csv`` (written by the scan step) supplies how many
    simulated points each element actually received. Elements with fewer
    than ``min_points_for_scoring`` are excluded from the detection
    denominator: they carry no evidence, so scoring them measures the scan
    plan rather than the method.
    """
    tol = tol or Tolerances()
    gt_rows = list(csv.DictReader(open(ground_truth_csv, newline="")))
    if not gt_rows:
        raise ValueError(f"{ground_truth_csv} is empty")

    npts: Dict[str, float] = {}
    if points_per_object_csv and os.path.exists(points_per_object_csv):
        for r in csv.DictReader(open(points_per_object_csv, newline="")):
            for k in ("global_id", "object_id", "master_id"):
                if r.get(k):
                    npts[str(r[k]).strip()] = float(r.get("n_points", 0) or 0)

    # Index detections by every key they might have used.
    by_key: Dict[str, DetectionRecord] = {}
    for d in detections:
        by_key.setdefault(d.element, d)

    per: List[Dict[str, object]] = []
    unmatched = set(by_key)
    for row in gt_rows:
        keys = _match_key(row)
        det = next((by_key[k] for k in keys if k in by_key), None)
        for k in keys:
            unmatched.discard(k)
        n_points = next((npts[k] for k in keys if k in npts), None)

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
            "ifc_class": row.get("ifc_class", ""),
            "file": row.get("file", ""),
            "n_points": n_points if n_points is not None else "",
            "scannable": (n_points is None) or (n_points >= min_points_for_scoring),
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
        if det and None not in (det.dx, det.dy, det.dz):
            rec["translation_error_m"] = math.sqrt(
                (det.dx - tdx) ** 2 + (det.dy - tdy) ** 2 + (det.dz - tdz) ** 2
            )
        if det and det.rotation_deg is not None:
            rec["rotation_error_deg"] = abs(det.rotation_deg - ttrue_rot)
        if det and det.d_thickness_mm is not None:
            rec["thickness_error_mm"] = abs(det.d_thickness_mm - tthick)
        per.append(rec)

    cats: List[CategoryScore] = []

    # 1. Detection ---------------------------------------------------------
    scannable = [r for r in per if r["scannable"]]
    tp = sum(1 for r in scannable if r["detected"])
    fn = len(scannable) - tp
    unscannable_claimed = sum(
        1 for r in per if not r["scannable"] and r["detected"]
    )
    fp = unscannable_claimed + len(unmatched)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec_ = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec_ / (prec + rec_) if (prec + rec_) else 0.0
    cats.append(CategoryScore(
        "detection", 100.0 * f1, len(scannable),
        {"precision": prec, "recall": rec_, "f1": f1,
         "tp": tp, "fp": fp, "fn": fn},
        note=(
            f"{len(per) - len(scannable)} element(s) had no simulated points and "
            f"were excluded from the denominator"
        ),
    ))

    # 2. Point labelling ---------------------------------------------------
    ious = [r["point_iou"] for r in per if isinstance(r.get("point_iou"), float)]
    if ious:
        arr = np.asarray(ious)
        s = float(np.mean(_ramp(1.0 - arr, 1.0 - tol.iou_pass, 1.0 - tol.iou_fail)))
        cats.append(CategoryScore(
            "point_labelling", 100.0 * s, len(ious),
            {"mean_iou": float(arr.mean()), "median_iou": float(np.median(arr))},
        ))
    else:
        cats.append(CategoryScore(
            "point_labelling", None, 0, {},
            note="no per-element point files supplied",
        ))

    # 3-5. Continuous quantities ------------------------------------------
    def continuous(name, key, tp_, tf_, unit, truth_key=None):
        # Restricted to scannable elements, like the detection category:
        # an element the scan never hit gives the method nothing to
        # estimate from, so scoring its pose measures the scan plan.
        vals = [
            r[key] for r in per
            if r["scannable"] and r["detected"] and isinstance(r.get(key), float)
        ]
        if not vals:
            return CategoryScore(name, None, 0, {},
                                 note="method did not report this quantity")
        e = np.asarray(vals)
        score = 100.0 * float(np.mean(_ramp(e, tp_, tf_)))
        detail = {
            f"mae_{unit}": float(e.mean()),
            f"rmse_{unit}": float(np.sqrt((e ** 2).mean())),
            f"p95_{unit}": float(np.percentile(e, 95)),
            f"max_{unit}": float(e.max()),
            "tol_pass": tp_, "tol_fail": tf_,
        }
        note = ""

        # Null baseline: what an estimator with no skill would score, by
        # predicting zero deviation everywhere. Its error on each element is
        # simply the true magnitude. Without this a method can post a
        # respectable-looking score while being *worse than saying nothing* --
        # measured on a real run, translation scored 64.6 with a mean error of
        # 0.120 m against a zero-baseline error of 0.081 m. The score alone
        # hid that completely.
        if truth_key:
            base_vals = [
                r[truth_key] for r in per
                if r["scannable"] and r["detected"]
                and isinstance(r.get(key), float)
                and isinstance(r.get(truth_key), float)
            ]
            if base_vals:
                b = np.abs(np.asarray(base_vals))
                base_score = 100.0 * float(np.mean(_ramp(b, tp_, tf_)))
                detail[f"baseline_mae_{unit}"] = float(b.mean())
                detail["baseline_score"] = round(base_score, 1)
                # Skill: fraction of the baseline's error removed. 1 = perfect,
                # 0 = no better than predicting zero, negative = worse.
                skill = 1.0 - (e.mean() / b.mean()) if b.mean() > 0 else 0.0
                detail["skill"] = round(float(skill), 3)
                if skill <= 0:
                    note = (
                        f"NO SKILL: predicting zero would give "
                        f"{b.mean():.4g} {unit} error, this method gives "
                        f"{e.mean():.4g} {unit}. The score is not evidence "
                        f"the quantity is being measured."
                    )
        return CategoryScore(name, score, len(e), detail, note=note)

    cats.append(continuous("translation", "translation_error_m",
                           tol.translation_pass_m, tol.translation_fail_m, "m",
                           truth_key="truth_translation_m"))
    cats.append(continuous("rotation", "rotation_error_deg",
                           tol.rotation_pass_deg, tol.rotation_fail_deg, "deg",
                           truth_key="truth_rotation_deg"))
    cats.append(continuous("dimension", "thickness_error_mm",
                           tol.thickness_pass_mm, tol.thickness_fail_mm, "mm",
                           truth_key="truth_thickness_mm"))

    # 6. Deviation flagging ------------------------------------------------
    # Did the method identify *which* elements are out of tolerance? This is
    # the QC question, and it is separate from pose accuracy: a method can
    # estimate poses well on average yet still flag the wrong elements.
    flagged = [
        r for r in per
        if r["scannable"] and r["detected"]
        and isinstance(r.get("translation_error_m"), float)
    ]
    if flagged:
        truth = np.array([
            r["truth_translation_m"] > tol.deviation_threshold_m for r in flagged
        ])
        pred = np.array([
            math.sqrt((r["pred_dx"] or 0) ** 2 + (r["pred_dy"] or 0) ** 2
                      + (r["pred_dz"] or 0) ** 2) > tol.deviation_threshold_m
            for r in flagged
        ])
        tp2 = int((truth & pred).sum())
        fp2 = int((~truth & pred).sum())
        fn2 = int((truth & ~pred).sum())
        tn2 = int((~truth & ~pred).sum())
        p2 = tp2 / (tp2 + fp2) if (tp2 + fp2) else 0.0
        r2 = tp2 / (tp2 + fn2) if (tp2 + fn2) else 0.0
        f2 = 2 * p2 * r2 / (p2 + r2) if (p2 + r2) else 0.0
        cats.append(CategoryScore(
            "deviation_flagging", 100.0 * f2, len(flagged),
            {"precision": p2, "recall": r2, "f1": f2,
             "tp": tp2, "fp": fp2, "fn": fn2, "tn": tn2,
             "threshold_m": tol.deviation_threshold_m},
        ))
    else:
        cats.append(CategoryScore("deviation_flagging", None, 0, {},
                                  note="needs reported translations"))

    weights = weights or {
        "detection": 2.0, "point_labelling": 1.0, "translation": 2.0,
        "rotation": 1.0, "dimension": 1.0, "deviation_flagging": 2.0,
    }
    live = [(c, weights.get(c.name, 1.0)) for c in cats if c.applicable]
    overall = (
        sum(c.score * w for c, w in live) / sum(w for _, w in live) if live else None
    )

    runtimes = [r["runtime_s"] for r in per if isinstance(r.get("runtime_s"), float)]
    meta = {
        "elements_in_ground_truth": len(per),
        "elements_with_points": len(scannable),
        "detections_supplied": len(detections),
        "detections_not_in_ground_truth": len(unmatched),
        "truth_deviated_elements": sum(1 for r in per if r["truth_deviated"]),
        "total_runtime_s": round(float(np.sum(runtimes)), 3) if runtimes else "",
    }
    return BenchmarkResult(cats, per, overall, meta)


# --------------------------------------------------------------------------
# Point-level IoU
# --------------------------------------------------------------------------

def add_point_iou(
    result: BenchmarkResult,
    merged_cloud: str,
    detections: Sequence[DetectionRecord],
    id_field: str = "object_id",
    tol_m: float = 0.01,
) -> BenchmarkResult:
    """Per-element IoU between the method's assigned points and the truth.

    The simulated cloud already labels every point with the element it came
    from, so a method that outputs "the points I think belong to element X"
    can be scored directly: intersection over union of the two point sets,
    matched by coordinate.
    """
    from .scanning import _read_ply  # local import: optional path

    truth_xyz, truth_id = _read_point_cloud(merged_cloud, id_field)
    if truth_xyz is None:
        return result
    # Round to a tolerance grid so float noise does not break set matching.
    q = np.round(truth_xyz / tol_m).astype(np.int64)
    truth_keys: Dict[int, set] = {}
    for k, oid in zip(map(tuple, q), truth_id):
        truth_keys.setdefault(int(oid), set()).add(k)

    by_elem = {d.element: d for d in detections}
    for rec in result.per_element:
        det = None
        for key in (str(rec.get("global_id", "")), str(rec.get("object_id", "")),
                    os.path.splitext(os.path.basename(str(rec.get("file", ""))))[0]):
            if key in by_elem:
                det = by_elem[key]
                break
        if det is None or not det.points_file or not os.path.exists(det.points_file):
            continue
        pxyz, _ = _read_point_cloud(det.points_file, None)
        if pxyz is None or not len(pxyz):
            continue
        pk = set(map(tuple, np.round(pxyz / tol_m).astype(np.int64)))
        tk = truth_keys.get(int(rec.get("object_id") or -1), set())
        if not tk and not pk:
            continue
        inter = len(pk & tk)
        union = len(pk | tk)
        rec["point_iou"] = float(inter / union) if union else 0.0
        rec["point_tp"] = inter
        rec["point_fp"] = len(pk - tk)
        rec["point_fn"] = len(tk - pk)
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
        np_map = {"double": "<f8", "float": "<f4", "uchar": "u1", "char": "i1",
                  "int": "<i4", "uint": "<u4", "short": "<i2", "ushort": "<u2"}
        if fmt.startswith("binary_little"):
            dt = np.dtype([(p[-1], np_map[p[0]]) for p in props])
            rec = np.frombuffer(fh.read(n * dt.itemsize), dtype=dt)
            xyz = np.column_stack([rec["x"], rec["y"], rec["z"]]).astype(np.float64)
            ids = rec[id_field].astype(np.int64) if id_field in names else None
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

def write_report(result: BenchmarkResult, out_base: str, xlsx: bool = True) -> List[str]:
    """Write ``<base>_scores.csv``, ``<base>_per_element.csv`` and, if
    openpyxl is available, a multi-sheet ``<base>.xlsx``."""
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
    )
    res = benchmark(a.ground_truth, dets, a.points_per_object, tol)
    if a.merged_cloud:
        res = add_point_iou(res, a.merged_cloud, dets)
        res = benchmark(a.ground_truth, dets, a.points_per_object, tol)

    print(f"read {len(dets)} detection rows from {a.detections}")
    print(res.summary())
    for f in write_report(res, a.output, xlsx=not a.no_xlsx):
        print("wrote", f)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
