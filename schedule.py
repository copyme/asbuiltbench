"""Construction schedule: what exists at a given point in time.

Progress monitoring is the other half of this framework's purpose. A
detector evaluated on a finished building is not being asked the question
that matters on site, which is "does what has been built match what should
have been built *by now*". That needs a schedule and a way to scan an
incomplete structure.

Two sources of schedule
-----------------------
**From the IFC**, if it carries one. IFC models a schedule as
``IfcWorkSchedule`` -> ``IfcTask`` (with ``IfcTaskTime`` for dates),
linked to products through ``IfcRelAssignsToProduct`` and sequenced by
``IfcRelSequence``. Most models in the wild have none of this, so it is
tried first and falls back quietly.

**From a project schedule table** (``--table``): a CSV or Excel export of the
contractor's programme, one row per task with the GlobalIds it builds (one
id, or several separated by commas -- an assembly) and its dates. This is
what real projects have; the Postiaukio precast schedule (sheet "Task
Instances": ``Assembly_GUID`` / ``Parts_GUID``, ``Planned Start Time``,
``Actual Finish Time``) is the reference case. Its tasks install whole precast
assemblies, so export the IFC with ``ifc-to-ply --group-by assembly`` and use
``--guid-col Assembly_GUID`` (the default). Calendar dates become days since ``day0`` (the
earliest start, or ``--day0``), stored in ``schedule.json`` so epochs can
be asked for by date.

**Inferred from geometry**, otherwise. Structures are built bottom-up and
support-first, and both facts are recoverable from the meshes:

* elements cluster by base height into storeys;
* within a storey, verticals (columns, walls) precede the horizontals
  (beams, slabs) that bear on them;
* and the actual **support relation** is geometric -- element B is
  supported by A when A's top meets B's underside and their footprints
  overlap. That is what puts a specific column before the specific slab
  it carries, rather than relying on class order alone.

The result is a directed acyclic graph, topologically sorted, with
durations assigned per class.

No partial construction
-----------------------
An element is either present in an epoch or absent. Modelling a
half-poured slab means splitting geometry along a plausible pour line,
which is a modelling problem in its own right and would produce
ground truth nobody could verify. Deliberately out of scope: an element
appears, whole, when its task finishes.

Object ids stay stable
----------------------
This matters more than it looks. Scene part ids are assigned by sorted
filename, so dropping elements from an epoch would renumber everything
after them and silently invalidate any comparison across epochs. Each
epoch therefore carries a ``links.csv`` with both the sequential
``part_id`` HELIOS++ will report *and* the ``master_id`` from the complete
element list, plus the GlobalId. Compare across epochs on ``global_id`` or
``master_id``, never on ``part_id``.
"""
from __future__ import annotations

import csv
import json
import math
import os
import shutil
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .partset import resolve_parts, sidecar, write_layer

_MESH_EXT = (".ply", ".obj", ".stl", ".off")
from .progress import Progress
from .scanning import read_mesh, _MESH_EXT

__all__ = [
    "TRADE_ORDER",
    "CLASS_DURATION_DAYS",
    "ScheduleEntry",
    "Schedule",
    "read_ifc_schedule",
    "read_table_schedule",
    "apply_dates",
    "rule_matches",
    "epoch_tags",
    "parse_day",
    "infer_schedule",
    "load_schedule",
    "write_schedule",
    "elements_at",
    "write_epoch",
]

# Order of work within one storey. Lower goes first. Verticals before the
# horizontals they carry; non-structural last.
TRADE_ORDER: Dict[str, int] = {
    "IfcFooting": 0,
    "IfcPile": 0,
    "IfcColumn": 1,
    "IfcWall": 2,
    "IfcWallStandardCase": 2,
    "IfcBeam": 3,
    "IfcSlab": 4,
    "IfcRoof": 5,
    "IfcStair": 6,
    "IfcStairFlight": 6,
    "IfcRamp": 6,
    "IfcRailing": 7,
    "IfcCurtainWall": 7,
    "IfcWindow": 8,
    "IfcDoor": 8,
    "IfcBuildingElementProxy": 9,
}
_DEFAULT_TRADE = 9

# Crude per-element durations. Real planning would use quantities and
# crew productivity; this only has to produce a plausible ordering in
# time, and the ordering is what the epochs depend on.
CLASS_DURATION_DAYS: Dict[str, float] = {
    "IfcFooting": 2.0,
    "IfcPile": 1.0,
    "IfcColumn": 1.0,
    "IfcWall": 1.0,
    "IfcWallStandardCase": 1.0,
    "IfcBeam": 0.5,
    "IfcSlab": 3.0,
    "IfcRoof": 3.0,
    "IfcStair": 2.0,
}
_DEFAULT_DURATION = 1.0


@dataclass
class ScheduleEntry:
    filename: str
    global_id: str
    ifc_class: str
    name: str
    master_id: int
    level: int
    base_z: float
    top_z: float
    trade: int
    start_day: float
    finish_day: float
    duration_days: float
    supports: str = ""  # ';'-joined filenames this element bears on
    source: str = "inferred"
    part_classes: str = ""  # ';'-joined IFC classes of an assembly's parts (ifc-to-ply --group-by assembly)

    @property
    def class_key(self) -> str:
        """The class to report under: an assembly is named by what it is made of."""
        pcs = [c for c in self.part_classes.split(";") if c]
        return f"{self.ifc_class}({'+'.join(pcs)})" if pcs else (self.ifc_class or "?")


@dataclass
class Schedule:
    entries: List[ScheduleEntry]
    source: str = "inferred"
    note: str = ""
    day0: str = ""  # ISO date of day 0 when the dates came from a calendar (table / IFC)
    # what happened to the elements the external schedule does not list, per class key:
    # rows {"class", "policy", "rule", "n"} (see apply_dates)
    unscheduled_report: List[Dict[str, object]] = field(default_factory=list)

    @property
    def duration_days(self) -> float:
        return max((e.finish_day for e in self.entries if math.isfinite(e.finish_day)), default=0.0)

    def by_filename(self) -> Dict[str, ScheduleEntry]:
        return {e.filename: e for e in self.entries}

    def summary(self) -> str:
        lines = [
            f"schedule ({self.source}): {len(self.entries)} elements over "
            f"{self.duration_days:.0f} days"
        ]
        levels: Dict[int, List[ScheduleEntry]] = {}
        for e in self.entries:
            levels.setdefault(e.level, []).append(e)
        for lv in sorted(levels):
            items = levels[lv]
            s = min(x.start_day for x in items)
            f = max(x.finish_day for x in items)
            classes = sorted({x.ifc_class for x in items})
            lines.append(
                f"  level {lv:>2} (z~{np.median([x.base_z for x in items]):6.1f} m): "
                f"{len(items):>4} elements, days {s:6.0f}-{f:6.0f}  "
                f"{', '.join(c.replace('Ifc', '') for c in classes[:5])}"
            )
        return "\n".join(lines)


# --------------------------------------------------------------------------
# From the IFC
# --------------------------------------------------------------------------

def read_ifc_schedule(ifc_path: str) -> Optional[Dict[str, Tuple[float, float]]]:
    """Task start/finish per IFC GlobalId, or ``None`` if the model has none.

    Returns days relative to the earliest task start, so the result is
    directly comparable with an inferred schedule.
    """
    try:
        import ifcopenshell
        import ifcopenshell.util.date as ifcdate
    except Exception:
        return None

    model = ifcopenshell.open(ifc_path)
    tasks = model.by_type("IfcTask")
    if not tasks:
        return None

    out: Dict[str, Tuple[float, float]] = {}
    stamps: List[float] = []
    for task in tasks:
        t = getattr(task, "TaskTime", None)
        if t is None:
            continue
        try:
            start = ifcdate.ifc2datetime(t.ScheduleStart) if t.ScheduleStart else None
            finish = ifcdate.ifc2datetime(t.ScheduleFinish) if t.ScheduleFinish else None
        except Exception:
            continue
        if start is None or finish is None:
            continue
        products = []
        for rel in getattr(task, "HasAssignments", []) or []:
            if rel.is_a("IfcRelAssignsToProduct"):
                products.append(rel.RelatingProduct)
        for rel in model.get_inverse(task):
            if rel.is_a("IfcRelAssignsToProduct") and rel.RelatingProduct is not None:
                products.append(rel.RelatingProduct)
            elif rel.is_a("IfcRelAssignsToProcess"):
                products.extend(rel.RelatedObjects or [])
        for p in products:
            gid = getattr(p, "GlobalId", None)
            if gid:
                s, f = start.timestamp() / 86400.0, finish.timestamp() / 86400.0
                out[gid] = (s, f)
                stamps += [s, f]
    if not out:
        return None
    zero = min(stamps)
    return {k: (s - zero, f - zero) for k, (s, f) in out.items()}


# --------------------------------------------------------------------------
# From a project schedule table (CSV / Excel)
# --------------------------------------------------------------------------

def _read_table(path: str, sheet: Optional[str]):
    import pandas as pd
    if path.lower().endswith((".xlsx", ".xlsm", ".xls")):
        return pd.read_excel(path, sheet_name=sheet or 0)
    return pd.read_csv(path)


def read_table_schedule(
    path: str,
    guid_col: str = "Assembly_GUID",
    finish_col: str = "Actual Finish Time",
    start_col: Optional[str] = "Planned Start Time",
    sheet: Optional[str] = "Task Instances",
    day0: Optional[str] = None,
) -> Tuple[Dict[str, Tuple[float, float]], str]:
    """Start/finish day per GlobalId from a schedule table, and the ISO date of day 0.

    ``guid_col`` may hold several ids per row (comma or semicolon separated):
    every id of the row gets the row's dates. Dates may be calendar dates
    (converted to days since ``day0``; default the earliest start) or plain
    numbers (already days; ``day0`` is then empty). A row without a finish
    date is skipped (not built in this programme). An id listed in several
    rows keeps its LATEST finish: it is complete only when its last task is.
    ``start_col`` missing or empty -> start = finish.
    """
    import pandas as pd

    df = _read_table(path, sheet if path.lower().endswith((".xlsx", ".xlsm", ".xls")) else None)
    for c in [guid_col, finish_col] + ([start_col] if start_col else []):
        if c not in df.columns:
            raise ValueError(f"{path}: no column {c!r}; columns are {list(df.columns)}")
    numeric = pd.api.types.is_numeric_dtype(df[finish_col])
    conv = (lambda col: pd.to_numeric(df[col], errors="coerce")) if numeric else \
        (lambda col: pd.to_datetime(df[col], errors="coerce"))
    fin = conv(finish_col)
    sta = conv(start_col) if start_col and start_col in df.columns else fin
    sta = sta.where(sta.notna(), fin)
    ok = fin.notna()
    if not ok.any():
        raise ValueError(f"{path}: no parsable date in {finish_col!r}")
    if numeric:
        day0_iso = ""
        to_day = lambda v: float(v)
    else:
        z = pd.Timestamp(day0) if day0 else min(sta[ok].min(), fin[ok].min())
        day0_iso = z.isoformat()
        to_day = lambda v: (v - z).total_seconds() / 86400.0
    out: Dict[str, Tuple[float, float]] = {}
    for g, s_, f_ in zip(df[guid_col][ok], sta[ok], fin[ok]):
        if not isinstance(g, str):
            continue
        sd, fd = to_day(s_), to_day(f_)
        for gid in g.replace(";", ",").split(","):
            gid = gid.strip().strip("[]'\" ")
            if not gid:
                continue
            if gid not in out or fd > out[gid][1]:
                out[gid] = (min(sd, fd), fd)
    return out, day0_iso


_POLICIES = ("inferred", "never", "always")


def rule_matches(e: "ScheduleEntry", pattern: str) -> bool:
    """A per-class rule pattern: ``IfcFooting`` matches the element's own class or, for an
    assembly, any of its part classes; ``name:SOKKELI*`` matches the element name (glob,
    case-insensitive)."""
    import fnmatch

    if pattern.lower().startswith("name:"):
        return fnmatch.fnmatch((e.name or "").lower(), pattern[5:].lower())
    return pattern == e.ifc_class or pattern in [c for c in e.part_classes.split(";") if c]


def apply_dates(sched: Schedule, dates: Dict[str, Tuple[float, float]], source: str,
                unscheduled: str = "inferred",
                class_rules: Sequence[Tuple[str, str]] = ()) -> None:
    """Overwrite entries' dates with external ones (IFC tasks, schedule table), by GlobalId.

    ``unscheduled`` decides elements the external schedule does not list:
      * ``inferred`` -- keep the geometric estimate (its day scale is NOT the calendar's:
        only sensible when nearly everything is listed);
      * ``never``    -- never built (absent from every epoch: finish = +inf);
      * ``always``   -- already there at day 0 (e.g. existing structure, or substructure that
        stands before erection starts: piles, footings, plinths).

    ``class_rules`` are ``(pattern, policy)`` pairs tried in order before the global policy (see
    :func:`rule_matches`), e.g. ``[("IfcFooting", "always"), ("IfcPile", "always")]``. What each
    class got is recorded in ``sched.unscheduled_report``.
    """
    for pol in [unscheduled] + [r[1] for r in class_rules]:
        if pol not in _POLICIES:
            raise ValueError(f"unscheduled must be inferred|never|always, got {pol!r}")
    hit = 0
    tally: Dict[Tuple[str, str, str], int] = {}
    for e in sched.entries:
        if e.global_id in dates:
            e.start_day, e.finish_day = dates[e.global_id]
            e.duration_days = e.finish_day - e.start_day
            e.source = source
            hit += 1
            continue
        rule = next((r for r in class_rules if rule_matches(e, r[0])), None)
        policy = rule[1] if rule else unscheduled
        if policy == "never":
            e.start_day = e.finish_day = math.inf
            e.duration_days = 0.0
            e.source = "unscheduled"
        elif policy == "always":
            e.start_day = e.finish_day = e.duration_days = 0.0
            e.source = "unscheduled"
        key = (e.class_key, policy, rule[0] if rule else "(global)")
        tally[key] = tally.get(key, 0) + 1
    sched.unscheduled_report = [
        {"class": c, "policy": p, "rule": r, "n": k}
        for (c, p, r), k in sorted(tally.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    n = len(sched.entries)
    pol_txt = unscheduled + "".join(f", {pat}->{pol}" for pat, pol in class_rules)
    sched.source = source if hit == n else f"{source}+{unscheduled}"
    sched.note = f"{hit}/{n} elements dated by {source}; the other {n - hit}: {pol_txt}"
    unknown = len(set(dates) - {e.global_id for e in sched.entries})
    if unknown:
        sched.note += f"; {unknown} scheduled ids match no part"


def parse_day(value: str, day0: str = "") -> float:
    """An epoch given as a day number ("120") or, when the schedule has a calendar day 0,
    as a date ("2023-09-01")."""
    try:
        return float(value)
    except ValueError:
        pass
    if not day0:
        raise ValueError(f"epoch {value!r} is a date, but this schedule has no calendar day 0")
    import pandas as pd
    return (pd.Timestamp(value) - pd.Timestamp(day0)).total_seconds() / 86400.0


# --------------------------------------------------------------------------
# Inference from geometry
# --------------------------------------------------------------------------

def _levels_from_bases(bases: np.ndarray, tol: float = 1.5) -> np.ndarray:
    """Assign each element to a storey, from peaks in the base-height histogram.

    Elements are cast off floor slabs, so their base heights pile up at
    the storey datums. Finding those peaks and snapping each element to
    the nearest datum at or below it recovers the storeys directly.

    The obvious alternative -- split wherever consecutive sorted bases
    jump by more than ``tol`` -- fails on any real building. Walls that
    span storeys, sloped slabs and stairs fill in every gap, so the sorted
    sequence is continuous and everything merges: measured on a
    four-storey model with datums at z = 5, 9, 13 and 17 m, gap splitting
    put 1894 of 1918 elements in a single level.
    """
    if len(bases) == 0:
        return np.zeros(0, dtype=int)
    bin_w = 0.5
    lo, hi = float(bases.min()), float(bases.max())
    if hi - lo < tol:
        return np.zeros(len(bases), dtype=int)
    n_bins = max(2, int(math.ceil((hi - lo) / bin_w)) + 1)
    counts, edges = np.histogram(bases, bins=n_bins, range=(lo, lo + n_bins * bin_w))
    threshold = max(3.0, 0.01 * len(bases))

    datums: List[float] = []
    for i, c in enumerate(counts):
        if c < threshold:
            continue
        left = counts[i - 1] if i > 0 else 0
        right = counts[i + 1] if i + 1 < len(counts) else 0
        if c >= left and c >= right:
            z = float(edges[i])
            if not datums or z - datums[-1] >= tol:
                datums.append(z)
            elif c > 0 and z - datums[-1] < tol:
                pass  # already have this storey
    if not datums:
        datums = [lo]
    d = np.asarray(datums)
    # Snap to the highest datum at or below the element's base, with half a
    # bin of slack so something cast a few centimetres low still belongs to
    # its own storey rather than the one beneath.
    idx = np.searchsorted(d, bases + bin_w * 0.5, side="right") - 1
    return np.clip(idx, 0, len(d) - 1).astype(int)


def _support_edges(
    boxes: np.ndarray, tol: float = 0.35
) -> Dict[int, Set[int]]:
    """``{element: {elements it bears on}}`` from bounding-box adjacency.

    B is supported by A when A's top is within ``tol`` of B's underside
    and their XY footprints overlap. This is what encodes "this column
    carries that slab" rather than merely "columns come before slabs",
    which matters as soon as one part of a floor is poured before another.

    Bounding boxes rather than exact geometry: a support test wants to
    know that two elements meet, and box overlap answers that for the
    prismatic elements structures are made of, at O(n^2) comparisons of
    six numbers instead of a mesh intersection.
    """
    n = len(boxes)
    lo_x, lo_y, lo_z, hi_x, hi_y, hi_z = boxes.T
    edges: Dict[int, Set[int]] = {i: set() for i in range(n)}
    order = np.argsort(lo_z)
    for oi in range(n):
        b = order[oi]
        # Candidates are elements whose top reaches B's underside.
        cand = order[:oi]
        if not len(cand):
            continue
        meets = np.abs(hi_z[cand] - lo_z[b]) <= tol
        overlap = (
            (lo_x[cand] < hi_x[b]) & (hi_x[cand] > lo_x[b])
            & (lo_y[cand] < hi_y[b]) & (hi_y[cand] > lo_y[b])
        )
        for a in cand[meets & overlap]:
            edges[b].add(int(a))
    return edges


def _ply_part_classes(path: str) -> Tuple[str, ...]:
    """Part classes an assembly mesh records in its PLY header (``comment part_classes ...``,
    written by ``ifc-to-ply --group-by assembly``); empty for anything else."""
    if not path.lower().endswith(".ply"):
        return ()
    try:
        with open(path, "rb") as fh:
            for _ in range(64):
                line = fh.readline().decode("latin1").strip()
                if line.startswith("comment part_classes"):
                    return tuple(line.split()[2:])
                if not line or line == "end_header":
                    break
    except OSError:
        pass
    return ()


def infer_schedule(
    parts_dir: str,
    level_tol: float = 1.5,
    support_tol: float = 0.35,
    crew_size: int = 6,
    duration_scale: float = 1.0,
    ifc_path: Optional[str] = None,
    progress: Optional[bool] = None,
    table: Optional[Dict[str, Tuple[float, float]]] = None,
    day0: str = "",
    unscheduled: str = "inferred",
    class_rules: Sequence[Tuple[str, str]] = (),
) -> Schedule:
    """Build a schedule respecting support and storey order.

    ``crew_size`` is how many elements can be worked on at once; it only
    sets the pace, not the order. If ``ifc_path`` is given and the model
    carries ``IfcTask`` data, those dates are used instead and the
    geometric inference is skipped.
    """
    manifest = sidecar(parts_dir, "elements.csv")
    if not manifest:
        raise ValueError(
            f"{manifest} not found; the schedule needs IFC classes and ids. "
            f"Run ifc_to_ply first."
        )
    meta: Dict[str, Dict[str, str]] = {}
    with open(manifest) as fh:
        for row in csv.DictReader(fh):
            meta[row["filename"]] = row

    parts = resolve_parts(parts_dir)
    files = sorted(parts)
    boxes = np.zeros((len(files), 6))
    with Progress(len(files), "reading geometry", enabled=progress) as bar:
        for i, name in enumerate(files):
            v, _ = read_mesh(parts[name])
            bar.update(1)
            if len(v):
                boxes[i] = np.concatenate([v.min(axis=0), v.max(axis=0)])
            else:
                boxes[i] = np.zeros(6)

    part_cls = [_ply_part_classes(parts[f]) for f in files]
    levels = _levels_from_bases(boxes[:, 2], level_tol)
    edges = _support_edges(boxes, support_tol)
    classes = [meta.get(f, {}).get("ifc_class", "") for f in files]
    trades = [TRADE_ORDER.get(c, _DEFAULT_TRADE) for c in classes]

    # Topological order, with (level, trade, base height) as the tie-break
    # so the sequence is stable and reads like a real programme.
    key = sorted(
        range(len(files)), key=lambda i: (levels[i], trades[i], boxes[i, 2], files[i])
    )
    rank = {i: r for r, i in enumerate(key)}
    ready: List[int] = []
    indeg = {i: len(edges[i]) for i in range(len(files))}
    dependents: Dict[int, List[int]] = {i: [] for i in range(len(files))}
    for b, supports in edges.items():
        for a in supports:
            dependents[a].append(b)
    import heapq

    for i in range(len(files)):
        if indeg[i] == 0:
            heapq.heappush(ready, (rank[i], i))

    topo: List[int] = []
    while ready:
        _, i = heapq.heappop(ready)
        topo.append(i)
        for b in dependents[i]:
            indeg[b] -= 1
            if indeg[b] == 0:
                heapq.heappush(ready, (rank[b], b))

    if len(topo) < len(files):
        # A cycle means the support test found mutual bearing (elements
        # modelled overlapping). Fall back to the ordering key for the
        # remainder rather than dropping them.
        seen = set(topo)
        topo += [i for i in key if i not in seen]

    # Assign times: an element starts when its supports are all finished
    # and a crew is free.
    finish = np.zeros(len(files))
    start = np.zeros(len(files))
    free_at = [0.0] * max(1, crew_size)
    for i in topo:
        dur = CLASS_DURATION_DAYS.get(classes[i], _DEFAULT_DURATION) * duration_scale
        ready_at = max((finish[a] for a in edges[i]), default=0.0)
        c = int(np.argmin(free_at))
        s = max(ready_at, free_at[c])
        start[i] = s
        finish[i] = s + dur
        free_at[c] = finish[i]

    entries = [
        ScheduleEntry(
            filename=files[i],
            global_id=meta.get(files[i], {}).get("global_id", ""),
            ifc_class=classes[i],
            name=meta.get(files[i], {}).get("name", ""),
            master_id=i,
            level=int(levels[i]),
            base_z=float(boxes[i, 2]),
            top_z=float(boxes[i, 5]),
            trade=trades[i],
            start_day=float(start[i]),
            finish_day=float(finish[i]),
            duration_days=float(finish[i] - start[i]),
            supports=";".join(sorted(files[a] for a in edges[i])),
            part_classes=";".join(part_cls[i]),
        )
        for i in range(len(files))
    ]

    sched = Schedule(entries, "inferred", "support-respecting, inferred from geometry")

    if table:
        apply_dates(sched, table, "table", unscheduled, class_rules)
        sched.day0 = day0
    elif ifc_path:
        dates = read_ifc_schedule(ifc_path)
        if dates:
            apply_dates(sched, dates, "ifc", unscheduled, class_rules)
    return sched


# --------------------------------------------------------------------------
# I/O and epochs
# --------------------------------------------------------------------------

def write_schedule(schedule: Schedule, path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(asdict(schedule.entries[0])))
        wr.writeheader()
        for e in schedule.entries:
            wr.writerow(asdict(e))
    with open(os.path.splitext(path)[0] + ".json", "w") as fh:
        json.dump(
            {
                "source": schedule.source,
                "note": schedule.note,
                "day0": schedule.day0,
                "duration_days": schedule.duration_days,
                "n_elements": len(schedule.entries),
                "unscheduled": schedule.unscheduled_report,
            },
            fh,
            indent=2,
        )
    return path


def load_schedule(path: str) -> Schedule:
    entries = []
    with open(path) as fh:
        for row in csv.DictReader(fh):
            entries.append(
                ScheduleEntry(
                    filename=row["filename"],
                    global_id=row["global_id"],
                    ifc_class=row["ifc_class"],
                    name=row["name"],
                    master_id=int(row["master_id"]),
                    level=int(row["level"]),
                    base_z=float(row["base_z"]),
                    top_z=float(row["top_z"]),
                    trade=int(row["trade"]),
                    start_day=float(row["start_day"]),
                    finish_day=float(row["finish_day"]),
                    duration_days=float(row["duration_days"]),
                    supports=row.get("supports", ""),
                    source=row.get("source", "inferred"),
                    part_classes=row.get("part_classes", "") or "",
                )
            )
    meta_path = os.path.splitext(path)[0] + ".json"
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as fh:
            meta = json.load(fh)
    return Schedule(entries, meta.get("source", "loaded"), meta.get("note", ""), meta.get("day0", ""),
                    meta.get("unscheduled", []) or [])


def elements_at(schedule: Schedule, day: float) -> List[ScheduleEntry]:
    """Elements complete by ``day``.

    Strictly ``finish_day <= day``: an element in progress is not present.
    Partial construction is out of scope, so "started" is not "there".
    """
    # 1e-6 day (~0.1 s): epoch days are rounded to 6 decimals (epoch_days), dates are not
    return [e for e in schedule.entries if e.finish_day <= day + 1e-6]


def write_epoch(
    parts_dir: str,
    schedule: Schedule,
    day: float,
    out_dir: str,
    progress: Optional[bool] = None,
) -> Dict[str, object]:
    """Write the sceneparts that exist at ``day``, with stable identities.

    ``links.csv`` in the epoch carries ``part_id`` (sequential, and what
    HELIOS++ will report as ``hitObjectId``) alongside ``master_id`` and
    ``global_id``. Join across epochs on the latter two: ``part_id``
    necessarily renumbers when elements are missing.
    """
    resolved = resolve_parts(parts_dir)
    present = elements_at(schedule, day)
    # An entry without a mesh in parts_dir cannot be in the scene. Keeping it would also put it in
    # links.csv and shift every later part_id away from the hitObjectId HELIOS++ reports.
    missing = [e.filename for e in present if e.filename not in resolved]
    if missing:
        print(f"epoch day {day:g}: {len(missing)} scheduled element(s) have no mesh in "
              f"{parts_dir} and are left out (first: {missing[0]})")
        present = [e for e in present if e.filename in resolved]
    if not present:
        raise ValueError(
            f"nothing is complete by day {day:g}; the first element finishes on "
            f"day {min(e.finish_day for e in schedule.entries):g}"
        )
    os.makedirs(out_dir, exist_ok=True)
    # A re-run into the same directory (another schedule, another day) must not leave the
    # meshes of elements that are no longer present: scanning would put them in the scene.
    keep = {e.filename for e in present}
    for f in os.listdir(out_dir):
        if f.lower().endswith(_MESH_EXT) and f not in keep:
            os.remove(os.path.join(out_dir, f))

    with Progress(len(present), f"epoch day {day:g}", enabled=progress) as bar:
        for e in present:
            shutil.copy(resolved[e.filename], os.path.join(out_dir, e.filename))
            bar.update(1)

    # elements.csv restricted to what is present, so every downstream stage
    # (deviations, planning, scanning) sees a self-consistent directory.
    master = sidecar(parts_dir, "elements.csv")
    if master:
        with open(master) as fh, open(
            os.path.join(out_dir, "elements.csv"), "w", newline=""
        ) as out:
            rd = csv.DictReader(fh)
            wr = csv.DictWriter(out, fieldnames=rd.fieldnames)
            wr.writeheader()
            for row in rd:
                if row["filename"] in keep:
                    wr.writerow(row)
    for extra in ("origin.json", "deviations.csv", "deviations.json"):
        src = sidecar(parts_dir, extra)
        if src:
            shutil.copy(src, os.path.join(out_dir, extra))

    with open(os.path.join(out_dir, "links.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["part_id", "master_id", "file", "global_id", "ifc_class",
                     "finish_day"])
        for part_id, e in enumerate(sorted(present, key=lambda x: x.filename)):
            wr.writerow([part_id, e.master_id, e.filename, e.global_id,
                         e.ifc_class, f"{e.finish_day:g}"])

    info = {
        "day": day,
        "present": len(present),
        "total": len(schedule.entries),
        "fraction": len(present) / len(schedule.entries),
        "directory": out_dir,
    }
    # kind="subset": the elements not yet built must not reappear from the
    # layer below, but recording the base keeps the trail back to the
    # as-designed geometry (used by ground_truth.csv's as_designed_path).
    write_layer(
        out_dir,
        base=parts_dir,
        kind="subset",
        day=day,
        present=len(present),
        total=len(schedule.entries),
    )
    with open(os.path.join(out_dir, "epoch.json"), "w") as fh:
        json.dump(info, fh, indent=2)
    return info


def check_precedence(schedule: Schedule, tol_days: float = 0.0) -> List[str]:
    """Every element must start after everything it bears on has finished.

    The whole point of inferring support geometrically is this guarantee,
    so it is asserted rather than assumed. ``tol_days`` forgives overlaps up
    to that long: on real programme dates, tasks routinely overlap by hours
    (measured on Postiaukio: 1,536 "violations" at zero tolerance), which is
    scheduling granularity, not an element erected before its support.
    """
    by_file = schedule.by_filename()
    problems = []
    for e in schedule.entries:
        for s in filter(None, e.supports.split(";")):
            sup = by_file.get(s)
            if sup is not None and sup.finish_day > e.start_day + tol_days + 1e-9:
                problems.append(
                    f"{e.filename} ({e.ifc_class}) starts on day {e.start_day:g} "
                    f"but bears on {s} which finishes on day {sup.finish_day:g}"
                )
    return problems


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def epoch_days(schedule: Schedule, at: Sequence[str] = (), every: Optional[float] = None,
               start: Optional[str] = None, end: Optional[str] = None) -> List[float]:
    """The epoch days asked for: explicit ``at`` values (days or dates) plus, with ``every``,
    one epoch every N days from ``start`` (default: first finish) to ``end`` (default: last
    finish), both included. Sorted, duplicates removed."""
    days = [parse_day(v, schedule.day0) for v in at]
    if every:
        if every <= 0:
            raise ValueError("--every must be > 0")
        fin = [e.finish_day for e in schedule.entries if math.isfinite(e.finish_day)]
        d = parse_day(start, schedule.day0) if start else min(fin)
        stop = parse_day(end, schedule.day0) if end else max(fin)
        while d <= stop + 1e-9:
            days.append(d)
            d += every
        days.append(stop)   # always end on the completed state (the last finish)
    return sorted(set(round(d, 6) for d in days))


def add_schedule_args(p) -> None:
    """Schedule-source options shared by ``schedule`` and ``series``."""
    p.add_argument("--ifc", default=None,
                   help="IFC file to read IfcTask dates from, if it has any")
    p.add_argument("--table", default=None,
                   help="project schedule table (.csv / .xlsx): one row per task, GlobalIds + dates")
    p.add_argument("--sheet", default="Task Instances", help="Excel sheet of --table")
    p.add_argument("--guid-col", default="Assembly_GUID",
                   help="--table column with the GlobalId(s) of each task, several allowed (comma-"
                        "separated). Must be the ids the meshes carry: Assembly_GUID for meshes "
                        "exported with `ifc-to-ply --group-by assembly`, Parts_GUID for per-part meshes")
    p.add_argument("--finish-col", default="Actual Finish Time",
                   help="--table finish column (e.g. 'Planned Finish Time' for the planned programme)")
    p.add_argument("--start-col", default="Planned Start Time", help="--table start column ('' = none)")
    p.add_argument("--day0", default=None, help="calendar date of day 0 (default: earliest start)")
    p.add_argument("--unscheduled", choices=["inferred", "never", "always"], default=None,
                   help="elements the IFC/table schedule does not list: keep the geometric estimate, "
                        "never build them, or have them from day 0. Default: never with --table "
                        "(the geometric estimate has no calendar), inferred with --ifc")
    p.add_argument("--unscheduled-before", action="append", default=[], metavar="CLASSES",
                   help="comma list of classes present from day 0 when unscheduled, whatever "
                        "--unscheduled says (e.g. IfcFooting,IfcPile). Matches the element class "
                        "or, for an assembly, any part class; 'name:GLOB' matches the name. "
                        "Repeatable")
    p.add_argument("--unscheduled-never", action="append", default=[], metavar="CLASSES",
                   help="same, for classes never built when unscheduled")
    p.add_argument("--precedence-tol-days", type=float, default=1.0, metavar="D",
                   help="report support-precedence violations only when an element starts more "
                        "than D days before its support finishes (default 1)")
    p.add_argument("--at", action="append", default=None, metavar="DAY",
                   help="epoch: a day number or, with a calendar schedule, a date; repeatable")
    p.add_argument("--every", type=float, default=None, metavar="N",
                   help="an epoch every N days (from --from to --to)")
    p.add_argument("--from", dest="start", default=None, help="first --every epoch (day or date)")
    p.add_argument("--to", dest="end", default=None, help="last --every epoch (day or date)")


def build_or_load(a, parts_dir: str, progress: Optional[bool]) -> Schedule:
    """The schedule from the parsed shared options: ``--load`` an existing one, else infer
    (and overlay IFC or table dates)."""
    if getattr(a, "load", None):
        return load_schedule(a.load)
    table, day0 = None, ""
    if a.table:
        table, day0 = read_table_schedule(a.table, a.guid_col, a.finish_col, a.start_col or None,
                                          a.sheet, a.day0)
    return infer_schedule(parts_dir, level_tol=a.level_tol, support_tol=a.support_tol,
                          crew_size=a.crew_size, duration_scale=a.duration_scale, ifc_path=a.ifc,
                          progress=progress, table=table, day0=day0,
                          unscheduled=a.unscheduled or ("never" if a.table else "inferred"),
                          class_rules=class_rules_from_args(a))


def class_rules_from_args(a) -> List[Tuple[str, str]]:
    """``--unscheduled-before`` / ``--unscheduled-never`` as ordered (pattern, policy) rules."""
    rules: List[Tuple[str, str]] = []
    for opt, pol in (("unscheduled_before", "always"), ("unscheduled_never", "never")):
        for chunk in getattr(a, opt, None) or []:
            rules += [(t.strip(), pol) for t in chunk.split(",") if t.strip()]
    return rules


def print_schedule_report(sched: Schedule, tol_days: float = 1.0) -> None:
    """Summary, the per-class unscheduled outcome, and support precedence (shared CLI output)."""
    print(sched.summary())
    if sched.note:
        print(f"  {sched.note}")
    if sched.day0:
        print(f"  day 0 = {sched.day0}")
    if sched.unscheduled_report:
        print("  unscheduled elements, per class:")
        for r in sched.unscheduled_report:
            what = {"always": "present from day 0", "never": "never built",
                    "inferred": "geometric estimate"}[str(r["policy"])]
            print(f"    {r['n']:>5}  {r['class']:<44} {what}  [{r['rule']}]")
    problems = check_precedence(sched, tol_days)
    n_all = len(check_precedence(sched, 0.0))
    within = n_all - len(problems)
    on_never = sum(1 for m in problems if m.endswith("finishes on day inf"))
    print(f"  support precedence (tolerance {tol_days:g} d): "
          f"{'OK' if not problems else str(len(problems)) + ' VIOLATIONS'}"
          + (f" ({on_never} on a support that is never built)" if on_never else "")
          + (f"; {within} overlap(s) within tolerance ignored" if within else ""))
    for msg in problems[:5]:
        print(f"    {msg}")


def epoch_tag(day: float, day0: str = "") -> str:
    """Epoch directory name: the calendar date when the schedule has a day 0 (``2023-06-11``),
    else ``day_<n>``. Use :func:`epoch_tags` for a list, which keeps names unique."""
    if not day0:
        return f"day_{day:g}"
    return _epoch_time(day, day0).strftime("%Y-%m-%d")


def _epoch_time(day: float, day0: str):
    """Calendar time of an epoch day, to the nearest second. Epoch days are rounded to 6 decimals
    (~0.09 s, :func:`epoch_days`), so an epoch asked for as a date ("2023-06-22") could come out a
    fraction of a second before midnight and be NAMED after the previous day (2023-06-21): the
    directories then did not match the dates asked for."""
    import datetime as _dt

    t = _dt.datetime.fromisoformat(day0) + _dt.timedelta(days=day)
    return (t + _dt.timedelta(microseconds=500_000)).replace(microsecond=0)


def epoch_tags(days: Sequence[float], day0: str = "") -> List[str]:
    """Names for several epochs. Dates when there is a day 0; epochs falling on the same date get
    the time of day as well (``2023-06-11T1935``) so no two share a directory."""
    tags = [epoch_tag(d, day0) for d in days]
    if day0:
        dup = {t for t in tags if tags.count(t) > 1}
        tags = [(_epoch_time(d, day0).strftime("%Y-%m-%dT%H%M") if t in dup else t)
                for t, d in zip(tags, days)]
        dup = {t for t in tags if tags.count(t) > 1}
        tags = [(_epoch_time(d, day0).strftime("%Y-%m-%dT%H%M%S") if t in dup else t)
                for t, d in zip(tags, days)]
    return tags


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(
        prog="python -m asbuiltbench schedule",
        description="Build a construction schedule and slice sceneparts by time.",
    )
    p.add_argument("parts_dir")
    p.add_argument("-o", "--output", default=None,
                   help="schedule csv path (default: <parts_dir>/schedule.csv)")
    p.add_argument("--load", default=None,
                   help="use this existing schedule.csv instead of building one (only epochs are written)")
    p.add_argument("--crew-size", type=int, default=6)
    p.add_argument("--duration-scale", type=float, default=1.0)
    p.add_argument("--level-tol", type=float, default=1.5)
    p.add_argument("--support-tol", type=float, default=0.35)
    add_schedule_args(p)
    p.add_argument("--epoch-dir", default="epochs",
                   help="where epochs are written")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--progress", dest="progress", action="store_true", default=None)
    g.add_argument("-q", "--quiet", dest="progress", action="store_false")
    a = p.parse_args(argv)

    sched = build_or_load(a, a.parts_dir, a.progress)
    if not a.load:
        out = a.output or os.path.join(a.parts_dir, "schedule.csv")
        write_schedule(sched, out)
    print_schedule_report(sched, a.precedence_tol_days)
    if not a.load:
        print(f"wrote {out}")

    days = epoch_days(sched, a.at or [], a.every, a.start, a.end)
    for day, tag in zip(days, epoch_tags(days, sched.day0)):
        d = os.path.join(a.epoch_dir, tag)
        try:
            info = write_epoch(a.parts_dir, sched, day, d, progress=a.progress)
        except ValueError as exc:   # nothing built yet at that day
            print(f"epoch day {day:g}: skipped ({exc})")
            continue
        print(
            f"epoch day {day:g}: {info['present']}/{info['total']} elements "
            f"({info['fraction'] * 100:.1f}%) -> {d}"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
