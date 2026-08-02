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
from .progress import Progress
from .scanning import read_mesh, _MESH_EXT

__all__ = [
    "TRADE_ORDER",
    "CLASS_DURATION_DAYS",
    "ScheduleEntry",
    "Schedule",
    "read_ifc_schedule",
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


@dataclass
class Schedule:
    entries: List[ScheduleEntry]
    source: str = "inferred"
    note: str = ""

    @property
    def duration_days(self) -> float:
        return max((e.finish_day for e in self.entries), default=0.0)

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


def infer_schedule(
    parts_dir: str,
    level_tol: float = 1.5,
    support_tol: float = 0.35,
    crew_size: int = 6,
    duration_scale: float = 1.0,
    ifc_path: Optional[str] = None,
    progress: Optional[bool] = None,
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
        )
        for i in range(len(files))
    ]

    sched = Schedule(entries, "inferred", "support-respecting, inferred from geometry")

    if ifc_path:
        dates = read_ifc_schedule(ifc_path)
        if dates:
            hit = 0
            for e in entries:
                if e.global_id in dates:
                    e.start_day, e.finish_day = dates[e.global_id]
                    e.duration_days = e.finish_day - e.start_day
                    e.source = "ifc"
                    hit += 1
            sched.source = "ifc" if hit == len(entries) else "ifc+inferred"
            sched.note = f"{hit}/{len(entries)} elements had IfcTask dates"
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
                "duration_days": schedule.duration_days,
                "n_elements": len(schedule.entries),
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
                )
            )
    return Schedule(entries)


def elements_at(schedule: Schedule, day: float) -> List[ScheduleEntry]:
    """Elements complete by ``day``.

    Strictly ``finish_day <= day``: an element in progress is not present.
    Partial construction is out of scope, so "started" is not "there".
    """
    return [e for e in schedule.entries if e.finish_day <= day]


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
    present = elements_at(schedule, day)
    if not present:
        raise ValueError(
            f"nothing is complete by day {day:g}; the first element finishes on "
            f"day {min(e.finish_day for e in schedule.entries):g}"
        )
    os.makedirs(out_dir, exist_ok=True)

    resolved = resolve_parts(parts_dir)
    with Progress(len(present), f"epoch day {day:g}", enabled=progress) as bar:
        for e in present:
            src = resolved.get(e.filename)
            if src:
                shutil.copy(src, os.path.join(out_dir, e.filename))
            bar.update(1)

    # elements.csv restricted to what is present, so every downstream stage
    # (deviations, planning, scanning) sees a self-consistent directory.
    master = sidecar(parts_dir, "elements.csv")
    keep = {e.filename for e in present}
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


def check_precedence(schedule: Schedule) -> List[str]:
    """Every element must finish after everything it bears on.

    The whole point of inferring support geometrically is this guarantee,
    so it is asserted rather than assumed.
    """
    by_file = schedule.by_filename()
    problems = []
    for e in schedule.entries:
        for s in filter(None, e.supports.split(";")):
            sup = by_file.get(s)
            if sup is not None and sup.finish_day > e.start_day + 1e-9:
                problems.append(
                    f"{e.filename} ({e.ifc_class}) starts on day {e.start_day:g} "
                    f"but bears on {s} which finishes on day {sup.finish_day:g}"
                )
    return problems


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(
        prog="python -m asbuiltbench schedule",
        description="Build a construction schedule and slice sceneparts by time.",
    )
    p.add_argument("parts_dir")
    p.add_argument("-o", "--output", default=None,
                   help="schedule csv path (default: <parts_dir>/schedule.csv)")
    p.add_argument("--ifc", default=None,
                   help="IFC file to read IfcTask dates from, if it has any")
    p.add_argument("--crew-size", type=int, default=6)
    p.add_argument("--duration-scale", type=float, default=1.0)
    p.add_argument("--level-tol", type=float, default=1.5)
    p.add_argument("--support-tol", type=float, default=0.35)
    p.add_argument("--at", type=float, action="append", default=None,
                   metavar="DAY", help="also write an epoch directory for this "
                                       "day; repeatable")
    p.add_argument("--epoch-dir", default="epochs",
                   help="where --at writes its directories")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--progress", dest="progress", action="store_true", default=None)
    g.add_argument("-q", "--quiet", dest="progress", action="store_false")
    a = p.parse_args(argv)

    sched = infer_schedule(
        a.parts_dir,
        level_tol=a.level_tol,
        support_tol=a.support_tol,
        crew_size=a.crew_size,
        duration_scale=a.duration_scale,
        ifc_path=a.ifc,
        progress=a.progress,
    )
    out = a.output or os.path.join(a.parts_dir, "schedule.csv")
    write_schedule(sched, out)
    print(sched.summary())
    if sched.note:
        print(f"  {sched.note}")
    problems = check_precedence(sched)
    print(
        f"  support precedence: {'OK' if not problems else str(len(problems)) + ' VIOLATIONS'}"
    )
    for msg in problems[:5]:
        print(f"    {msg}")
    print(f"wrote {out}")

    for day in a.at or []:
        d = os.path.join(a.epoch_dir, f"day_{day:g}")
        info = write_epoch(a.parts_dir, sched, day, d, progress=a.progress)
        print(
            f"epoch day {day:g}: {info['present']}/{info['total']} elements "
            f"({info['fraction'] * 100:.1f}%) -> {d}"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
