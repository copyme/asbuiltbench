"""A series of part-built scans along a construction schedule.

Why. Progress monitoring asks "does what has been built match what should be built *by now*",
and two checks a detector can make only exist over time: an element cannot be built before
the elements that carry it (build order), and what has been built stays built (progress does
not go backwards). Both need the same building scanned at several dates, each with its own
ground truth -- and the elements not built yet are the most realistic absent elements there
are: in their design position, next to (or on top of) elements that do exist. Decoys
(``decoys.py``) are real elements shifted sideways, which is a different question.

What. One command chains the existing stages for every date:

1. ``schedule`` slices the (as-built) parts into epochs (``--at DAY``, repeatable). Element ids
   stay stable across epochs (``links.csv``, ``master_id``); the same deviations apply in
   every epoch because the epochs are cut from one as-built directory.
2. ``plan`` (``--replan``) or a fixed ``positions.txt`` places the stations; ``scan`` simulates
   each epoch (``--run`` to invoke HELIOS++), writing its labelled cloud and ground truth.
3. For each epoch, two design-side directories a detector is run on:
     * ``designed/day_D/`` -- design meshes of the elements BUILT at that date (score them
       against the epoch's ground truth), and
     * ``absent/day_D/``   -- design meshes of the elements NOT built yet, unmoved, with a
       ``decoys.csv`` in the decoy format, so ``benchmark --decoys`` counts every claim on
       them as a false detection. Their ``schedule.csv`` row (start day, supports) says what
       they are waiting for.
   Run the detector on both with the FULL design model as context (all elements exist in the
   design whatever the date).
4. ``series.csv`` lists every epoch with its counts and paths.

Usage::

    python -m asbuiltbench series As_Built/ --designed As_Designed/ -o series/ \\
        --at 100 --at 200 --at 300 --at 400 --positions positions.txt \\
        --workspace helios_ws --job-name valencia --run --scan-args "--density fast"

With a real programme (Postiaukio: precast assemblies, actual finish dates), one epoch every two
weeks plus the completed state::

    python -m asbuiltbench ifc-to-ply postiaukio.ifc -o As_Designed --group-by assembly --binary
    python -m asbuiltbench series As_Designed --designed As_Designed -o series \
        --table "Postiaukio Precast Schedule Latest.xlsx" --every 14 --positions positions.txt
"""
from __future__ import annotations

import argparse
import csv
import os
import shlex
import shutil
from typing import List, Optional, Sequence

from . import schedule as _schedule


def _mesh_files(d: str) -> List[str]:
    return sorted(f for f in os.listdir(d) if f.lower().endswith((".ply", ".obj")) and not f.startswith("."))


def _stem(f: str) -> str:
    return os.path.splitext(os.path.basename(f))[0]


def _link_or_copy(src: str, dst: str, copy: bool) -> None:
    if os.path.lexists(dst):
        os.remove(dst)
    if copy:
        shutil.copy(src, dst)
    else:
        os.symlink(os.path.abspath(src), dst)


def build_epoch_design(epoch_dir: str, designed: str, out_built: str, out_absent: str,
                       sched: "_schedule.Schedule", copy: bool = False) -> tuple:
    """Write designed/day_D (built) and absent/day_D (not yet built, decoy format)."""
    present = {_stem(f) for f in _mesh_files(epoch_dir)}
    entries = {_stem(e.filename): e for e in sched.entries}
    os.makedirs(out_built, exist_ok=True)
    os.makedirs(out_absent, exist_ok=True)
    n_b = n_a = 0
    rows = []
    for f in _mesh_files(designed):
        s = _stem(f)
        if s in present:
            _link_or_copy(os.path.join(designed, f), os.path.join(out_built, f), copy)
            n_b += 1
        else:
            _link_or_copy(os.path.join(designed, f), os.path.join(out_absent, f), copy)
            e = entries.get(s)
            rows.append({
                "file": f, "global_id": getattr(e, "global_id", "") or s,
                "ifc_class": getattr(e, "ifc_class", ""), "source_file": f,
                "source_global_id": getattr(e, "global_id", ""),
                "offset_x": 0.0, "offset_y": 0.0, "offset_z": 0.0, "offset_m": 0.0, "spin_deg": 0.0,
                "start_day": getattr(e, "start_day", ""),
                "supports": getattr(e, "supports", "") or "",
            })
            n_a += 1
    with open(os.path.join(out_absent, "decoys.csv"), "w", newline="") as fh:
        cols = ["file", "global_id", "ifc_class", "source_file", "source_global_id",
                "offset_x", "offset_y", "offset_z", "offset_m", "spin_deg", "start_day", "supports"]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return n_b, n_a


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python -m asbuiltbench series",
                                description="Scan a building part-built at several dates of its schedule.")
    p.add_argument("parts_dir", help="sceneparts to build (normally As_Built/)")
    p.add_argument("--designed", required=True, help="design meshes (As_Designed/), same file names")
    p.add_argument("-o", "--output", required=True, help="series directory")
    p.add_argument("--schedule", dest="load", default=None,
                   help="existing schedule.csv to use as is (default: build one into <parts_dir>/schedule.csv)")
    _schedule.add_schedule_args(p)   # --ifc / --table ... / --at / --every / --from / --to
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--positions", help="fixed station file used for every epoch")
    g.add_argument("--replan", action="store_true", help="plan stations per epoch (`plan`)")
    p.add_argument("--plan-args", default="", help="extra `plan` arguments, quoted")
    p.add_argument("--workspace", default="helios_ws")
    p.add_argument("--job-name", default="series")
    p.add_argument("--run", action="store_true", help="invoke HELIOS++ (default: write the surveys only)")
    p.add_argument("--context-dir", action="append", default=[], metavar="DIR",
                   help="context sceneparts (architecture, services, clutter) present at every "
                        "epoch: they occlude and return points but are not scored; passed to "
                        "plan and scan; repeatable. Not scheduled: give per-discipline dirs "
                        "only for what really stands throughout")
    p.add_argument("--scan-args", default="", help="extra `scan` arguments, quoted (e.g. \"--density fast\")")
    p.add_argument("--copy", action="store_true", help="copy design meshes instead of symlinking")
    p.add_argument("-q", "--quiet", action="store_true", help="no progress output from plan/scan")
    a = p.parse_args(argv)

    out = os.path.abspath(a.output)
    os.makedirs(out, exist_ok=True)
    epoch_root = os.path.join(out, "epochs")

    # 1. schedule (loaded as given, or built: inferred + IFC / table dates) and its epochs
    for k, v in (("level_tol", 1.5), ("support_tol", 0.35), ("crew_size", 6), ("duration_scale", 1.0)):
        setattr(a, k, v)
    sched = _schedule.build_or_load(a, a.parts_dir, not a.quiet)
    if not a.load:
        _schedule.write_schedule(sched, os.path.join(a.parts_dir, "schedule.csv"))
    if not a.quiet:
        _schedule.print_schedule_report(sched, a.precedence_tol_days)
    days = _schedule.epoch_days(sched, a.at or [], a.every, a.start, a.end)
    if not days:
        p.error("no epoch: give --at and/or --every")
    # epochs named by date when the schedule has a calendar day 0 (2023-06-11), else day_<n>;
    # the exact day number is kept in series.csv
    tags = dict(zip(days, _schedule.epoch_tags(days, sched.day0)))
    for d in days:
        try:
            _schedule.write_epoch(a.parts_dir, sched, d, os.path.join(epoch_root, tags[d]),
                                  progress=not a.quiet)
        except ValueError as err:      # nothing built yet at that date
            print(f"series: {err}")

    rows = []
    for d in days:
        tag = tags[d]
        ep = os.path.join(epoch_root, tag)
        if not os.path.isdir(ep):
            print(f"series: no epoch directory {ep}; skipped")
            continue
        n_b, n_a = build_epoch_design(ep, a.designed, os.path.join(out, "designed", tag),
                                      os.path.join(out, "absent", tag), sched, a.copy)
        # 2. stations
        if a.replan:
            from . import planning as _planning
            pos = os.path.join(ep, "positions.txt")
            ctx = [x for c in a.context_dir for x in ("--context-dir", c)]
            rc = _planning.main([ep, "-o", pos] + ctx + (["-q"] if a.quiet else []) + shlex.split(a.plan_args))
            if rc:
                return rc
        else:
            pos = a.positions
        # 3. scan
        from . import scanning as _scanning
        job = f"{a.job_name}_{tag}"
        rc = _scanning.main([ep, pos, "--workspace", a.workspace, "--job-name", job, "--id-field", "master"]
                            + (["--run"] if a.run else []) + (["-q"] if a.quiet else [])
                            # one positions file for every epoch: the placement it records is the
                            # full building's, so decide indoor/outdoor again on this epoch's geometry
                            + ([] if a.replan else ["--reclassify"])
                            + [x for c in a.context_dir for x in ("--context-dir", c)]
                            + shlex.split(a.scan_args))
        if rc:
            return rc
        date = ""
        if sched.day0:
            import datetime as _dt
            date = (_dt.datetime.fromisoformat(sched.day0) + _dt.timedelta(days=d)).date().isoformat()
        rows.append({"day": repr(float(d)), "date": date, "built": n_b, "absent": n_a, "epoch_parts": ep,
                     "designed_built": os.path.join(out, "designed", tag),
                     "designed_absent": os.path.join(out, "absent", tag),
                     "positions": os.path.abspath(pos), "job": job,
                     "scene_dir": os.path.join(os.path.abspath(a.workspace), "data", "scenes", job),
                     "tag": tag})
        print(f"series: {tag}: {n_b} built, {n_a} not built yet (absent set), job {job}")
    with open(os.path.join(out, "series.csv"), "w", newline="") as fh:
        if rows:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"series: wrote {os.path.join(out, 'series.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
