"""B5: per-class unscheduled rules, precedence tolerance, date-named epochs."""
import csv
import math
import os

from asbuiltbench import decoys as D
from asbuiltbench import scanning
from asbuiltbench import schedule as S
from asbuiltbench import series
from helpers import BOX_FACES, box_vertices


def entry(gid, cls="IfcElementAssembly", name="", parts="", start=0.0, finish=1.0, supports=""):
    return S.ScheduleEntry(filename=gid + ".ply", global_id=gid, ifc_class=cls, name=name,
                           master_id=0, level=0, base_z=0.0, top_z=1.0, trade=0, start_day=start,
                           finish_day=finish, duration_days=finish - start, supports=supports,
                           part_classes=parts)


def test_class_rules_beat_the_global_policy_and_are_reported():
    sch = S.Schedule([entry("A"),
                      entry("F", parts="IfcFooting"),                       # assembly of a footing
                      entry("P", cls="IfcPile"),                            # plain element
                      entry("K", name="SOKKELIELEMENTTI", parts="IfcWall"),  # plinth, by name
                      entry("X", parts="IfcBeam;IfcPlate")])                # not substructure
    S.apply_dates(sch, {"A": (3.0, 4.0)}, "table", "never",
                  [("IfcFooting", "always"), ("IfcPile", "always"), ("name:sokkeli*", "always")])
    got = {e.global_id: e.finish_day for e in sch.entries}
    assert got == {"A": 4.0, "F": 0.0, "P": 0.0, "K": 0.0, "X": math.inf}
    rep = {(r["class"], r["policy"], r["rule"]): r["n"] for r in sch.unscheduled_report}
    assert rep[("IfcElementAssembly(IfcFooting)", "always", "IfcFooting")] == 1
    assert rep[("IfcElementAssembly(IfcBeam+IfcPlate)", "never", "(global)")] == 1
    assert rep[("IfcElementAssembly(IfcWall)", "always", "name:sokkeli*")] == 1
    assert "IfcFooting->always" in sch.note


def test_rules_from_cli_options():
    class A:
        unscheduled_before = ["IfcFooting,IfcPile", "name:SOKKELI*"]
        unscheduled_never = ["IfcMember"]
    assert S.class_rules_from_args(A) == [("IfcFooting", "always"), ("IfcPile", "always"),
                                          ("name:SOKKELI*", "always"), ("IfcMember", "never")]


def test_part_classes_read_from_ply_and_survive_a_reload(tmp_path):
    p = tmp_path / "asm.ply"
    D.write_ply(str(p), box_vertices((0, 0, 0), (1, 1, 1)), BOX_FACES,
                comments=["parts 2", "part_classes IfcFooting IfcPlate"])
    assert S._ply_part_classes(str(p)) == ("IfcFooting", "IfcPlate")
    sch = S.Schedule([entry("F", parts="IfcFooting;IfcPlate")])
    S.apply_dates(sch, {}, "table", "never", [("IfcFooting", "always")])
    S.write_schedule(sch, str(tmp_path / "s.csv"))
    back = S.load_schedule(str(tmp_path / "s.csv"))
    assert back.entries[0].part_classes == "IfcFooting;IfcPlate"
    assert back.unscheduled_report == sch.unscheduled_report
    # an old schedule.csv without the column still loads
    rows = list(csv.DictReader(open(tmp_path / "s.csv")))
    with open(tmp_path / "old.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[k for k in rows[0] if k != "part_classes"])
        w.writeheader()
        w.writerows([{k: v for k, v in r.items() if k != "part_classes"} for r in rows])
    assert S.load_schedule(str(tmp_path / "old.csv")).entries[0].part_classes == ""


def test_precedence_tolerance():
    sch = S.Schedule([entry("col", start=10.0, finish=11.0, supports="foot.ply"),
                      entry("foot", start=9.0, finish=10.25),           # 6 h overlap
                      entry("beam", start=12.0, finish=13.0, supports="late.ply"),
                      entry("late", start=13.0, finish=14.5)])          # 2.5 days overlap
    assert len(S.check_precedence(sch)) == 2
    v = S.check_precedence(sch, tol_days=1.0)
    assert len(v) == 1 and v[0].startswith("beam.ply")


def test_epoch_tags_are_dates_and_unique():
    day0 = "2023-06-01T00:00:00"
    assert S.epoch_tags([10.0, 17.816258], day0) == ["2023-06-11", "2023-06-18"]
    assert S.epoch_tags([10.0, 10.5], day0) == ["2023-06-11T0000", "2023-06-11T1200"]
    assert S.epoch_tags([17.816258]) == ["day_17.8163"]                # no calendar: unchanged


def test_series_names_epochs_by_date_and_keeps_the_day(tmp_path, monkeypatch):
    sched_csv = tmp_path / "s.csv"
    sch = S.Schedule([entry("a", finish=1.0)], day0="2023-06-01T00:00:00")
    S.write_schedule(sch, str(sched_csv))
    monkeypatch.setattr(S, "write_epoch", lambda parts, sch, day, out, progress=None:
                        os.makedirs(out, exist_ok=True))
    monkeypatch.setattr(scanning, "main", lambda argv: 0)
    des = tmp_path / "des"; des.mkdir()
    out = tmp_path / "out"
    assert series.main([str(tmp_path), "--designed", str(des), "-o", str(out), "--at", "17.816258",
                        "--schedule", str(sched_csv), "--positions", "p.txt", "-q"]) == 0
    assert os.path.isdir(out / "epochs" / "2023-06-18")
    row = next(csv.DictReader(open(out / "series.csv")))
    assert row["tag"] == "2023-06-18" and float(row["day"]) == 17.816258 and row["date"] == "2023-06-18"
