import os

from asbuiltbench import schedule as S
from asbuiltbench import series
from asbuiltbench import scanning


def entry(name, finish):
    return S.ScheduleEntry(filename=name, global_id=name.split(".")[0], ifc_class="IfcColumn", name="",
                           master_id=0, level=0, base_z=0.0, top_z=1.0, trade=0, start_day=0.0,
                           finish_day=finish, duration_days=1.0)


def test_build_epoch_design_splits_built_and_absent(tmp_path):
    ep, des = tmp_path / "ep", tmp_path / "des"
    ep.mkdir(); des.mkdir()
    for n in ("a.ply", "b.ply"):
        (des / n).write_text("x")
    (ep / "a.ply").write_text("x")
    sched = S.Schedule([entry("a.ply", 1), entry("b.ply", 5)])
    nb, na = series.build_epoch_design(str(ep), str(des), str(tmp_path / "built"), str(tmp_path / "abs"),
                                       sched, copy=True)
    assert (nb, na) == (1, 1)
    assert os.listdir(tmp_path / "built") == ["a.ply"]
    assert "b.ply,b,IfcColumn" in (tmp_path / "abs" / "decoys.csv").read_text()


def test_given_schedule_is_used_not_overwritten(tmp_path, monkeypatch):
    sched_csv = tmp_path / "my_schedule.csv"
    S.write_schedule(S.Schedule([entry("a.ply", 1)]), str(sched_csv))
    before = sched_csv.read_text()
    called = {}
    monkeypatch.setattr(S, "main", lambda *a, **k: (_ for _ in ()).throw(AssertionError("re-inferred")))
    monkeypatch.setattr(S, "write_epoch", lambda parts, sch, day, out, progress=None:
                        (called.setdefault("days", []).append(day), os.makedirs(out, exist_ok=True)))
    monkeypatch.setattr(scanning, "main", lambda argv: 0)
    des = tmp_path / "des"; des.mkdir()
    rc = series.main([str(tmp_path), "--designed", str(des), "-o", str(tmp_path / "out"), "--at", "3",
                      "--schedule", str(sched_csv), "--positions", "p.txt", "-q"])
    assert rc == 0 and called["days"] == [3.0]
    assert sched_csv.read_text() == before
