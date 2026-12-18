import math

import pandas as pd

from asbuiltbench import schedule as S


def entry(gid, finish=1.0):
    return S.ScheduleEntry(filename=gid + ".ply", global_id=gid, ifc_class="IfcElementAssembly", name="",
                           master_id=0, level=0, base_z=0.0, top_z=1.0, trade=0, start_day=0.0,
                           finish_day=finish, duration_days=1.0)


def test_table_dates_become_days(tmp_path):
    p = tmp_path / "t.csv"
    pd.DataFrame({"Assembly_GUID": ["A", "B, C", "A"],
                  "Planned Start Time": ["2023-05-25 00:00", "2023-05-26 00:00", "2023-05-27 00:00"],
                  "Actual Finish Time": ["2023-05-25 12:00", "2023-05-28 00:00", "2023-05-30 00:00"]}).to_csv(p, index=False)
    d, day0 = S.read_table_schedule(str(p))
    assert day0.startswith("2023-05-25")
    assert d["B"] == d["C"] == (1.0, 3.0)          # several ids per row share the row's dates
    assert d["A"] == (2.0, 5.0)                    # listed twice: the LATEST finish counts


def test_unscheduled_policies():
    for policy, expect in (("never", math.inf), ("always", 0.0), ("inferred", 7.0)):
        sch = S.Schedule([entry("A"), entry("X", finish=7.0)])
        S.apply_dates(sch, {"A": (1.0, 2.0)}, "table", policy)
        assert sch.entries[0].finish_day == 2.0 and sch.entries[1].finish_day == expect
    sch = S.Schedule([entry("A"), entry("X")])
    S.apply_dates(sch, {"A": (1.0, 2.0)}, "table", "never")
    assert [e.global_id for e in S.elements_at(sch, 1e9)] == ["A"]


def test_epoch_days_include_the_end_and_first_finish():
    sch = S.Schedule([entry("A", 3.816258), entry("B", 20.5)])
    days = S.epoch_days(sch, every=7)
    assert days[0] == round(3.816258, 6) and days[-1] == 20.5
    assert len(S.elements_at(sch, days[0])) == 1    # the rounded first day still includes A
    sch.day0 = "2023-05-25T00:00:00"
    assert S.parse_day("2023-05-30", sch.day0) == 5.0


def test_epoch_asked_as_a_date_is_named_after_that_date():
    """Day 0 with a time of day + epoch days rounded to 6 decimals used to put 2023-06-22 at
    23:59:59.9 the day before, so the epoch directory was named 2023-06-21 (Postiaukio, 18 Dec)."""
    from asbuiltbench import schedule as S
    day0 = "2023-05-25T11:55:10"          # Postiaukio: the old naming gave 2023-06-21, -07-19, -08-30
    for date in ("2023-06-22", "2023-07-20", "2023-08-31", "2023-06-01"):
        d = round(S.parse_day(date, day0), 6)                     # as epoch_days rounds it
        assert S.epoch_tag(d, day0) == date
    assert S.epoch_tags([round(S.parse_day("2023-06-22", day0), 6)], day0) == ["2023-06-22"]
