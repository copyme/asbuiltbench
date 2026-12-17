"""B4: context scene parts occlude and return points but are not in the ground truth."""
import csv
import os
import shutil

import numpy as np
import pytest

from asbuiltbench import clutter as C
from asbuiltbench import decoys as D
from asbuiltbench import planning as P
from asbuiltbench import scanning as S
from helpers import BOX_FACES, box_vertices

STATION = (2.0, 5.0, 1.5)
WALL = ((8.0, 2.0, 0.0), (8.25, 8.0, 3.0))


def _parts(d, boxes):
    os.makedirs(d, exist_ok=True)
    for name, (lo, hi) in boxes.items():
        D.write_ply(os.path.join(d, name + ".ply"), box_vertices(lo, hi), BOX_FACES)
    return str(d)


@pytest.fixture
def scene(tmp_path):
    model = _parts(tmp_path / "model", {"IfcSlab_floor": ((-1, -1, -0.3), (11, 11, 0.0)),
                                        "IfcWall_target": WALL})
    ctx = _parts(tmp_path / "ctx", {"IfcWall_partition": ((4.0, 4.5, 0.0), (4.2, 5.5, 2.8))})
    return model, ctx


def _campaign(tmp_path, model, ctx_dirs, job):
    return S.ScanCampaign(sceneparts_dir=model, workspace_dir=str(tmp_path / "ws"), job_name=job,
                          positions=[S.ScanPosition("outdoor_000", *STATION, placement="outdoor")],
                          context_dirs=ctx_dirs, density="preview", progress=False)


def test_scene_lists_context_apart_from_ground_truth(tmp_path, scene):
    model, ctx = scene
    c = _campaign(tmp_path, model, [ctx], "ctx")
    c.plan()
    c.write_scene()
    sd = os.path.dirname(c.scene_path)
    xml = open(c.scene_path).read()
    assert f'<part id="{S.CONTEXT_ID_BASE}">' in xml
    ctx_rows = list(csv.DictReader(open(os.path.join(sd, "context.csv"))))
    assert [r["file"] for r in ctx_rows] == ["IfcWall_partition.obj"]
    gt = list(csv.DictReader(open(os.path.join(sd, "ground_truth.csv"))))
    assert sorted(r["file"] for r in gt) == ["IfcSlab_floor.obj", "IfcWall_target.obj"]
    assert all(int(r["object_id"]) < S.CONTEXT_ID_BASE for r in gt)
    # rewriting without context removes the table
    c2 = _campaign(tmp_path, model, [], "ctx")
    c2.plan()
    c2.write_scene()
    assert not os.path.exists(os.path.join(sd, "context.csv"))


def test_context_occludes_in_plan_occupancy(tmp_path, scene):
    model, ctx = scene
    a = P.build_occupancy(model, progress=False)
    b = P.build_occupancy(model, progress=False, extra_dirs=[ctx])
    assert b.grid.sum() > a.grid.sum()
    assert b.occupied_at(np.array([[4.1, 5.0, 1.5]]))[0] and not a.occupied_at(np.array([[4.1, 5.0, 1.5]]))[0]


def test_station_inside_context_is_refused(tmp_path, scene):
    model, ctx = scene
    c = S.ScanCampaign(sceneparts_dir=model, workspace_dir=str(tmp_path / "ws"),
                       positions=[S.ScanPosition("st", 4.1, 5.0, 1.5, placement="indoor")],
                       context_dirs=[ctx], progress=False)
    with pytest.raises(S.StationInsideSolidError):
        c.plan()


def test_clutter_is_placed_clear_of_stations_and_geometry(tmp_path, scene):
    model, _ = scene
    out = tmp_path / "clutter"
    rows = C.make_clutter(model, str(out), stations=[STATION], density=10, seed=3)
    assert rows and os.path.exists(out / "elements.csv")
    for r in rows:
        assert np.hypot(r["x"] - STATION[0], r["y"] - STATION[1]) >= 1.5
    occ = P.build_occupancy(model, progress=False)
    from asbuiltbench.solids import SolidIndex
    si = SolidIndex.from_parts(str(out))
    assert not si.inside(np.array([STATION])).any()
    # nothing placed inside the wall
    assert not any(8.0 - 0.6 < r["x"] < 8.25 + 0.6 and 2 < r["y"] < 8 for r in rows if r["name"] != "scaffold")
    again = C.make_clutter(model, str(tmp_path / "c2"), stations=[STATION], density=10, seed=3)
    assert [r["global_id"] for r in again] == [r["global_id"] for r in rows]  # seeded


@pytest.mark.skipif(shutil.which("helios") is None, reason="HELIOS++ not on PATH")
def test_context_box_reduces_wall_points_and_keeps_its_own_ids(tmp_path, scene):
    model, ctx = scene

    def run(ctx_dirs, job):
        c = _campaign(tmp_path, model, ctx_dirs, job)
        c.plan()
        c.write_scene()
        c.write_survey()
        c.run()
        files = c.collect(binary=False)
        ppo = next(f for f in files if f.endswith("_points_per_object.csv"))
        counts = {r["global_id"] or r["object_id"]: int(r["n_points"]) for r in csv.DictReader(open(ppo))}
        by_file = {r["file"]: int(r["object_id"]) for r in csv.DictReader(
            open(os.path.join(os.path.dirname(c.scene_path), "ground_truth.csv")))}
        merged = next(f for f in files if f.endswith("_merged.ply"))
        return c, counts, by_file, files, merged

    _, base, ids0, _, _ = run([], "noctx")
    c, with_ctx, ids1, files, merged = run([ctx], "withctx")
    wall0 = base[str(ids0["IfcWall_target.obj"])]
    wall1 = with_ctx[str(ids1["IfcWall_target.obj"])]
    assert 0 < wall1 < 0.8 * wall0, (wall0, wall1)   # partly hidden, still labelled

    from asbuiltbench.benchmark import _read_point_cloud
    _, labels = _read_point_cloud(merged, "object_id")
    ctx_ids = set(np.unique(labels[labels >= S.CONTEXT_ID_BASE]).tolist())
    assert ctx_ids == {S.CONTEXT_ID_BASE}
    gt_ids = {int(r["object_id"]) for r in csv.DictReader(
        open(os.path.join(os.path.dirname(c.scene_path), "ground_truth.csv")))}
    assert not ctx_ids & gt_ids
    pc = next(f for f in files if f.endswith("_points_per_context.csv"))
    row = next(csv.DictReader(open(pc)))
    assert int(row["context_id"]) == S.CONTEXT_ID_BASE and int(row["n_points"]) > 0
