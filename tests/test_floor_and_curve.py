"""B2: second headline at a stated observability floor. B3: curve and class table use scored elements."""
import csv
import importlib

import pytest

B = importlib.import_module("asbuiltbench.benchmark")
from asbuiltbench import decoys as D
from helpers import BOX_FACES, box_vertices, write_csv
from test_benchmark import det_row, detail, gt_row


def _scene(tmp_path, design_dir=None):
    gt = [gt_row(n, n, object_id=str(i), master_id=str(i),
                 as_designed_path=str(design_dir / f"{n}.ply") if design_dir else "")
          for i, n in enumerate(("sparse", "mid", "dense"))]
    ppo = write_csv(tmp_path / "ppo.csv", [{"global_id": n, "n_points": k} for n, k in
                                           (("sparse", 10), ("mid", 500), ("dense", 5000))])
    g = write_csv(tmp_path / "gt.csv", gt)
    d = write_csv(tmp_path / "det.csv", [det_row("sparse", "No detection"), det_row("mid"), det_row("dense")])
    return g, B.load_detections_mapped(d, None, ()), ppo


def test_floor_adds_a_second_headline(tmp_path):
    g, dets, ppo = _scene(tmp_path)
    res = B.benchmark(g, dets, ppo)
    d = detail(res)
    assert d["recall"] == pytest.approx(2 / 3)                 # unchanged headline, floor 1
    assert d["recall_at_floor"] == pytest.approx(1.0)          # >= 200 points
    assert d["n_at_floor"] == 2 and d["below_floor"] == 1 and d["report_floor_points"] == 200
    assert res.meta["report_floor_points"] == 200
    assert res.meta["recall_at_floor_200"] == 1.0
    assert res.meta["recall_all_with_points"] == pytest.approx(2 / 3)
    out = B.write_report(res, str(tmp_path / "r"), xlsx=False)
    text = open(out[0]).read()
    assert "recall_at_floor=1" in text and "report_floor_points,200" in text


def test_floor_changes_no_score(tmp_path):
    g, dets, ppo = _scene(tmp_path)
    a = B.benchmark(g, dets, ppo, report_floor=200)
    b = B.benchmark(g, dets, ppo, report_floor=1000)
    assert [c.score for c in a.categories] == [c.score for c in b.categories]
    assert detail(b)["recall_at_floor"] == 1.0 and detail(b)["n_at_floor"] == 1


def test_density_floor(tmp_path):
    dd = tmp_path / "design"
    dd.mkdir()
    # 10 points on 6 m2, 500 on 6 m2 (83/m2), 5000 on a 1000 m2 slab-like box (~4.6/m2)
    sizes = {"sparse": (1, 1, 1), "mid": (1, 1, 1), "dense": (20, 20, 0.5)}
    for n, (x, y, z) in sizes.items():
        D.write_ply(str(dd / f"{n}.ply"), box_vertices((0, 0, 0), (x, y, z)), BOX_FACES)
    g, dets, ppo = _scene(tmp_path, dd)
    res = B.benchmark(g, dets, ppo, report_density_floor=50.0)
    per = {r["global_id"]: r for r in res.per_element}
    assert per["sparse"]["design_area_m2"] == pytest.approx(6.0)
    assert per["dense"]["design_area_m2"] == pytest.approx(2 * 400 + 4 * 20 * 0.5)
    assert per["mid"]["points_per_m2"] == pytest.approx(500 / 6, rel=1e-3)
    d = detail(res)
    assert d["n_at_density_floor"] == 1 and d["recall_at_density_floor"] == 1.0
    assert res.meta["recall_at_density_floor_50"] == 1.0
    # still the raw floor by default, and no area work unless asked
    assert "design_area_m2" not in B.benchmark(g, dets, ppo).per_element[0]


def test_curve_bins_only_scored_and_counts_excluded(tmp_path):
    gt = [gt_row("a", "a", object_id="0"), gt_row("b", "b", object_id="1"),
          gt_row("c", "c", object_id="2", dx=2.0)]           # c moved 2 m: out of scope
    ppo = write_csv(tmp_path / "ppo.csv", [{"global_id": n, "n_points": 300} for n in "abc"])
    amb = write_csv(tmp_path / "amb.csv", [{"file": "b.ply", "global_id": "b", "ambiguous": 1}])
    g = write_csv(tmp_path / "gt.csv", gt)
    d = write_csv(tmp_path / "det.csv", [det_row("a"), det_row("b", "No detection"), det_row("c", "No detection")])
    res = B.benchmark(g, B.load_detections_mapped(d, None, ()), ppo, ambiguous_csv=amb)
    curve = B.detectability_curve(res)
    assert len(curve) == 1
    assert curve[0]["n_elements"] == 1 and curve[0]["recall"] == 1.0 and curve[0]["n_excluded"] == 2
    assert detail(res)["recall"] == 1.0                     # same population as the curve


def test_class_table_has_no_fake_precision(tmp_path):
    g, dets, ppo = _scene(tmp_path)
    rows = B.class_breakdown(B.benchmark(g, dets, ppo))
    assert "precision" not in rows[0] and "detection_score" not in rows[0]
    assert rows[0]["recall"] == pytest.approx(0.6667, abs=1e-4)
