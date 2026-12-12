import math
import struct

import numpy as np
import pytest

import importlib
B = importlib.import_module("asbuiltbench.benchmark")   # the package also exports a function `benchmark`
from helpers import write_csv


def gt_row(name, gid, **kw):
    r = {"file": name + ".ply", "global_id": gid, "object_id": "0", "master_id": "0",
         "ifc_class": "IfcColumn", "modified": "False", "dx": 0, "dy": 0, "dz": 0,
         "tilt_deg": 0, "spin_z_deg": 0, "thickness_change_mm": 0}
    r.update(kw)
    return r


def det_row(name, decision="Strong", dx=0.0, dy=0.0, dz=0.0, **kw):
    r = {"element": name + ".ply", "decision": decision, "dx": dx, "dy": dy, "dz": dz}
    r.update(kw)
    return r


def score(tmp_path, gt, dets, **kw):
    g = write_csv(tmp_path / "gt.csv", gt)
    d = write_csv(tmp_path / "det.csv", dets)
    return B.benchmark(g, B.load_detections_mapped(d, None, ()), **kw)


def detail(res, name="detection"):
    return {c.name: c for c in res.categories}[name].detail


def test_stem_keeps_dots_inside_names():
    assert B._stem("/a/IfcSlab_150mm_R.C._SLAB_42_0Xx.ply") == "IfcSlab_150mm_R.C._SLAB_42_0Xx"
    assert B._stem("plain") == "plain"


def test_ramp():
    e = np.array([0.0, 0.01, 0.13, 0.25, 1.0])
    assert np.allclose(B._ramp(e, 0.01, 0.25), [1, 1, 0.5, 0, 0])
    assert np.allclose(B._ramp(e, 0.1, 0.1), [1, 1, 0, 0, 0])


def test_rotation_is_a_magnitude_in_both_loaders(tmp_path):
    p = write_csv(tmp_path / "d.csv", [{"element": "a", "detected": 1, "rotation_deg": -2.0}])
    assert B.load_detections(p)[0].rotation_deg == 2.0
    assert B.load_detections_mapped(p)[0].rotation_deg == 2.0


def test_aliases_and_labels(tmp_path):
    p = write_csv(tmp_path / "d.csv", [{"AS_DESIGNED_FILE": "/x/e1.ply", "STATUS": "Strong", "TX": "0.1"},
                                       {"AS_DESIGNED_FILE": "/x/e2.ply", "STATUS": "No detection", "TX": ""}])
    d = B.load_detections_mapped(p)
    assert [x.element for x in d] == ["e1", "e2"]
    assert [x.detected for x in d] == [True, False]
    assert d[0].dx == pytest.approx(0.1) and d[1].dx is None


def test_detection_counts_decoys_scope_and_ambiguous(tmp_path):
    gt = [gt_row("e1", "G1"), gt_row("e2", "G2"),
          gt_row("far", "G3", modified="True", dx=0.8),           # out of scope (0.5 m)
          gt_row("hidden", "G4")]                                  # ambiguous
    dets = [det_row("e1"), det_row("e2", "No detection"), det_row("far"), det_row("hidden"),
            det_row("DECOY_1"), det_row("DECOY_2", "No detection")]
    decoys = write_csv(tmp_path / "decoys.csv", [{"file": "DECOY_1.ply", "global_id": "DECOY_1"},
                                                 {"file": "DECOY_2.ply", "global_id": "DECOY_2"}])
    amb = write_csv(tmp_path / "amb.csv", [{"file": "hidden.ply", "ambiguous": "TRUE"}])
    m = detail(score(tmp_path, gt, dets, decoys_csv=decoys, ambiguous_csv=amb))
    assert (m["tp"], m["fn"], m["fp"]) == (1, 1, 1)               # e1 found, e2 missed, DECOY_1
    assert m["decoys"] == 2 and m["decoys_claimed"] == 1
    assert m["out_of_scope"] == 1 and m["out_of_scope_detected"] == 1
    assert m["ambiguous"] == 1 and m["ambiguous_claimed"] == 1
    assert m["recall"] == 0.5 and m["precision"] == 0.5


def test_unmatched_rows_count_only_when_claimed(tmp_path):
    gt = [gt_row("e1", "G1")]
    dets = [det_row("e1"), det_row("stranger", "No detection")]
    assert detail(score(tmp_path, gt, dets))["fp"] == 0
    dets = [det_row("e1"), det_row("stranger")]
    assert detail(score(tmp_path, gt, dets))["fp"] == 1


def test_decoys_not_run_are_not_scored(tmp_path):
    decoys = write_csv(tmp_path / "decoys.csv", [{"file": "DECOY_1.ply", "global_id": "DECOY_1"}])
    r = score(tmp_path, [gt_row("e1", "G1")], [det_row("e1")], decoys_csv=decoys)
    assert "decoys" not in detail(r)
    assert "NOT run on the decoys" in r.categories[0].note


def test_translation_error_and_no_skill_note(tmp_path):
    gt = [gt_row("e1", "G1", modified="True", dx=0.02), gt_row("e2", "G2")]
    good = score(tmp_path, gt, [det_row("e1", dx=0.02), det_row("e2")])
    t = {c.name: c for c in good.categories}["translation"]
    assert t.detail["mae_m"] == pytest.approx(0.0) and t.score == pytest.approx(100.0)
    bad = score(tmp_path, gt, [det_row("e1", dx=-0.05), det_row("e2", dy=0.05)])
    t = {c.name: c for c in bad.categories}["translation"]
    assert t.detail["skill"] < 0 and t.note.startswith("NO SKILL")


def test_pose_is_evaluated_at_the_truth_pivot(tmp_path):
    # Truth: rotated 90 deg about z around pivot (1,0,0), no translation of the pivot.
    gt = [gt_row("e1", "G1", modified="True", dx=0, pivot_x=1, pivot_y=0, pivot_z=0)]
    pose = {"pose_m00": 0, "pose_m01": -1, "pose_m02": 0, "pose_m03": 1,
            "pose_m10": 1, "pose_m11": 0, "pose_m12": 0, "pose_m13": -1,
            "pose_m20": 0, "pose_m21": 0, "pose_m22": 1, "pose_m23": 0}
    # The method reports the shift of the origin (1,-1,0); at the pivot the pose moves nothing.
    r = score(tmp_path, gt, [det_row("e1", dx=1.0, dy=-1.0, **pose)])
    e = r.per_element[0]
    assert e["pred_ref"] == "pivot"
    assert e["translation_error_m"] == pytest.approx(0.0, abs=1e-12)


def test_deviation_flagging(tmp_path):
    gt = [gt_row("a", "A", modified="True", dx=0.05), gt_row("b", "B")]
    r = score(tmp_path, gt, [det_row("a", dx=0.05), det_row("b", dx=0.03)])
    d = detail(r, "deviation_flagging")
    assert (d["tp"], d["fp"], d["fn"], d["tn"]) == (1, 1, 0, 0)


def write_binary_ply(path, xyz, ids, kind="float32"):
    head = ("ply\nformat binary_little_endian 1.0\nelement vertex %d\n"
            "property %s x\nproperty %s y\nproperty %s z\nproperty int32 object_id\nend_header\n"
            % (len(xyz), kind, kind, kind))
    with open(path, "wb") as fh:
        fh.write(head.encode())
        for p, i in zip(xyz, ids):
            fh.write(struct.pack("<fffi", *p, i))


def test_read_point_cloud_float32_and_ascii(tmp_path):
    xyz = np.array([[0, 0, 0], [1, 2, 3]], dtype=float)
    write_binary_ply(tmp_path / "b.ply", xyz, [5, 7])
    p, i = B._read_point_cloud(str(tmp_path / "b.ply"), "object_id")
    assert np.allclose(p, xyz) and list(i) == [5, 7]
    (tmp_path / "a.ply").write_text("ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\n"
                                    "property float y\nproperty float z\nend_header\n0 0 0\n1 2 3\n")
    p, i = B._read_point_cloud(str(tmp_path / "a.ply"), "object_id")
    assert np.allclose(p, xyz) and i is None


def test_point_iou(tmp_path):
    g = np.mgrid[0:1:0.05, 0:1:0.05].reshape(2, -1).T
    own = np.c_[g, np.zeros(len(g))]
    other = own + [0, 0, 1.0]
    write_binary_ply(tmp_path / "merged.ply", np.r_[own, other], [3] * len(own) + [4] * len(other))
    # method claims all own points plus half of the neighbour's
    write_binary_ply(tmp_path / "pred.ply", np.r_[own, other[: len(other) // 2]], [0] * (len(own) + len(other) // 2))
    gt = [gt_row("e1", "G1", object_id="3", master_id="3")]
    dets = [det_row("e1", points_file="pred.ply")]
    r = score(tmp_path, gt, dets)
    r = B.add_point_iou(r, str(tmp_path / "merged.ply"), B.load_detections_mapped(str(tmp_path / "det.csv")),
                        points_root=str(tmp_path))
    e = r.per_element[0]
    assert e["point_recall"] == pytest.approx(1.0)
    assert e["point_precision"] == pytest.approx(len(own) / (len(own) + len(other) // 2))
    assert e["top_contaminant_id"] == 4
    assert {c.name: c for c in r.categories}["point_labelling"].applicable
