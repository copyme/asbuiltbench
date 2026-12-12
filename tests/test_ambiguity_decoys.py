import numpy as np

from asbuiltbench import ambiguity as A
from asbuiltbench import decoys as D
from helpers import BOX_FACES, box_vertices, write_csv


def test_winding_inside_outside_and_chunking():
    tris = A._triangles(box_vertices((0, 0, 0), (1, 1, 1)), BOX_FACES)
    S = np.array([[0.5, 0.5, 0.5], [2, 2, 2]] * 600)
    w = A._winding(tris, S)
    assert np.allclose(w[:2], [1, 0], atol=1e-9)
    full = np.concatenate([A._winding(tris, S[i:i + 1]) for i in range(4)])
    assert np.allclose(w[:4], full)


def test_samples_cover_the_whole_face():
    V = box_vertices((0, 0, 0), (10, 10, 1))
    face = A._faces_of(V, BOX_FACES)[0]
    S = A._samples(face, 0.05, 500)
    assert len(S) == 500
    P = face[6]                                   # fan triangles (P0,P1,P2) and (P0,P2,P3)
    side = np.cross(P[2] - P[0], S - P[0]) @ face[0]
    assert (side > 0).any() and (side < 0).any()  # both triangles sampled, not only the first


def test_ambiguous_duplicate_vs_separate(tmp_path):
    a = box_vertices((0, 0, 0), (1, 1, 1))
    for name, v in (("A", a), ("Adup", a), ("Far", a + [5, 0, 0])):
        D.write_ply(str(tmp_path / f"{name}.ply"), v, BOX_FACES)
    gt = write_csv(tmp_path / "gt.csv", [{"file": f"{n}.ply", "global_id": n, "object_id": i,
                                          "ifc_class": "IfcColumn"} for i, n in enumerate(("A", "Adup", "Far"))])
    out = A.compute(gt, str(tmp_path / "amb.csv"), design_dir=str(tmp_path))
    import csv
    flags = {r["file"]: r["ambiguous"] for r in csv.DictReader(open(out))}
    assert flags == {"A.ply": "1", "Adup.ply": "1", "Far.ply": "0"}


def test_ply_roundtrip(tmp_path):
    v = box_vertices((0, 0, 0), (1, 2, 3))
    D.write_ply(str(tmp_path / "b.ply"), v, BOX_FACES, comments=["x"])
    V, F = D.read_ply(str(tmp_path / "b.ply"))
    assert np.allclose(V, v) and F == BOX_FACES


def test_decoys_avoid_same_class_lookalikes(tmp_path):
    src = box_vertices((0, 0, 0), (0.4, 0.4, 3))
    D.write_ply(str(tmp_path / "col.ply"), src, BOX_FACES)
    gt = write_csv(tmp_path / "gt.csv", [{"file": "col.ply", "global_id": "C", "ifc_class": "IfcColumn",
                                          "as_built_path": str(tmp_path / "col.ply"),
                                          "as_designed_path": str(tmp_path / "col.ply")}])
    out = D.make_decoys(gt, str(tmp_path / "dec"), n=10, seed=1)
    import csv
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 10
    for r in rows:
        assert 1.0 <= float(r["offset_m"]) <= 3.0
        V, _ = D.read_ply(str(tmp_path / "dec" / r["file"]))
        assert np.linalg.norm(V.mean(0) - src.mean(0)) >= 0.5
