"""B6: E57 (real scans with poses) to PLY + stations, streamed in chunks."""
import math
import os

import numpy as np
import pytest

pye57 = pytest.importorskip("pye57")

from asbuiltbench import e57 as E
from asbuiltbench.benchmark import _read_point_cloud

T0 = np.array([525773.25, 181048.5, 11.8])          # projected-grid sized: must survive exactly
Q0 = [math.cos(math.pi / 6), 0.0, 0.0, math.sin(math.pi / 6)]   # 60 deg about z
T1 = np.array([525760.0, 181100.0, 11.7])


def _scan(n, seed, invalid_every=0):
    rng = np.random.default_rng(seed)
    d = {"cartesianX": rng.uniform(-20, 20, n), "cartesianY": rng.uniform(-20, 20, n),
         "cartesianZ": rng.uniform(-2, 5, n), "intensity": rng.uniform(0, 1, n).astype(np.float32),
         "colorRed": rng.integers(0, 256, n).astype(np.uint8),
         "colorGreen": rng.integers(0, 256, n).astype(np.uint8),
         "colorBlue": rng.integers(0, 256, n).astype(np.uint8)}
    if invalid_every:
        d["cartesianInvalidState"] = (np.arange(n) % invalid_every == 0).astype(np.int8)
    return d


@pytest.fixture
def e57file(tmp_path):
    path = str(tmp_path / "two.e57")
    w = pye57.E57(path, mode="w")
    a, b = _scan(5003, 1, invalid_every=10), _scan(2500, 2)
    w.write_scan_raw(a, name="station A", rotation=Q0, translation=T0)
    w.write_scan_raw(b, name="B", rotation=[1.0, 0, 0, 0], translation=T1)
    w.close()
    return path, a, b


def _expected(d, q, t):
    P = np.column_stack([d["cartesianX"], d["cartesianY"], d["cartesianZ"]])
    if "cartesianInvalidState" in d:
        P = P[d["cartesianInvalidState"] == 0]
    return pye57.E57.to_global(P, np.array(q), np.array(t))


def test_quaternion_matches_pye57():
    from pyquaternion import Quaternion
    assert np.allclose(E.quaternion_matrix(Q0), Quaternion(Q0).rotation_matrix)


def test_merged_ply_applies_each_pose_drops_invalid_and_streams(e57file, tmp_path):
    path, a, b = e57file
    out = str(tmp_path / "scans.ply")
    written, st_path, stations = E.convert_e57(path, out, chunk=777)       # many small chunks
    assert written == [out]
    xyz, scan = _read_point_cloud(out, "scan_index")
    ea, eb = _expected(a, Q0, T0), _expected(b, [1, 0, 0, 0], T1)
    assert len(xyz) == len(ea) + len(eb) == 4502 + 2500
    assert np.allclose(xyz[scan == 0], ea, atol=1e-9) and np.allclose(xyz[scan == 1], eb, atol=1e-9)
    assert [s.n_points for s in stations] == [4502, 2500]
    lines = [l.split() for l in open(st_path) if not l.startswith("#")]
    assert lines[0][0] == "station_A" and np.allclose([float(v) for v in lines[0][1:4]], T0)
    assert lines[1][0] == "B"


def test_stations_file_reads_as_scan_positions(e57file, tmp_path):
    from asbuiltbench.scanning import _read_positions
    path, _, _ = e57file
    _, st_path, _ = E.convert_e57(path, str(tmp_path / "s.ply"))
    pos = _read_positions(st_path, 1.5)
    assert [p.name for p in pos] == ["station_A", "B"] and pos[0].placement == ""
    assert (pos[1].x, pos[1].y, pos[1].z) == pytest.approx(tuple(T1))


def test_per_scan_shift_stride_and_attributes(e57file, tmp_path):
    path, a, _ = e57file
    shift = (525000.0, 181000.0, 0.0)
    written, st_path, st = E.convert_e57(path, str(tmp_path / "s.ply"), per_scan=True, stride=3,
                                         shift=shift, chunk=1000)
    assert [w.rsplit("_", 1)[-1] for w in written] == ["A.ply", "B.ply"]
    xyz, _ = _read_point_cloud(written[0], None)
    ea = _expected(a, Q0, T0)
    valid_idx = np.flatnonzero(a["cartesianInvalidState"] == 0)
    keep = (valid_idx % 3) == 0                       # stride counts raw points, then invalid dropped
    assert np.allclose(xyz, ea[keep] - shift, atol=1e-9)
    assert st[0].x == pytest.approx(T0[0] - shift[0])
    head = open(written[0], "rb").read(2000).decode("latin1")
    for prop in ("property float intensity", "property uchar red", "property int scan_index"):
        assert prop in head
    assert "shift 525000.000000 181000.000000 0.000000" in head


@pytest.fixture
def corrupt_e57(tmp_path):
    """Three scans; one byte flipped in the middle of the (large) middle scan's binary data, so
    libE57Format's page checksum fails while reading it -- like ConSLAM epoch 1."""
    path = str(tmp_path / "corrupt.e57")
    w = pye57.E57(path, mode="w")
    a, b, c = _scan(3000, 1), _scan(300_000, 2), _scan(2000, 3)
    w.write_scan_raw(a, name="A", rotation=[1.0, 0, 0, 0], translation=T0)
    w.write_scan_raw(b, name="B", rotation=[1.0, 0, 0, 0], translation=T1)
    w.write_scan_raw(c, name="C", rotation=[1.0, 0, 0, 0], translation=T0 + 1.0)
    w.close()
    size = os.path.getsize(path)
    with open(path, "r+b") as fh:            # the middle of the file lies inside scan B's data
        fh.seek(size // 2)
        byte = fh.read(1)
        fh.seek(size // 2)
        fh.write(bytes([byte[0] ^ 0xFF]))
    return path, a, c


def test_unreadable_scan_is_dropped_whole_and_the_rest_converted(corrupt_e57, tmp_path):
    path, a, c = corrupt_e57
    out = str(tmp_path / "scans.ply")
    written, st_path, st = E.convert_e57(path, out, chunk=5000)
    assert [s.skipped != "" for s in st] == [False, True, False]
    assert "checksum" in st[1].skipped and st[1].n_points == 0
    xyz, scan = _read_point_cloud(out, "scan_index")
    ea, ec = _expected(a, [1, 0, 0, 0], T0), _expected(c, [1, 0, 0, 0], T0 + 1.0)
    assert len(xyz) == len(ea) + len(ec)          # nothing of B left in the PLY
    assert set(np.unique(scan)) == {0, 2}          # scan_index keeps the file position
    assert np.allclose(xyz[scan == 0], ea, atol=1e-9) and np.allclose(xyz[scan == 2], ec, atol=1e-9)
    lines = [l.split() for l in open(st_path) if not l.startswith("#")]
    assert [l[0] for l in lines] == ["A", "C"]
    assert any(l.startswith("# skipped B ") for l in open(st_path))


def test_unreadable_scan_per_scan_and_strict(corrupt_e57, tmp_path):
    path, _, _ = corrupt_e57
    written, _, st = E.convert_e57(path, str(tmp_path / "s.ply"), per_scan=True, chunk=5000)
    assert [os.path.basename(w) for w in written] == ["s_A.ply", "s_C.ply"]
    assert not os.path.exists(str(tmp_path / "s_B.ply"))
    from pye57.libe57 import E57Exception
    with pytest.raises(E57Exception):
        E.convert_e57(path, str(tmp_path / "t.ply"), strict=True, chunk=5000)


def test_zero_range_placeholders_are_dropped(tmp_path):
    """Valid-flagged points at range 0 (no return; ConSLAM has ~9 % per scan) must not pile up at
    the station."""
    d = _scan(1000, 5)
    for k in ("cartesianX", "cartesianY", "cartesianZ"):
        d[k][::4] = 0.0                                   # 250 placeholders at the scanner origin
    path = str(tmp_path / "z.e57")
    w = pye57.E57(path, mode="w")
    w.write_scan_raw(d, name="Z", rotation=[1.0, 0, 0, 0], translation=T1)
    w.close()
    out = str(tmp_path / "z.ply")
    _, _, st = E.convert_e57(path, out)
    xyz, _ = _read_point_cloud(out, None)
    assert len(xyz) == 750 and st[0].n_points == 750 and st[0].n_zero_range == 250
    assert np.min(np.linalg.norm(xyz - T1, axis=1)) > 1e-6     # nothing left at the station
