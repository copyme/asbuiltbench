"""E57 point clouds (real scans) to PLY plus a stations file.

Why
---
Real TLS deliveries come as E57: several scans in one file, each stored in its own scanner frame
with a pose (rotation + translation) into the project frame. The benchmark and the detectors
read PLY, and ODetect wants the station positions (``--scanner_positions``) in the same
``name x y z`` format ``plan`` writes. This converts one to the other, so real scans run through
the same pipeline as the simulated ones.

What
----
* every scan's points are moved into the common frame with that scan's own pose
  (``p = R p_local + t``; scans without a pose are taken as already global);
* points flagged invalid (``cartesianInvalidState`` != 0) are dropped, and so are no-return
  placeholders stored as VALID points at range 0 (exactly at the scanner origin: about 9 % of every
  ConSLAM scan -- they used to pile up at each station position); scans stored in spherical
  coordinates only are converted;
* the files are read and written in chunks (``--chunk`` points at a time), never whole: the
  ConSLAM E57 files are 7-21 GB;
* output: one merged binary PLY (``x y z`` double, ``intensity`` float when present,
  ``red green blue`` uchar when present, ``scan_index`` int) -- or one PLY per scan with
  ``--per-scan`` -- and ``<base>_stations.txt`` with each scan's origin in the common frame;
* ``--shift X Y Z`` subtracts a fixed offset from every point and station (projected grid
  coordinates such as 525,773 m are kept exactly in doubles either way; the shift is recorded
  in the PLY header and the stations file); ``--stride N`` keeps every N-th point;
* a scan whose data cannot be read (a corrupt page: libE57Format's checksum test fails) is
  dropped WHOLE -- its partial points are cut back out of the PLY -- and listed as a ``#`` comment
  in the stations file; the other scans are converted as usual (ConSLAM epoch 1 has corrupt pages
  in one scan, and used to lose all of its scans). ``--strict`` fails instead. ``scan_index``
  stays the scan's position in the file, so it may skip a value.

    python -m asbuiltbench e57 scans.e57 -o real/scans.ply [--per-scan] [--stride 4]
"""
from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass
from typing import BinaryIO, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["E57Station", "convert_e57", "quaternion_matrix"]

#: Width the vertex count is padded to in the PLY header: the count is only known at the end
#: (invalid points are dropped), and it is written back in place.
_COUNT_WIDTH = 20


@dataclass
class E57Station:
    name: str
    x: float
    y: float
    z: float
    n_points: int = 0
    has_pose: bool = True
    n_zero_range: int = 0   # valid-flagged points at range 0 (no return), dropped
    skipped: str = ""       # non-empty: the scan's data could not be read (reason); no points written


def quaternion_matrix(q: Sequence[float]) -> np.ndarray:
    """Rotation matrix of an E57 quaternion (w, x, y, z); normalised first."""
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _scan_name(header, i: int) -> str:
    name = ""
    try:
        name = str(header.node["name"].value())
    except Exception:
        pass
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")
    return name or f"scan_{i:03d}"


def _pose(header) -> Tuple[np.ndarray, np.ndarray, bool]:
    try:
        if not header.has_pose():
            return np.eye(3), np.zeros(3), False
    except Exception:
        pass
    try:
        R = quaternion_matrix(header.rotation)
        t = np.asarray(header.translation, dtype=float)
        return R, t, True
    except Exception:
        return np.eye(3), np.zeros(3), False


def _limits(header, key: str) -> Optional[Tuple[float, float]]:
    """``colorLimits`` / ``intensityLimits`` minimum and maximum, if the file states them."""
    try:
        node = header.node[key]
        lo = node[{"colorLimits": "colorRedMinimum", "intensityLimits": "intensityMinimum"}[key]].value()
        hi = node[{"colorLimits": "colorRedMaximum", "intensityLimits": "intensityMaximum"}[key]].value()
        return float(lo), float(hi)
    except Exception:
        return None


class _PlyWriter:
    """Binary little-endian PLY written in chunks; the vertex count is patched in at the end."""

    def __init__(self, path: str, intensity: bool, colour: bool, comments: Sequence[str]):
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        self.path = path
        self.fh: BinaryIO = open(path, "wb")
        fields = [("x", "<f8"), ("y", "<f8"), ("z", "<f8")]
        props = ["property double x", "property double y", "property double z"]
        if intensity:
            fields.append(("intensity", "<f4")); props.append("property float intensity")
        if colour:
            for c in ("red", "green", "blue"):
                fields.append((c, "u1")); props.append(f"property uchar {c}")
        fields.append(("scan_index", "<i4")); props.append("property int scan_index")
        self.dtype = np.dtype(fields)
        head = ["ply", "format binary_little_endian 1.0"] + [f"comment {c}" for c in comments]
        head.append("element vertex ")
        text = "\n".join(head)
        self.fh.write(text.encode("ascii"))
        self.count_at = self.fh.tell()
        self.fh.write(("0".ljust(_COUNT_WIDTH) + "\n" + "\n".join(props) + "\nend_header\n").encode("ascii"))
        self.n = 0

    def write(self, cols: Dict[str, np.ndarray]) -> None:
        n = len(cols["x"])
        if not n:
            return
        rec = np.empty(n, dtype=self.dtype)
        for k in self.dtype.names:
            rec[k] = cols[k]
        self.fh.write(rec.tobytes())
        self.n += n

    def mark(self) -> Tuple[int, int]:
        """Current end of data and point count, for :meth:`rollback`."""
        return self.fh.tell(), self.n

    def rollback(self, mark: Tuple[int, int]) -> None:
        """Cut everything written since ``mark`` (a scan that failed half way)."""
        self.fh.seek(mark[0])
        self.fh.truncate()
        self.n = mark[1]

    def discard(self) -> None:
        """Close and delete the file (a per-scan PLY whose scan could not be read)."""
        self.fh.close()
        os.remove(self.path)

    def close(self) -> str:
        self.fh.seek(self.count_at)
        self.fh.write(str(self.n).ljust(_COUNT_WIDTH).encode("ascii"))
        self.fh.close()
        return self.path


def _chunks(e57, header, fields: List[str], chunk: int):
    """Yield dicts of field arrays, ``chunk`` points at a time (pye57's streaming reader)."""
    data, buffers = e57.make_buffers(fields, chunk)
    reader = header.points.reader(buffers)
    try:
        while True:
            n = reader.read()
            if n <= 0:
                break
            yield {f: data[f][:n].copy() for f in fields}
    finally:
        reader.close()


def convert_e57(
    path: str,
    out_ply: str,
    per_scan: bool = False,
    stride: int = 1,
    shift: Sequence[float] = (0.0, 0.0, 0.0),
    chunk: int = 2_000_000,
    scans: Optional[Sequence[int]] = None,
    progress: Optional[bool] = None,
    strict: bool = False,
) -> Tuple[List[str], str, List[E57Station]]:
    """Convert ``path`` to PLY; returns (written PLYs, stations file, stations).

    A scan whose data cannot be read is dropped whole and returned with ``skipped`` set (and
    written as a comment in the stations file); with ``strict`` the read error is raised.
    """
    import pye57
    from pye57.libe57 import E57Exception

    from .progress import Progress

    e = pye57.E57(path)
    idx = list(range(e.scan_count)) if scans is None else list(scans)
    headers = [e.get_header(i) for i in idx]
    fields_all = [set(h.point_fields) for h in headers]
    has_int = any("intensity" in f for f in fields_all)
    has_rgb = any({"colorRed", "colorGreen", "colorBlue"} <= f for f in fields_all)
    shift = np.asarray(shift, dtype=float)
    base = os.path.splitext(out_ply)[0]
    common = [f"source {os.path.basename(path)}",
              f"converted by asbuiltbench e57; per-scan poses applied (p = R p_local + t)",
              f"shift {shift[0]:.6f} {shift[1]:.6f} {shift[2]:.6f} subtracted from every point",
              f"stride {stride}"]

    stations: List[E57Station] = []
    written: List[str] = []
    merged = None if per_scan else _PlyWriter(out_ply, has_int, has_rgb, common)
    total = sum(h.point_count for h in headers)
    with Progress(total, "e57", enabled=progress) as bar:
        for k, i in enumerate(idx):
            h = e.get_header(i)      # from the CURRENT reader (it is replaced after a read error)
            name = _scan_name(h, i)
            R, t, posed = _pose(h)
            org = t - shift
            st = E57Station(name, float(org[0]), float(org[1]), float(org[2]), 0, posed)
            stations.append(st)
            f = set(h.point_fields)
            cart = {"cartesianX", "cartesianY", "cartesianZ"} <= f
            sph = {"sphericalRange", "sphericalAzimuth", "sphericalElevation"} <= f
            if not (cart or sph):
                raise ValueError(f"{path}: scan {i} has neither cartesian nor spherical coordinates")
            want = (["cartesianX", "cartesianY", "cartesianZ"] if cart
                    else ["sphericalRange", "sphericalAzimuth", "sphericalElevation"])
            invalid = "cartesianInvalidState" if cart else "sphericalInvalidState"
            if invalid in f:
                want.append(invalid)
            if "intensity" in f:
                want.append("intensity")
            rgb = {"colorRed", "colorGreen", "colorBlue"} <= f
            if rgb:
                want += ["colorRed", "colorGreen", "colorBlue"]
            climits = _limits(h, "colorLimits")
            w = (_PlyWriter(f"{base}_{name}.ply", has_int, has_rgb,
                            common + [f"scan {i} {name}"]) if per_scan else merged)
            seen = 0
            mark = w.mark()
            try:
                for c in _chunks(e, h, want, chunk):
                    n = len(c[want[0]])
                    keep = np.ones(n, dtype=bool)
                    if invalid in c:
                        keep &= c[invalid] == 0
                    if stride > 1:
                        keep &= ((np.arange(n) + seen) % stride) == 0
                    # no-return placeholders flagged valid: range 0 = exactly the scanner origin
                    # (counted after the stride, so the count is what leaves the output)
                    zero = ((c["sphericalRange"] <= 0) if not cart else
                            ((c["cartesianX"] == 0) & (c["cartesianY"] == 0) & (c["cartesianZ"] == 0)))
                    st.n_zero_range += int((keep & zero).sum())
                    keep &= ~zero
                    seen += n
                    bar.update(n)
                    if cart:
                        P = np.column_stack([c["cartesianX"][keep], c["cartesianY"][keep],
                                             c["cartesianZ"][keep]]).astype(float)
                    else:
                        r = c["sphericalRange"][keep].astype(float)
                        az = c["sphericalAzimuth"][keep].astype(float)
                        el = c["sphericalElevation"][keep].astype(float)
                        P = np.column_stack([r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az),
                                             r * np.sin(el)])
                    G = P @ R.T + (t - shift)
                    cols = {"x": G[:, 0], "y": G[:, 1], "z": G[:, 2],
                            "scan_index": np.full(len(G), k, dtype=np.int32)}
                    if has_int:
                        cols["intensity"] = (c["intensity"][keep].astype(np.float32) if "intensity" in c
                                             else np.zeros(len(G), np.float32))
                    if has_rgb:
                        for src, dst in (("colorRed", "red"), ("colorGreen", "green"), ("colorBlue", "blue")):
                            if rgb:
                                v = c[src][keep].astype(float)
                                if climits and climits[1] > climits[0] and climits != (0.0, 255.0):
                                    v = (v - climits[0]) / (climits[1] - climits[0]) * 255.0
                                cols[dst] = np.clip(np.rint(v), 0, 255).astype(np.uint8)
                            else:
                                cols[dst] = np.zeros(len(G), np.uint8)
                    w.write(cols)
                    st.n_points += len(G)
            except E57Exception as err:
                if strict:
                    raise
                reason = str(err).splitlines()[0] if str(err) else type(err).__name__
                st.skipped, st.n_points, st.n_zero_range = reason, 0, 0
                if per_scan:
                    w.discard()
                else:
                    w.rollback(mark)
                print(f"WARNING: scan {i} ({name}) unreadable ({reason}): dropped, the other scans go on",
                      flush=True)
                e = pye57.E57(path)       # a fresh reader: do not trust the state after the error
                continue
            if per_scan:
                written.append(w.close())
    if merged is not None:
        written.append(merged.close())

    st_path = base + "_stations.txt"
    with open(st_path, "w") as fh:
        fh.write(f"# scan stations of {os.path.basename(path)} (each scan's pose origin, common frame)\n")
        fh.write(f"# shift {shift[0]:.6f} {shift[1]:.6f} {shift[2]:.6f} subtracted\n")
        fh.write("# name x y z\n")
        for s in stations:
            if s.skipped:     # no points from it: not a station of this cloud (a comment, for the record)
                fh.write(f"# skipped {s.name} {s.x:.4f} {s.y:.4f} {s.z:.4f}   (unreadable E57 data: {s.skipped})\n")
                continue
            note = "" if s.has_pose else "   # no pose in the file: origin assumed"
            fh.write(f"{s.name} {s.x:.4f} {s.y:.4f} {s.z:.4f}{note}\n")
    return written, st_path, stations


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python -m asbuiltbench e57",
                                description="Convert an E57 file (real scans with poses) to PLY + a stations file.")
    p.add_argument("e57")
    p.add_argument("-o", "--output", required=True, help="PLY path (merged), or base name with --per-scan")
    p.add_argument("--per-scan", action="store_true", help="one PLY per scan instead of one merged PLY")
    p.add_argument("--stride", type=int, default=1, metavar="N", help="keep every N-th point")
    p.add_argument("--shift", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("X", "Y", "Z"),
                   help="offset subtracted from every point and station (default none)")
    p.add_argument("--scans", type=int, nargs="*", default=None, help="scan indices to convert (default all)")
    p.add_argument("--chunk", type=int, default=2_000_000, help="points read per chunk")
    p.add_argument("--list", action="store_true", help="list the scans and their poses, convert nothing")
    p.add_argument("--strict", action="store_true",
                   help="fail on a scan whose data cannot be read (default: drop that scan, convert the rest)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--progress", dest="progress", action="store_true", default=None)
    g.add_argument("-q", "--quiet", dest="progress", action="store_false")
    a = p.parse_args(argv)
    if a.stride < 1:
        p.error("--stride must be >= 1")

    if a.list:
        import pye57
        e = pye57.E57(a.e57)
        for i in range(e.scan_count):
            h = e.get_header(i)
            R, t, posed = _pose(h)
            print(f"{i:>3} {_scan_name(h, i):<24} {h.point_count:>12,} pts  "
                  f"origin {t[0]:.3f} {t[1]:.3f} {t[2]:.3f}{'' if posed else ' (no pose)'}  "
                  f"fields {','.join(h.point_fields)}")
        return 0

    written, st_path, stations = convert_e57(a.e57, a.output, a.per_scan, a.stride, a.shift,
                                             a.chunk, a.scans, a.progress, a.strict)
    for s in stations:
        print(f"  {s.name:<24} {s.n_points:>12,} pts  station {s.x:.3f} {s.y:.3f} {s.z:.3f}"
              + ("" if s.has_pose else "  (no pose: origin assumed)")
              + (f"  ({s.n_zero_range:,} zero-range points dropped)" if s.n_zero_range else "")
              + (f"  SKIPPED: {s.skipped}" if s.skipped else ""))
    bad = [s.name for s in stations if s.skipped]
    if bad:
        print(f"{len(bad)} of {len(stations)} scans unreadable and dropped: {', '.join(bad)}")
    for f in written:
        print("wrote", f)
    print("wrote", st_path)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
