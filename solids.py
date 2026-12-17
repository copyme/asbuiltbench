"""Point-in-solid tests against the scene's element meshes.

One test, used in two places that must agree:

* ``plan`` rejects candidate viewpoints that lie inside an element, and
  :func:`planning.build_occupancy` fills each closed element's interior so
  the clearance test sees the inside of thick solids (footings, pile caps,
  thick slabs), not only their skin;
* ``scan`` refuses (or, with ``--drop-invalid``, drops) given stations that
  lie inside an element.

The test is the generalised winding number of :mod:`ambiguity` (|w| > 0.5
is inside), evaluated only against the meshes whose bounding box contains
the point.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .ambiguity import _triangles, _winding

__all__ = ["SolidIndex", "INSIDE_THRESHOLD"]

INSIDE_THRESHOLD = 0.5


@dataclass
class _Solid:
    name: str
    lo: np.ndarray
    hi: np.ndarray
    tris: np.ndarray


class SolidIndex:
    """Bounding boxes and triangles of every element, for point-in-solid queries."""

    def __init__(self, solids: Sequence[_Solid]):
        self.solids = list(solids)
        if self.solids:
            self._lo = np.array([s.lo for s in self.solids])
            self._hi = np.array([s.hi for s in self.solids])
        else:
            self._lo = self._hi = np.zeros((0, 3))

    @classmethod
    def from_meshes(cls, meshes: Iterable[Tuple[str, np.ndarray, Sequence[Sequence[int]]]]) -> "SolidIndex":
        out = []
        for name, V, F in meshes:
            V = np.asarray(V, dtype=float)
            if not len(V):
                continue
            tris = _triangles(V, F)
            if not len(tris):
                continue
            out.append(_Solid(name, V.min(axis=0), V.max(axis=0), tris))
        return cls(out)

    @classmethod
    def from_parts(cls, parts_dir: str, progress: Optional[bool] = None,
                   extra_dirs: Sequence[str] = ()) -> "SolidIndex":
        """Index ``parts_dir`` and any ``extra_dirs`` (context geometry: a station
        inside a partition wall is as invalid as one inside a column)."""
        from .partset import resolve_parts
        from .progress import Progress
        from .scanning import read_mesh

        paths = []
        for d in [parts_dir, *extra_dirs]:
            parts = resolve_parts(d)
            paths += [(n, parts[n]) for n in sorted(parts)]

        def gen():
            with Progress(len(paths), "indexing solids", enabled=progress) as bar:
                for name, path in paths:
                    bar.update(1)
                    V, F = read_mesh(path)
                    yield name, V, F

        return cls.from_meshes(gen())

    def containing(self, pts: np.ndarray, threshold: float = INSIDE_THRESHOLD) -> List[str]:
        """For each point, the name of the first element it lies inside, or ``""``."""
        pts = np.atleast_2d(np.asarray(pts, dtype=float))
        out = [""] * len(pts)
        if not len(pts) or not self.solids:
            return out
        todo = np.ones(len(pts), dtype=bool)
        for k, s in enumerate(self.solids):
            m = todo & np.all((pts >= s.lo) & (pts <= s.hi), axis=1)
            if not m.any():
                continue
            idx = np.flatnonzero(m)
            w = _winding(s.tris, pts[idx])
            for i in idx[w > threshold]:
                out[i] = s.name
                todo[i] = False
        return out

    def inside(self, pts: np.ndarray, threshold: float = INSIDE_THRESHOLD) -> np.ndarray:
        """Boolean mask: point lies inside any element."""
        return np.array([bool(n) for n in self.containing(pts, threshold)], dtype=bool)
