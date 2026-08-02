"""Layered scenepart directories: an overlay stores only what it changes.

Every stage in this package consumes "a directory of per-element meshes".
Stages that modify elements -- :mod:`deviations` today, anything else
later -- used to write a complete copy of that directory, which is wrong
in two ways:

* it duplicates the ~99% of elements it did not touch, so a handful of
  deviation seeds multiplies the whole model on disk for no reason;
* worse, it makes the copies *look* authoritative. Two directories of
  1918 PLYs, only 600 of them actually different, and nothing in either
  saying which is which or where they came from.

A layer instead records only the files it changes plus a ``layer.json``
naming its base:

    As_Designed/                 <- a plain directory, the root layer
        IfcColumn_....ply
        elements.csv

    As_Built/                    <- a layer over it
        layer.json               {"base": "../As_Designed", ...}
        parts/                   only the 600 modified meshes
        deviations.csv
        elements.csv

:func:`resolve_parts` merges the two, overlay winning, so consumers see
one flat mapping of ``filename -> path on disk`` and do not care whether a
given element came from the base or the layer. A plain directory with no
``layer.json`` resolves to itself, so nothing that already worked stops
working.
"""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

__all__ = [
    "LAYER_FILE",
    "PARTS_SUBDIR",
    "MESH_EXT",
    "LayerInfo",
    "read_layer",
    "write_layer",
    "resolve_parts",
    "root_dir",
    "sidecar",
    "part_names",
    "materialise",
]

LAYER_FILE = "layer.json"
PARTS_SUBDIR = "parts"
MESH_EXT = (".ply", ".obj")


@dataclass
class LayerInfo:
    base: Optional[str]  # absolute path to the layer below, or None
    kind: str = "root"
    meta: Dict[str, object] = None  # type: ignore[assignment]


def read_layer(parts_dir: str) -> LayerInfo:
    """Read ``layer.json`` if present; otherwise treat the directory as a root."""
    path = os.path.join(parts_dir, LAYER_FILE)
    if not os.path.exists(path):
        return LayerInfo(base=None, kind="root", meta={})
    with open(path) as fh:
        data = json.load(fh)
    base = data.get("base")
    if base:
        # Stored relative so a layer and its base can be moved together.
        base = os.path.normpath(os.path.join(parts_dir, base))
    return LayerInfo(base=base, kind=data.get("kind", "overlay"), meta=data)


def write_layer(
    parts_dir: str, base: Optional[str], kind: Optional[str] = None, **meta
) -> str:
    path = os.path.join(parts_dir, LAYER_FILE)
    payload: Dict[str, object] = {
        "kind": kind or ("overlay" if base else "root"),
        **meta,
    }
    if base:
        payload["base"] = os.path.relpath(os.path.abspath(base), os.path.abspath(parts_dir))
        payload["base_absolute_at_write_time"] = os.path.abspath(base)
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)
    return path


def _own_meshes(parts_dir: str) -> Dict[str, str]:
    """Meshes this layer stores itself, from ``parts/`` or the directory root."""
    out: Dict[str, str] = {}
    for sub in (os.path.join(parts_dir, PARTS_SUBDIR), parts_dir):
        if not os.path.isdir(sub):
            continue
        for name in sorted(os.listdir(sub)):
            if os.path.splitext(name)[1].lower() in MESH_EXT:
                out.setdefault(name, os.path.join(sub, name))
        if out:
            break  # a parts/ subdir means the root is metadata only
    return out


def resolve_parts(parts_dir: str, _seen: Optional[set] = None) -> Dict[str, str]:
    """``{filename: path}`` for every element visible from this layer.

    Two kinds of layer:

    ``overlay`` (the default)
        Additive. The base is resolved first and this layer's own meshes
        replace matching names -- an as-built layer storing only the
        elements it changed.

    ``subset``
        Exclusive. Only this layer's own meshes are present; the base is
        recorded for **provenance only**. A scheduled epoch is a subset:
        the elements not yet built must not reappear from the layer below,
        but the chain back to the as-designed geometry still has to be
        followable, which is what :func:`root_dir` walks.

    Cycles are refused rather than followed.
    """
    parts_dir = os.path.abspath(parts_dir)
    _seen = _seen or set()
    if parts_dir in _seen:
        raise ValueError(f"layer cycle detected at {parts_dir}")
    _seen.add(parts_dir)

    info = read_layer(parts_dir)
    merged: Dict[str, str] = {}
    if info.base and info.kind == "subset":
        # Provenance only: the base does not contribute elements.
        return _own_meshes(parts_dir)
    if info.base:
        if not os.path.isdir(info.base):
            raise FileNotFoundError(
                f"{parts_dir}/{LAYER_FILE} points at a base directory that does "
                f"not exist: {info.base}. Layers store only what they change, so "
                f"the base is required to resolve the rest."
            )
        merged.update(resolve_parts(info.base, _seen))
    merged.update(_own_meshes(parts_dir))
    return merged


def root_dir(parts_dir: str) -> str:
    """The bottom layer of the stack: the as-designed sceneparts directory.

    Walking down to it is what lets a report point at both the geometry
    that was actually scanned and the design it was derived from.
    """
    parts_dir = os.path.abspath(parts_dir)
    seen = set()
    while True:
        if parts_dir in seen:
            raise ValueError(f"layer cycle detected at {parts_dir}")
        seen.add(parts_dir)
        info = read_layer(parts_dir)
        if not info.base or not os.path.isdir(info.base):
            return parts_dir
        parts_dir = os.path.abspath(info.base)


def part_names(parts_dir: str) -> List[str]:
    """Sorted filenames visible from this layer.

    Sorted order is what assigns HELIOS++ part ids, so this is the single
    place that ordering is defined.
    """
    return sorted(resolve_parts(parts_dir))


def sidecar(parts_dir: str, name: str) -> Optional[str]:
    """Find a metadata file (``elements.csv`` etc.) in this layer or below."""
    parts_dir = os.path.abspath(parts_dir)
    local = os.path.join(parts_dir, name)
    if os.path.exists(local):
        return local
    info = read_layer(parts_dir)
    if info.base and os.path.isdir(info.base):
        return sidecar(info.base, name)
    return None


def materialise(parts_dir: str, out_dir: str, copy: bool = True) -> int:
    """Flatten a layer stack into one self-contained directory.

    For handing a dataset to someone else, or for anything that insists on
    a plain directory. Returns the number of meshes written.
    """
    parts = resolve_parts(parts_dir)
    os.makedirs(out_dir, exist_ok=True)
    for name, src in parts.items():
        dst = os.path.join(out_dir, name)
        if copy:
            shutil.copy(src, dst)
        else:
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(os.path.abspath(src), dst)
    for extra in ("elements.csv", "origin.json", "deviations.csv",
                  "deviations.json", "schedule.csv", "links.csv"):
        src = sidecar(parts_dir, extra)
        if src:
            shutil.copy(src, os.path.join(out_dir, extra))
    return len(parts)
