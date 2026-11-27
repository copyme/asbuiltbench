"""Build HELIOS++ scene XML files from IFC-extracted mesh parts (PLY/OBJ/...).

Each mesh file in a "sceneparts" directory becomes one HELIOS++ <part>. The
part id assigned here is the link between a scene-graph object and the
per-point ``hitObjectId`` HELIOS++ writes to the scan output -- that id is
what lets us recover, for every simulated LiDAR point, which original IFC
element it came from. That mapping is the basis for automatically generated
object-detection ground truth.

This module also lets you apply small random rigid transforms (translation +
rotation) per part before scanning, so the same IFC geometry can be scanned
under several slightly different real-world placements (e.g. simulating
as-built deviation from the as-designed model).

Extracted and cleaned up from the original AutoHelios ``XMLScene`` class.
Behavioural changes vs. the original:
  - float formatting is explicit (repr() rounding differences removed)
  - directory listing is sorted, so ids are deterministic across OSes/runs
    (the original used ``os.listdir`` order, which is arbitrary)
  - hidden files (``.DS_Store`` etc.) are skipped
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from yattag import Doc, indent

# Mesh formats this package reads. HELIOS++ itself only accepts Wavefront
# .obj, loaded via the "objloader" filter -- it has no other mesh loader --
# so .ply input is converted on the way in (faces with more than 4 vertices
# are triangulated, as HELIOS++ does not hit them reliably; see
# scanning.ply_to_obj).
SUPPORTED_MESH_FORMATS = {".obj", ".ply"}

_HIDDEN_FILES = {".DS_Store"}


@dataclass
class RigidPerturbation:
    """Random per-part rigid transform applied before scanning.

    linear_max / angular_max_deg are the half-width of a uniform
    distribution the offset/angle is drawn from, per axis. axis_prob is the
    probability that a given axis actually receives a nonzero perturbation
    (so e.g. most parts can be left untouched while a minority get shifted,
    mimicking as-built vs as-designed deviation).
    """

    linear_max: float = 0.0
    angular_max_deg: float = 0.0
    linear_axis_prob: Tuple[float, float, float] = (0.1, 0.1, 0.1)
    angular_axis_prob: Tuple[float, float, float] = (0.1, 0.1, 0.1)
    up_axis: str = "z"  # the up axis never receives a linear perturbation

    def sample_translation(self, rng: np.random.Generator) -> Tuple[float, float, float]:
        if self.linear_max == 0:
            return (0.0, 0.0, 0.0)
        axes = "xyz"
        vals = []
        for axis, prob in zip(axes, self.linear_axis_prob):
            if axis == self.up_axis or rng.random() > prob:
                vals.append(0.0)
            else:
                vals.append(float(rng.uniform(-self.linear_max, self.linear_max)))
        return tuple(vals)

    def sample_rotation_deg(self, rng: np.random.Generator) -> Tuple[float, float, float]:
        if self.angular_max_deg == 0:
            return (0.0, 0.0, 0.0)
        vals = []
        for prob in self.angular_axis_prob:
            if rng.random() > prob:
                vals.append(0.0)
            else:
                vals.append(float(rng.uniform(-self.angular_max_deg, self.angular_max_deg)))
        return tuple(vals)


@dataclass
class ScenePart:
    part_id: int
    file_name: str
    file_path: str
    translation: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)


def _list_mesh_files(parts_dir: str) -> List[str]:
    if not os.path.isdir(parts_dir):
        raise FileNotFoundError(f"Sceneparts directory not found: {parts_dir}")
    files = sorted(
        f for f in os.listdir(parts_dir)
        if f not in _HIDDEN_FILES and not f.startswith(".")
    )
    if not files:
        raise ValueError(f"Sceneparts directory is empty: {parts_dir}")
    return files


def build_scene_xml(
    parts_dir: str,
    perturbation: RigidPerturbation | None = None,
    seed: int | None = None,
) -> Tuple[str, pd.DataFrame]:
    """Build a HELIOS++ ``scene.xml`` document from a directory of meshes.

    Parameters
    ----------
    parts_dir:
        Directory containing one mesh file per IFC element (already
        converted to .obj -- see :mod:`pipeline` for format conversion).
    perturbation:
        Optional :class:`RigidPerturbation` controlling per-part random
        translation/rotation, used to simulate as-built deviation.
    seed:
        Optional RNG seed for reproducible perturbations.

    Returns
    -------
    (scene_xml, links_df)
        ``scene_xml`` is the document string (without XML declaration).
        ``links_df`` has columns id/file/file_path/translation/rotation_deg
        mapping each HELIOS++ part id back to its source IFC element file --
        keep this alongside the survey outputs, it is required to turn
        per-point hitObjectId values into object-detection ground truth.
    """
    files = _list_mesh_files(parts_dir)
    rng = np.random.default_rng(seed)
    scene_name = (os.path.basename(os.path.normpath(parts_dir)).lower() + "_scene").replace(" ", "_")

    parts: List[ScenePart] = []
    doc, tag, text = Doc().tagtext()

    with tag("document"):
        with tag("scene", id=scene_name, name=scene_name):
            for i, file_name in enumerate(files):
                file_path = os.path.join(parts_dir, file_name)
                translation = (0.0, 0.0, 0.0)
                rotation = (0.0, 0.0, 0.0)
                if perturbation is not None:
                    translation = perturbation.sample_translation(rng)
                    rotation = perturbation.sample_rotation_deg(rng)
                parts.append(ScenePart(i, file_name, file_path, translation, rotation))

                with tag("part", id=str(i)):
                    with tag("filter", type="objloader"):
                        doc.stag("param", type="string", key="filepath", value=file_path)
                    if any(translation):
                        with tag("filter", type="translate"):
                            offset = ";".join(f"{v:.6f}" for v in translation)
                            doc.stag("param", type="vec3", key="offset", value=offset)
                    if any(rotation):
                        with tag("filter", type="rotation"):
                            for axis, angle in zip("xyz", rotation):
                                with tag("param", type="rotation", key="rotation"):
                                    doc.stag("rot", axis=axis, angle_deg=f"{angle:.6f}")

    scene_xml = indent(doc.getvalue(), indentation=" " * 4, newline="\n")

    links_df = pd.DataFrame(
        {
            "id": [p.part_id for p in parts],
            "file": [p.file_name for p in parts],
            "file_path": [p.file_path for p in parts],
            "translation": [p.translation for p in parts],
            "rotation_deg": [p.rotation_deg for p in parts],
        }
    )
    return scene_xml, links_df


def write_scene(parts_dir: str, out_dir: str, perturbation: RigidPerturbation | None = None,
                 seed: int | None = None) -> Tuple[str, str]:
    """Build the scene and write ``scene.xml`` + ``links.csv`` into out_dir.

    Returns (scene_xml_path, links_csv_path).
    """
    os.makedirs(out_dir, exist_ok=True)
    scene_xml, links_df = build_scene_xml(parts_dir, perturbation, seed)
    scene_path = os.path.join(out_dir, "scene.xml")
    links_path = os.path.join(out_dir, "links.csv")
    with open(scene_path, "w", encoding="UTF-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n' + scene_xml)
    links_df.to_csv(links_path, index=False)
    return scene_path, links_path
