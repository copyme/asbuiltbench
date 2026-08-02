"""End-to-end orchestration: IFC-extracted meshes -> HELIOS++ scenes+surveys.

Cleaned up from the original ``AutoHeliosScanSurveyGeneration.AutoHeliosGenerator``.
Behavioural changes vs. the original:
  - raises informative exceptions instead of printing and continuing
  - directory scans are sorted (deterministic part ids across runs/OSes)
  - mesh format conversion only touches files that actually need it
  - the rigid-transform perturbation applied per scene is now an explicit,
    caller-supplied :class:`~asbuiltbench.scene.RigidPerturbation`
    instead of hard-coded magic numbers
  - a ``run_seed`` can be supplied for reproducible perturbations

HELIOS++ expects to be run from its own install directory with scene/survey
paths relative to that directory (``data/scenes/...``, ``data/surveys/...``).
This module writes into ``workspace_dir`` (default: current directory) using
that same ``data/...`` layout so the generated survey XML "just works" when
you invoke ``helios <survey.xml>`` from ``workspace_dir``.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .scanning import ply_to_obj
from .scene import RigidPerturbation, SUPPORTED_MESH_FORMATS, write_scene
from .spec import parse_scanner_spec
from .survey import write_survey

_IGNORED = {".DS_Store"}


def _visible(files: List[str]) -> List[str]:
    return sorted(f for f in files if f not in _IGNORED and not f.startswith("."))


def _convert_to_obj(src_path: str, dst_path: str) -> None:
    """Copy .obj as-is, or convert .ply to .obj preserving face polygons.

    This used to go through open3d's ``read_triangle_mesh``, which
    triangulated every face on the way past -- turning the polygonal
    output of :mod:`ifc_to_ply` back into the triangle soup it exists to
    avoid, silently, on the way into the simulator. :func:`ply_to_obj`
    copies faces of any degree straight across instead.

    Formats other than .ply/.obj are no longer handled here. They were
    only ever reachable via open3d, which is no longer a dependency;
    convert them to PLY or OBJ with your own tooling first.
    """
    ext = os.path.splitext(src_path)[1].lower()
    if ext not in SUPPORTED_MESH_FORMATS:
        raise ValueError(f"Unsupported mesh format {ext!r} for {src_path}")
    if ext == ".obj":
        shutil.copy(src_path, dst_path)
        return
    if ext != ".ply":
        raise ValueError(
            f"{src_path}: only .ply and .obj sceneparts are supported. "
            f"{ext!r} previously went through open3d, which triangulated it "
            f"and is no longer a dependency -- convert to .ply or .obj first."
        )
    ply_to_obj(src_path, dst_path)


@dataclass
class SceneSurveyGenerator:
    """Turn a folder of IFC-extracted scene parts into HELIOS++ scenes + surveys.

    sceneparts_dir layout is auto-detected:
      * flat directory of mesh files -> single scene
      * directory of subdirectories, each a folder of mesh files -> one
        scene per subdirectory (batch / multi-site mode)

    spec_path mirrors that: a single .txt spec file for single-scene mode,
    or a directory of .txt spec files (one per subfolder, same base name)
    for multi-scene mode.
    """

    sceneparts_dir: str
    spec_path: str
    workspace_dir: str = "."
    perturbation: Optional[RigidPerturbation] = None
    run_seed: Optional[int] = None

    def __post_init__(self) -> None:
        self.sceneparts_dir = os.path.normpath(self.sceneparts_dir)
        self.job_name = os.path.basename(self.sceneparts_dir).lower()
        self.multi_scene = self._detect_multi_scene()

    def _detect_multi_scene(self) -> bool:
        entries = _visible(os.listdir(self.sceneparts_dir))
        if not entries:
            raise ValueError(f"Sceneparts directory is empty: {self.sceneparts_dir}")
        is_dir_flags = {os.path.isdir(os.path.join(self.sceneparts_dir, e)) for e in entries}
        if len(is_dir_flags) > 1:
            raise ValueError(
                f"{self.sceneparts_dir} mixes files and folders; use one or the other"
            )
        return is_dir_flags == {True}

    # -- scene generation -------------------------------------------------

    def _staged_parts_root(self) -> str:
        root = os.path.join(self.workspace_dir, "data", "sceneparts", self.job_name)
        if os.path.exists(root):
            shutil.rmtree(root)
        os.makedirs(root)
        return root

    def _stage_flat(self, staged_root: str) -> None:
        for file_name in _visible(os.listdir(self.sceneparts_dir)):
            src = os.path.join(self.sceneparts_dir, file_name)
            stem = os.path.splitext(file_name)[0]
            _convert_to_obj(src, os.path.join(staged_root, stem + ".obj"))

    def _stage_nested(self, staged_root: str) -> List[str]:
        scene_dir_names = []
        for folder in _visible(os.listdir(self.sceneparts_dir)):
            src_folder = os.path.join(self.sceneparts_dir, folder)
            dst_folder = os.path.join(staged_root, folder)
            os.makedirs(dst_folder, exist_ok=True)
            for file_name in _visible(os.listdir(src_folder)):
                src = os.path.join(src_folder, file_name)
                stem = os.path.splitext(file_name)[0]
                _convert_to_obj(src, os.path.join(dst_folder, stem + ".obj"))
            scene_dir_names.append(folder)
        return scene_dir_names

    def generate_scenes(self) -> Dict[str, Tuple[str, str]]:
        """Stage meshes as .obj and write scene.xml/links.csv for each scene.

        Returns {scene_name: (scene_xml_path, links_csv_path)}.
        """
        staged_root = self._staged_parts_root()
        scenes_root = os.path.join(self.workspace_dir, "data", "scenes", f"{self.job_name}_scenes")
        if os.path.exists(scenes_root):
            shutil.rmtree(scenes_root)
        os.makedirs(scenes_root)

        results: Dict[str, Tuple[str, str]] = {}
        if not self.multi_scene:
            self._stage_flat(staged_root)
            scene_name = f"{self.job_name}_scene"
            out_dir = os.path.join(scenes_root, scene_name)
            results[scene_name] = write_scene(staged_root, out_dir, self.perturbation, self.run_seed)
        else:
            scene_dir_names = self._stage_nested(staged_root)
            for i, folder in enumerate(scene_dir_names):
                scene_name = f"{folder.lower()}_scene"
                out_dir = os.path.join(scenes_root, scene_name)
                seed = None if self.run_seed is None else self.run_seed + i
                parts_dir = os.path.join(staged_root, folder)
                results[scene_name] = write_scene(parts_dir, out_dir, self.perturbation, seed)

        self._scene_paths = results
        return results

    # -- survey generation --------------------------------------------------

    def generate_surveys(self) -> List[str]:
        """Write one survey XML per scene, matched to the scene's spec file.

        Requires generate_scenes() to have been called first. Returns the
        list of survey XML paths (workspace-relative) ready to hand to the
        ``helios`` executable.
        """
        if not hasattr(self, "_scene_paths"):
            raise RuntimeError("Call generate_scenes() before generate_surveys()")
        if not os.path.exists(self.spec_path):
            raise FileNotFoundError(self.spec_path)

        surveys_root = os.path.join(self.workspace_dir, "data", "surveys", f"{self.job_name}_surveys")
        if os.path.exists(surveys_root):
            shutil.rmtree(surveys_root)
        os.makedirs(surveys_root)

        survey_paths: List[str] = []

        if not self.multi_scene:
            if os.path.splitext(self.spec_path)[1] != ".txt":
                raise ValueError("Single-scene mode expects a path to a single .txt spec file")
            spec = parse_scanner_spec(self.spec_path)
            scene_name = f"{self.job_name}_scene"
            scene_xml_path, _ = self._scene_paths[scene_name]
            rel_scene_path = os.path.relpath(scene_xml_path, self.workspace_dir)
            survey_name = f"{os.path.splitext(os.path.basename(self.spec_path))[0]}_survey"
            out_path = os.path.join(surveys_root, f"{survey_name}.xml")
            write_survey(spec, survey_name, f"{rel_scene_path}#{scene_name}", out_path)
            survey_paths.append(out_path)
        else:
            if not os.path.isdir(self.spec_path):
                raise ValueError("Multi-scene mode expects a directory of .txt spec files")
            spec_files = _visible(os.listdir(self.spec_path))
            if len(spec_files) != len(self._scene_paths):
                raise ValueError(
                    f"Spec file count ({len(spec_files)}) != scene count ({len(self._scene_paths)})"
                )
            for spec_file in spec_files:
                if os.path.splitext(spec_file)[1] != ".txt":
                    raise ValueError(f"Spec files must be .txt, got {spec_file}")
                stem = os.path.splitext(spec_file)[0]
                scene_name = f"{stem.lower()}_scene"
                if scene_name not in self._scene_paths:
                    raise ValueError(f"No matching scenepart folder for spec file {spec_file}")
                spec = parse_scanner_spec(os.path.join(self.spec_path, spec_file))
                scene_xml_path, _ = self._scene_paths[scene_name]
                rel_scene_path = os.path.relpath(scene_xml_path, self.workspace_dir)
                survey_name = f"{stem}_survey"
                out_path = os.path.join(surveys_root, f"{survey_name}.xml")
                write_survey(spec, survey_name, f"{rel_scene_path}#{scene_name}", out_path)
                survey_paths.append(out_path)

        return survey_paths

    def run(self) -> List[str]:
        """Convenience: generate_scenes() then generate_surveys()."""
        self.generate_scenes()
        return self.generate_surveys()
