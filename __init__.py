"""asbuiltbench

Generate benchmark datasets for as-built verification and object detection on
point clouds: IFC -> per-element geometry -> as-built deviations -> construction
schedule -> scan planning -> simulated labelled scan -> scored comparison.

Every simulated point carries the id of the IFC element it came from, and every
difference between the as-designed and as-built models is recorded, so a
detection method can be scored against exactly what was done.

History
-------
The first version of this work -- **AutoHelios**, scripts driving HELIOS++ from
IFC-derived geometry -- was created by Vaibhav Seth around 2022; ``scene.py``,
``spec.py``, ``survey.py`` and ``pipeline.py`` descend from it. The package was
renamed from ``autohelios`` to ``asbuiltbench`` to reflect its current scope:
HELIOS++ is now one replaceable component of a pipeline whose purpose is
benchmarking, not scan simulation alone.

Later development (polygonal IFC extraction, viewpoint planning, as-built
deviations, construction scheduling, layered scenepart directories and the
benchmarking framework) was accelerated using Claude AI under time and budget
constraints. Measurements behind the design decisions are quoted in the module
docstrings so they can be re-checked rather than taken on trust.

See README.md for the workflow and BENCHMARKING.md for evaluating a method.
"""
from .ifc_to_ply import (
    ExtractedElement,
    IfcExtractor,
    extract_ifc_to_ply,
    write_ply,
)
from .faro import (
    DENSITY_PRESETS,
    FOCUS_S350,
    INDOOR,
    OUTDOOR,
    ScanQuality,
    ScanSettings,
    local_point_density,
    preset,
    resolution_deg,
    resolution_table,
)
from .benchmark import (
    BenchmarkResult,
    CategoryScore,
    DetectionRecord,
    Tolerances,
    benchmark,
    load_detections,
    load_detections_mapped,
    write_report,
)
from .deviations import (
    AS_BUILT,
    DETECTION_TEST,
    RULESETS,
    AppliedDeviation,
    DeviationRule,
    RuleSet,
    apply_deviations,
    load_ground_truth,
    points_per_object,
    write_ground_truth_table,
)
from .schedule import (
    CLASS_DURATION_DAYS,
    TRADE_ORDER,
    Schedule,
    ScheduleEntry,
    check_precedence,
    elements_at,
    infer_schedule,
    load_schedule,
    read_ifc_schedule,
    write_epoch,
    write_schedule,
)
from .planning import (
    STRUCTURAL_CLASSES,
    ScanPlan,
    build_occupancy,
    build_targets,
    generate_candidates,
    greedy_select,
    oscillating_select,
    plan_scan_positions,
    visibility_matrix,
    write_positions_file,
)
from .scanning import (
    Footprint,
    ScanCampaign,
    ScanPosition,
    build_footprint,
    ply_to_obj,
    prepare_sceneparts,
    write_point_cloud_ply,
)
from .scene import RigidPerturbation, build_scene_xml, write_scene
from .spec import ScannerSpec, parse_scanner_spec
from .survey import build_survey_xml, write_survey
from .pipeline import SceneSurveyGenerator
from .postprocess import (
    merge_leg_outputs,
    load_point_cloud,
    add_surface_noise,
    simulate_missing_data,
)
from .merge_meshes import merge_meshes, merge_meshes_parallel

__all__ = [
    "ExtractedElement",
    "IfcExtractor",
    "extract_ifc_to_ply",
    "write_ply",
    "DENSITY_PRESETS",
    "FOCUS_S350",
    "INDOOR",
    "OUTDOOR",
    "ScanQuality",
    "ScanSettings",
    "local_point_density",
    "preset",
    "resolution_deg",
    "resolution_table",
    "BenchmarkResult",
    "CategoryScore",
    "DetectionRecord",
    "Tolerances",
    "benchmark",
    "load_detections",
    "load_detections_mapped",
    "write_report",
    "AS_BUILT",
    "DETECTION_TEST",
    "RULESETS",
    "AppliedDeviation",
    "DeviationRule",
    "RuleSet",
    "apply_deviations",
    "load_ground_truth",
    "points_per_object",
    "write_ground_truth_table",
    "CLASS_DURATION_DAYS",
    "TRADE_ORDER",
    "Schedule",
    "ScheduleEntry",
    "check_precedence",
    "elements_at",
    "infer_schedule",
    "load_schedule",
    "read_ifc_schedule",
    "write_epoch",
    "write_schedule",
    "STRUCTURAL_CLASSES",
    "ScanPlan",
    "build_occupancy",
    "build_targets",
    "generate_candidates",
    "greedy_select",
    "oscillating_select",
    "plan_scan_positions",
    "visibility_matrix",
    "write_positions_file",
    "Footprint",
    "ScanCampaign",
    "ScanPosition",
    "build_footprint",
    "ply_to_obj",
    "prepare_sceneparts",
    "write_point_cloud_ply",
    "RigidPerturbation",
    "build_scene_xml",
    "write_scene",
    "ScannerSpec",
    "parse_scanner_spec",
    "build_survey_xml",
    "write_survey",
    "SceneSurveyGenerator",
    "merge_leg_outputs",
    "load_point_cloud",
    "add_surface_noise",
    "simulate_missing_data",
    "merge_meshes",
    "merge_meshes_parallel",
]
