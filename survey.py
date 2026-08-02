"""Build HELIOS++ survey XML documents from a parsed :class:`ScannerSpec`."""
from __future__ import annotations

from xml.dom import minidom

from .spec import ScannerSpec


def build_survey_xml(
    spec: ScannerSpec,
    survey_name: str,
    scene_path: str,
    platform: str = "data/platforms.xml#tripod",
) -> str:
    """Render a HELIOS++ survey XML document (one <leg> per scan position).

    scene_path should include the in-file scene id fragment, e.g.
    ``"data/scenes/foo_scenes/foo_scene/scene.xml#foo_scene"``.
    """
    root = minidom.Document()
    document = root.createElement("document")
    root.appendChild(document)

    survey_el = root.createElement("survey")
    survey_el.setAttribute("name", survey_name)
    survey_el.setAttribute("scene", scene_path)
    survey_el.setAttribute("platform", platform)
    survey_el.setAttribute("scanner", f"data/scanners_tls.xml#{spec.scanner_id}")
    document.appendChild(survey_el)

    for leg in spec.legs:
        leg_el = root.createElement("leg")

        platform_el = root.createElement("platformSettings")
        platform_el.setAttribute("x", str(leg["x"]))
        platform_el.setAttribute("y", str(leg["y"]))
        platform_el.setAttribute("z", str(leg["z"]))
        platform_el.setAttribute("onGround", "true")

        scanner_el = root.createElement("scannerSettings")
        for key, value in leg.items():
            if key in ("x", "y", "z"):
                continue
            scanner_el.setAttribute(key, str(value))

        leg_el.appendChild(platform_el)
        leg_el.appendChild(scanner_el)
        survey_el.appendChild(leg_el)

    return root.toprettyxml(indent="\t")


def write_survey(spec: ScannerSpec, survey_name: str, scene_path: str, out_path: str,
                  platform: str = "data/platforms.xml#tripod") -> str:
    xml_str = build_survey_xml(spec, survey_name, scene_path, platform)
    with open(out_path, "w") as f:
        f.write(xml_str)
    return out_path
