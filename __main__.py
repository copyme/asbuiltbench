"""Command-line entry point: ``python -m asbuiltbench <command>``.

Why this file exists
--------------------
Running a submodule directly (``python -m asbuiltbench.ifc_to_ply``)
makes Python import the package first -- and ``__init__.py`` imports that
same submodule -- after which runpy executes the file a *second* time as
``__main__``. Python warns about it:

    RuntimeWarning: 'asbuiltbench.ifc_to_ply' found in sys.modules
    after import of package 'asbuiltbench', but prior to execution
    of 'asbuiltbench.ifc_to_ply'

The module then exists twice, under two names, with two sets of classes.
For these modules that is harmless (nothing but constants and definitions
at import time), but it is the kind of thing that produces baffling
``isinstance`` failures the moment anyone adds import-time state.

Dispatching from ``__main__.py`` avoids it entirely: this file is never
imported by ``__init__.py``, so it is only ever executed once, and the
subcommand modules are imported normally.

    python -m asbuiltbench ifc-to-ply model.ifc -o sceneparts/
    python -m asbuiltbench scan sceneparts/ positions.txt --helios-dir /opt/helios
    python -m asbuiltbench faro-table

The old ``python -m asbuiltbench.ifc_to_ply`` form still works; it
just prints the warning.
"""
from __future__ import annotations

import sys
from typing import List, Optional, Sequence

_COMMANDS = {
    "ifc-to-ply": ("ifc_to_ply", "split an IFC model into one polygonal PLY per element"),
    "deviate": ("deviations", "create an as-built copy with per-element deviations"),
    "schedule": ("schedule", "build a construction schedule / slice by time"),
    "series": ("series", "scan a building part-built at several schedule dates (+ absent sets)"),
    "plan": ("planning", "compute scan positions (viewpoint planning)"),
    "scan": ("scanning", "plan/run a HELIOS++ TLS campaign over extracted meshes"),
    "e57": ("e57", "convert E57 real scans (per-scan poses) to PLY + a stations file"),
    "benchmark": ("benchmark", "score a detection method against the ground truth"),
    "decoys": ("decoys", "make absent (decoy) design elements to measure false detections"),
    "clutter": ("clutter", "generate site clutter (stacks, equipment, scaffolds) as --context-dir"),
    "ambiguous": ("ambiguity", "mark design elements whose surface lies on other elements' faces"),
    "faro-table": ("faro", "print the FARO Focus resolution/point-density table"),
}


def _usage() -> str:
    width = max(len(c) for c in _COMMANDS)
    lines = [
        "usage: python -m asbuiltbench <command> [args...]",
        "",
        "commands:",
    ]
    lines += [f"  {c:<{width}}  {d}" for c, (_, d) in _COMMANDS.items()]
    lines += ["", "run a command with -h for its own options"]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv: List[str] = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(_usage())
        return 0 if argv else 2

    command = argv[0]
    if command not in _COMMANDS:
        print(f"unknown command {command!r}\n", file=sys.stderr)
        print(_usage(), file=sys.stderr)
        return 2

    module_name, _ = _COMMANDS[command]
    if command == "faro-table":
        from . import faro

        print(faro.resolution_table())
        print()
        for kind in ("indoor", "outdoor"):
            s = faro.preset(kind)
            s.validate()
            print(s.summary())
        return 0

    from importlib import import_module

    return int(import_module(f".{module_name}", __package__).main(argv[1:]) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
