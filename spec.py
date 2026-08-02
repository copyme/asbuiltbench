"""Parse simple text scanner-position spec files into HELIOS++ leg settings.

Spec file format (unchanged from the original AutoHelios convention)::

    <riegl_vz400>
    <x=10> <y=20> <z=30> <pulseFreq_hz="100000"> <verticalAngleMin_deg="-40">
    <x=15> <y=22> <z=30> ...

Line 1 names the scanner (must match an id in HELIOS++'s scanners_tls.xml).
Every following line is one scan position ("leg") with arbitrary
``key=value`` scanner/platform settings.

The original ``parse_spec`` extracted the scanner id with a fixed string
slice (``lines[0][1:-2]``). That breaks silently on trailing whitespace or a
stray blank line -- confirmed in the sample data shipped with the old repo
(``scan_1_survey.xml``), where the generated survey's ``scanner=`` attribute
ended up containing an entire leg's worth of settings instead of the
scanner name. This version parses the header with a regex and validates it,
raising instead of producing a corrupt survey.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

_HEADER_RE = re.compile(r"^\s*<\s*([\w\-]+)\s*>\s*$")
_FIELD_RE = re.compile(r"<\s*([\w\-]+)\s*=\s*(.+?)\s*>")


def _coerce(value: str) -> Any:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    try:
        if re.fullmatch(r"[+-]?\d+", value):
            return int(value)
        return float(value)
    except ValueError:
        return value


@dataclass
class ScannerSpec:
    scanner_id: str
    legs: List[Dict[str, Any]]


def parse_scanner_spec(spec_path: str) -> ScannerSpec:
    """Parse a spec .txt file into a :class:`ScannerSpec`.

    Raises ValueError if the header line doesn't look like ``<scanner_id>``
    or if a leg is missing required x/y/z fields.
    """
    with open(spec_path, "r") as f:
        lines = [ln for ln in f.readlines() if ln.strip()]

    if not lines:
        raise ValueError(f"Spec file is empty: {spec_path}")

    header_match = _HEADER_RE.match(lines[0])
    if not header_match:
        raise ValueError(
            f"Spec file {spec_path!r}: first line must be '<scanner_id>', got {lines[0]!r}"
        )
    scanner_id = header_match.group(1)

    legs: List[Dict[str, Any]] = []
    for line_no, line in enumerate(lines[1:], start=2):
        fields = _FIELD_RE.findall(line)
        if not fields:
            raise ValueError(f"Spec file {spec_path!r}: could not parse leg on line {line_no}: {line!r}")
        leg = {key: _coerce(value) for key, value in fields}
        missing = {"x", "y", "z"} - leg.keys()
        if missing:
            raise ValueError(
                f"Spec file {spec_path!r}: leg on line {line_no} is missing {sorted(missing)}"
            )
        legs.append(leg)

    if not legs:
        raise ValueError(f"Spec file {spec_path!r} defines a scanner but no legs (positions)")

    return ScannerSpec(scanner_id=scanner_id, legs=legs)
