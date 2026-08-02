"""FARO Focus S 350 resolution/quality presets and scan-quality arithmetic.

The companion to ``data/scanners_faro.xml``. That file describes the
*instrument*; this module describes the *settings you dial in on it* and
the point-quality consequences, so a survey leg can be specified as
"1/4, indoor" rather than as a pile of HELIOS++ angular parameters.

Resolution table
----------------
FARO's resolution fractions are exact subdivisions of a 40960-step full
turn (tech sheet: "0.009 deg (40960 3D-Pixel on 360 deg)"), so

    step(1/n) = 360 / (40960 / n) = n * 0.0087890625 deg

The published "point distance at 10 m" figures fall straight out of that
as ``10 m * tan(step)`` -- 6.136 mm for 1/4, 7.670 mm for 1/5, 12.272 mm
for 1/8 -- which is a useful check that the table is right.

Quality criteria (Noichl et al. 2024)
-------------------------------------
"Automating adaptive scan planning for static laser scanning in complex
3D environments", Automation in Construction 165, 105511. Table 1 gives
the scan-planning parameters this module validates against:

    min & max distance          [1.5, 50] m
    min & max output angle      [30, 180] deg
    maximum incidence angle     70 deg
    min projected overlap area  10 m^2
    SPS_0                       1 mm/m
    min local point density     2500 pts/m^2

and Eq. 2 defines the achieved local point density for a surface at
distance ``d`` and incidence angle ``alpha``:

    LPD = 1 / ((SPS_0 * d) * (SPS_0 * d / cos(alpha)))

with ``SPS_0`` in mm/m and ``d`` in m. Their SPS_0 of 1 mm/m sits between
the Focus's 1/5 (0.767 mm/m) and 1/8 (1.227 mm/m) settings.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

__all__ = [
    "FARO_STEP_1_1_DEG",
    "FARO_RESOLUTIONS",
    "FOCUS_S350",
    "ScannerLimits",
    "ScanQuality",
    "ScanSettings",
    "INDOOR",
    "OUTDOOR",
    "DENSITY_PRESETS",
    "resolution_deg",
    "point_spacing_m",
    "sps0_mm_per_m",
    "local_point_density",
    "max_distance_for_lpd",
]

# 360 deg / 40960 steps, the Focus's finest angular increment (both axes).
FARO_STEP_1_1_DEG: float = 360.0 / 40960.0  # 0.0087890625

# The resolution fractions selectable on the instrument.
FARO_RESOLUTIONS: Tuple[int, ...] = (1, 2, 4, 5, 8, 10, 16, 20, 32)


@dataclass(frozen=True)
class ScannerLimits:
    """The subset of ``scanners_faro.xml`` this module needs to validate legs.

    Kept in sync with that file by hand; :func:`check_against_xml` in the
    test suite compares the two so they cannot silently drift.
    """

    scanner_id: str = "faro_focus_s350"
    pulse_freqs_hz: Tuple[int, ...] = (122000, 244000, 488000, 976000)
    scan_freq_min_hz: float = 1.0
    scan_freq_max_hz: float = 97.0
    head_rotate_per_sec_max_deg: float = 30.0
    scan_angle_max_deg: float = 150.0
    range_min_m: float = 0.6
    range_max_m: float = 350.0
    # Ambiguity interval, tech sheet: 614 m up to 488 kpts/s, 307 m at 976.
    ambiguity_interval_m: Dict[int, float] = field(
        default_factory=lambda: {
            122000: 614.0,
            244000: 614.0,
            488000: 614.0,
            976000: 307.0,
        }
    )


FOCUS_S350 = ScannerLimits()


# --------------------------------------------------------------------------
# Angular resolution / point quality
# --------------------------------------------------------------------------

def resolution_deg(fraction: int) -> float:
    """Angular step for FARO resolution setting ``1/fraction``, in degrees."""
    if fraction not in FARO_RESOLUTIONS:
        raise ValueError(
            f"{fraction!r} is not a Focus resolution setting; expected one of "
            f"{FARO_RESOLUTIONS} (meaning 1/1, 1/2, 1/4, ...)"
        )
    return fraction * FARO_STEP_1_1_DEG


def point_spacing_m(fraction: int, distance_m: float) -> float:
    """Point spacing on a surface normal to the beam at ``distance_m``."""
    return distance_m * math.tan(math.radians(resolution_deg(fraction)))


def sps0_mm_per_m(fraction: int) -> float:
    """Distance-specific point spacing SPS_0 in mm/m (Noichl et al. Eq. 2)."""
    return point_spacing_m(fraction, 1.0) * 1000.0


def local_point_density(
    fraction: int, distance_m: float, incidence_deg: float = 0.0
) -> float:
    """Local point density in pts/m^2, per Noichl et al. Eq. 2.

    ``incidence_deg`` is the angle between the beam and the surface
    normal; density falls off as 1/cos(alpha) because the footprint
    stretches along one axis only.
    """
    if not 0.0 <= incidence_deg < 90.0:
        raise ValueError(f"incidence angle must be in [0, 90), got {incidence_deg}")
    spacing = point_spacing_m(fraction, distance_m)
    if spacing <= 0.0:
        return math.inf
    return math.cos(math.radians(incidence_deg)) / (spacing * spacing)


def max_distance_for_lpd(
    fraction: int, min_lpd: float = 2500.0, incidence_deg: float = 0.0
) -> float:
    """Largest distance at which ``1/fraction`` still meets ``min_lpd``.

    This is what decides indoor vs outdoor resolution below: at the 50 m
    max planning distance from Noichl et al. Table 1, 1/4 delivers only
    ~1060 pts/m^2 and fails the 2500 pts/m^2 requirement, while 1/2
    delivers ~4250 and passes.
    """
    spacing_at_1m = point_spacing_m(fraction, 1.0)
    return math.sqrt(math.cos(math.radians(incidence_deg)) / min_lpd) / spacing_at_1m


# --------------------------------------------------------------------------
# Scan settings presets
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ScanQuality:
    """Quality requirements a leg is checked against. Defaults are Table 1."""

    min_distance_m: float = 1.5
    max_distance_m: float = 50.0
    max_incidence_deg: float = 70.0
    min_local_point_density: float = 2500.0


@dataclass
class ScanSettings:
    """One HELIOS++ ``<scannerSettings>`` worth of Focus configuration.

    ``vertical_angle_min_deg`` / ``vertical_angle_max_deg`` are given in
    HELIOS++'s convention (0 = horizontal, positive up). The Focus's
    300 deg vertical field maps to -60..+90 combined with a full 360 deg
    head rotation -- see note 4 in ``data/scanners_faro.xml`` for why the
    full +/-150 would double-count.
    """

    name: str
    resolution: int
    pulse_freq_hz: int
    vertical_angle_min_deg: float
    vertical_angle_max_deg: float
    head_rotate_start_deg: float = 0.0
    head_rotate_stop_deg: float = 360.0
    quality: ScanQuality = field(default_factory=ScanQuality)
    limits: ScannerLimits = FOCUS_S350
    density: str = "survey"
    lpd_compliant: bool = True

    # -- derived HELIOS++ parameters -------------------------------------
    @property
    def resolution_deg(self) -> float:
        return resolution_deg(self.resolution)

    @property
    def scan_freq_hz(self) -> float:
        """Vertical scan rate implied by the resolution and pulse frequency.

        HELIOS++: verticalResolution = 2 * scanAngle * scanFreq / pulseFreq.
        """
        return (
            self.resolution_deg
            * self.pulse_freq_hz
            / (2.0 * self.limits.scan_angle_max_deg)
        )

    @property
    def head_rotate_per_sec_deg(self) -> float:
        """Head rotation speed implied by the resolution and scan rate.

        HELIOS++: horizontalResolution = headRotatePerSec / scanFreq.
        """
        return self.resolution_deg * self.scan_freq_hz

    @property
    def estimated_pulses(self) -> int:
        """Pulses emitted by this leg = rows of output, near enough.

        The Focus is capped at one return per pulse (``maxNOR="1"`` in the
        scanner profile), so this is also the upper bound on points, and
        with a closed scene most pulses hit something. This is the number
        that decides output size, and it is quadratic in the resolution:
        going from 1/4 to 1/8 is 4x fewer points, not 2x.
        """
        sweep = abs(self.head_rotate_stop_deg - self.head_rotate_start_deg)
        vert = self.vertical_angle_max_deg - self.vertical_angle_min_deg
        res = self.resolution_deg
        return int((sweep / res) * (vert / res))

    def estimated_bytes(self, fmt: str = "xyz") -> int:
        """Output size estimate. HELIOS++ ASCII rows run ~62 bytes with the
        default 11 columns; LAS is ~30 bytes per point."""
        per_point = {"xyz": 62, "txt": 62, "las": 30, "laz": 12}.get(fmt, 62)
        return self.estimated_pulses * per_point

    @property
    def duration_s(self) -> float:
        """Wall-clock length of the leg, from the swept azimuth."""
        sweep = abs(self.head_rotate_stop_deg - self.head_rotate_start_deg)
        return sweep / self.head_rotate_per_sec_deg

    # -- validation -------------------------------------------------------
    def validate(self, strict: bool = True) -> list:
        """Check the leg against instrument limits and quality requirements.

        Returns a list of problem strings; raises if ``strict`` and the
        list is non-empty. Catching these here matters because HELIOS++
        aborts the whole run on an unachievable resolution, after having
        already built the scene.
        """
        problems = []
        lim = self.limits

        if self.pulse_freq_hz not in lim.pulse_freqs_hz:
            problems.append(
                f"pulse frequency {self.pulse_freq_hz} Hz is not selectable on the "
                f"{lim.scanner_id}; choose from {lim.pulse_freqs_hz}"
            )
        if not lim.scan_freq_min_hz <= self.scan_freq_hz <= lim.scan_freq_max_hz:
            problems.append(
                f"implied scan frequency {self.scan_freq_hz:.1f} Hz is outside the "
                f"instrument range [{lim.scan_freq_min_hz}, {lim.scan_freq_max_hz}] Hz "
                f"-- lower the pulse frequency or coarsen the resolution"
            )
        if self.head_rotate_per_sec_deg > lim.head_rotate_per_sec_max_deg:
            problems.append(
                f"implied head rotation {self.head_rotate_per_sec_deg:.2f} deg/s "
                f"exceeds the maximum {lim.head_rotate_per_sec_max_deg} deg/s"
            )
        if self.vertical_angle_min_deg < -lim.scan_angle_max_deg or (
            self.vertical_angle_max_deg > lim.scan_angle_max_deg
        ):
            problems.append(
                f"vertical range [{self.vertical_angle_min_deg}, "
                f"{self.vertical_angle_max_deg}] exceeds the +/-"
                f"{lim.scan_angle_max_deg} deg mirror sweep"
            )
        if self.vertical_angle_min_deg >= self.vertical_angle_max_deg:
            problems.append("vertical angle min must be below max")

        q = self.quality
        reach = max_distance_for_lpd(self.resolution, q.min_local_point_density)
        if reach < q.max_distance_m:
            problems.append(
                f"resolution 1/{self.resolution} only sustains "
                f"{q.min_local_point_density:.0f} pts/m^2 out to {reach:.1f} m, "
                f"short of the {q.max_distance_m} m planning distance"
            )
        if q.min_distance_m < self.limits.range_min_m:
            problems.append(
                f"planning min distance {q.min_distance_m} m is below the "
                f"instrument minimum range {self.limits.range_min_m} m"
            )

        if problems and strict:
            raise ValueError(
                f"scan settings {self.name!r} are not achievable:\n  - "
                + "\n  - ".join(problems)
            )
        return problems

    def summary(self) -> str:
        q = self.quality
        return (
            f"{self.name}[{self.density}]: 1/{self.resolution} "
            f"({self.resolution_deg:.4f} deg, "
            f"{point_spacing_m(self.resolution, 10.0) * 1000:.2f} mm at 10 m), "
            f"{self.pulse_freq_hz / 1000:.0f} kpts/s, "
            f"scanFreq {self.scan_freq_hz:.1f} Hz, "
            f"head {self.head_rotate_per_sec_deg:.2f} deg/s, "
            f"vertical [{self.vertical_angle_min_deg:g}, {self.vertical_angle_max_deg:g}] deg, "
            f"LPD {local_point_density(self.resolution, q.max_distance_m):.0f} pts/m^2 "
            f"at {q.max_distance_m:g} m"
            + ("" if self.lpd_compliant else " (below the 2500 requirement)")
            + f", {self.estimated_pulses / 1e6:.1f}M pts, "
            f"~{self.estimated_bytes() / 1e9:.2f} GB ascii, "
            f"~{self.duration_s / 60:.1f} min/full turn"
        )


# Named density levels: (resolution fraction, pulse frequency) per placement.
#
# Output size is what actually bites. Every pulse is a row of ASCII, and
# the count is *quadratic* in the angular step, so 1/4 -> 1/8 is 4x fewer
# points rather than 2x. Measured for a full 360 deg x 150 deg dome:
#
#   level      indoor   outdoor   ~ASCII/scan indoor  LPD at max distance
#   preview    1/20     1/20      0.11 GB             ~60 pts/m^2
#   fast       1/16     1/10      0.17 GB             ~100 / ~170
#   balanced   1/8      1/5       0.68 GB             ~450 / ~680
#   survey     1/4      1/2       2.71 GB             meets 2500
#
# `survey` is the default and the only level satisfying the point-density
# requirement of Noichl et al. Table 1. The coarser levels exist for bulk
# generation of labelled training data, where geometry and per-point
# labels matter and absolute density does not.
#
# The pulse frequency is part of the preset because it is not free to
# choose. HELIOS++ derives the mirror rate as
# ``scanFreq = resolution * pulseFreq / (2 * scanAngle)``, and the Focus
# tops out at 97 Hz, so a coarser angular step at a fixed pulse rate
# demands a faster mirror than the instrument has. That caps resolution
# per rate: 1/5 at 488 kHz, 1/10 at 244 kHz, 1/20 at 122 kHz. It also
# means **1/32 is unreachable on this scanner at any of its four published
# measurement rates** (114 Hz needed at the slowest), which is why the
# coarsest level here is 1/20 and not the instrument's coarsest setting.
DENSITY_PRESETS: Dict[str, Dict[str, Tuple[int, int]]] = {
    "preview": {"indoor": (20, 122000), "outdoor": (20, 122000)},
    "fast": {"indoor": (16, 122000), "outdoor": (10, 244000)},
    "balanced": {"indoor": (8, 244000), "outdoor": (5, 488000)},
    "survey": {"indoor": (4, 488000), "outdoor": (2, 488000)},
}


def _indoor() -> ScanSettings:
    """Indoor preset: dense, full dome, room-scale distances.

    1/4 at 488 kpts/s. Rationale: indoor sightlines in a building rarely
    exceed ~15 m, where 1/4 gives 9.2 mm spacing (~11800 pts/m^2), four
    times the 2500 pts/m^2 requirement, and a full turn takes ~3 min --
    which is what an operator would actually run. The full -60..+90
    vertical range is needed because indoors you want floor and ceiling.
    """
    return ScanSettings(
        name="indoor",
        resolution=4,
        pulse_freq_hz=488000,
        vertical_angle_min_deg=-60.0,
        vertical_angle_max_deg=90.0,
        head_rotate_start_deg=0.0,
        head_rotate_stop_deg=360.0,
        quality=ScanQuality(min_distance_m=1.5, max_distance_m=15.0),
    )


def _outdoor() -> ScanSettings:
    """Outdoor preset: finer angular resolution, restricted vertical field.

    1/2 at 488 kpts/s. Rationale: outdoors the binding case is the 50 m
    max planning distance from Noichl et al. Table 1, where 1/4 collapses
    to ~1060 pts/m^2 and fails the requirement; 1/2 holds ~4250 pts/m^2.
    The vertical field is cut to -30..+60 because a scanner standing off
    from a facade wastes most of a 300 deg dome on sky and on ground it
    has already covered -- and at 1/2 those wasted lines are expensive.
    The azimuth range is a placeholder: :mod:`scanning` narrows it per
    position to the sector that actually subtends the building.
    """
    return ScanSettings(
        name="outdoor",
        resolution=2,
        pulse_freq_hz=488000,
        vertical_angle_min_deg=-30.0,
        vertical_angle_max_deg=60.0,
        head_rotate_start_deg=0.0,
        head_rotate_stop_deg=360.0,
        quality=ScanQuality(min_distance_m=1.5, max_distance_m=50.0),
    )


INDOOR = _indoor()
OUTDOOR = _outdoor()


def preset(kind: str, density: str = "survey") -> ScanSettings:
    """Fresh copy of the ``"indoor"`` or ``"outdoor"`` preset.

    ``density`` selects a level from :data:`DENSITY_PRESETS`. Anything
    coarser than ``"survey"`` cannot meet the 2500 pts/m^2 requirement, so
    the requirement is lowered to what the chosen resolution actually
    achieves at the preset's planning distance -- otherwise every leg would
    fail :meth:`ScanSettings.validate` and the run would abort. The
    relaxation is recorded in ``lpd_compliant`` so callers can report it
    rather than quietly claim a standard they are not meeting.
    """
    if kind == "indoor":
        s = _indoor()
    elif kind == "outdoor":
        s = _outdoor()
    else:
        raise ValueError(f"unknown preset {kind!r}; expected 'indoor' or 'outdoor'")

    if density not in DENSITY_PRESETS:
        raise ValueError(
            f"unknown density {density!r}; expected one of "
            f"{sorted(DENSITY_PRESETS)}"
        )
    s.density = density
    s.resolution, s.pulse_freq_hz = DENSITY_PRESETS[density][kind]

    achievable = local_point_density(s.resolution, s.quality.max_distance_m)
    if achievable < s.quality.min_local_point_density:
        s.quality = ScanQuality(
            min_distance_m=s.quality.min_distance_m,
            max_distance_m=s.quality.max_distance_m,
            max_incidence_deg=s.quality.max_incidence_deg,
            min_local_point_density=achievable,
        )
        s.lpd_compliant = False
    return s


def resolution_table() -> str:
    """Human-readable table of every Focus resolution setting."""
    lines = [
        f"{'setting':>8} {'step [deg]':>11} {'@10 m [mm]':>11} "
        f"{'SPS_0 [mm/m]':>13} {'reach @2500 pts/m^2 [m]':>24}"
    ]
    for n in FARO_RESOLUTIONS:
        lines.append(
            f"{'1/' + str(n):>8} {resolution_deg(n):>11.6f} "
            f"{point_spacing_m(n, 10.0) * 1000:>11.3f} {sps0_mm_per_m(n):>13.3f} "
            f"{max_distance_for_lpd(n):>24.1f}"
        )
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    print(resolution_table())
    print()
    for level in DENSITY_PRESETS:
        for kind in ("indoor", "outdoor"):
            s = preset(kind, level)
            s.validate()
            print(s.summary())
        print()
