"""
Belt geometry of a vertical tank from a tachymeter scan, in the terms of
GOST R 8.996-2020 (external method with a tachymeter, section 13).

The standard measures by hand what this module derives from the wall
point cloud:

* belt heights from the seam points (13.6.1-13.6.6);
* generatrices: N from table 7, generatrix 0 in plane A through the
  tank axis and the measuring hatch, numbered clockwise (13.1.2, 13.4.1);
* radii at the sections of 13.4: belt 1 at the circumference level,
  upper belts 200-300 mm above the lower seam and below the upper seam;
* the outer circumference of belt 1 at the level of 13.3.1;
* tilt degree and direction from the tank axis instead of heights at the
  bottom chime (13.5), with equivalent chime heights for the protocol.

Coordinates: survey files hold ``label,x,y,z`` with x = North, y = East
(Topcon export "N,E,Z"). In that system atan2(y, x) is an azimuth that
grows clockwise when viewed from above, as the standard numbers
generatrices. For files in E,N order pass ``xy_order="EN"``.

All lengths are in metres, angles in degrees.

Author: tank-calibration project
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..filtering import filter_tank_points
from ..geometry.axis import TankAxis, fit_circle_xy_robust
from ..geometry.transform import rotation_matrix_from_vectors


# =========================
# GOST tables
# =========================

# GOST R 8.996-2020, table 7: (upper capacity bound, m3, inclusive) -> N
_TABLE7 = [
    (3000.0, 10),
    (10000.0, 12),
    (20000.0, 16),
    (30000.0, 20),
    (50000.0, 24),
    (100000.0, 30),
    (np.inf, 36),
]


def generatrix_count(capacity_m3: float) -> int:
    """Number of generatrices (radii) N by nominal capacity, table 7."""
    for bound, n in _TABLE7:
        if capacity_m3 <= bound:
            return n
    return 36  # pragma: no cover


def circumference_height(belt1_height: float) -> float:
    """
    Height of the belt 1 circumference measurement above the bottom,
    13.3.1: 3/4 of belt 1 for belts up to 2250 mm, 1800 mm for higher.
    """
    if belt1_height <= 2.25:
        return 0.75 * belt1_height
    return 1.8


# =========================
# Data structures
# =========================

@dataclass
class TankFrame:
    """
    Tank coordinate frame: origin on the axis at the bottom, z along the
    axis, azimuth 0 at generatrix 0, growing clockwise.
    """
    axis: TankAxis
    rotation: np.ndarray
    z_bottom: float
    azimuth0: float
    xy_order: str = "NE"

    def to_tank(self, points: np.ndarray) -> np.ndarray:
        """Return (azimuth deg, r, h) for points of shape (N, 3)."""
        local = (self.rotation @ (np.asarray(points, float) - self.axis.point).T).T
        az = _azimuth(local[:, 0], local[:, 1], self.xy_order)
        az = (az - self.azimuth0) % 360.0
        r = np.hypot(local[:, 0], local[:, 1])
        h = local[:, 2] - self.z_bottom
        return np.column_stack([az, r, h])

    def from_tank(self, az, r, h) -> np.ndarray:
        """Inverse of ``to_tank``: survey coordinates of (azimuth, r, h)."""
        a = np.radians(np.asarray(az, float) + self.azimuth0)
        r = np.asarray(r, float)
        if self.xy_order == "NE":
            x, y = r * np.cos(a), r * np.sin(a)
        else:
            x, y = r * np.sin(a), r * np.cos(a)
        local = np.column_stack(np.broadcast_arrays(x, y, np.asarray(h, float) + self.z_bottom))
        return (self.rotation.T @ local.T).T + self.axis.point


@dataclass
class BeltLevels:
    """Seam levels above the bottom and belt heights."""
    seams: np.ndarray          # n_belts + 1 levels, seams[0] = 0 (bottom)
    heights: np.ndarray        # n_belts heights
    n_points: List[int]        # seam points behind each level
    bottom_from_points: bool   # bottom taken from a seam point at the chime
    warnings: List[str] = field(default_factory=list)


@dataclass
class SectionValue:
    """Wall radius at one generatrix and one section."""
    generatrix: int
    azimuth: float
    belt: int                  # 1-based
    section: str               # "circ", "lower" or "upper"
    h: float                   # height above the bottom
    radius: Optional[float]    # None when there are no wall points nearby
    n_points: int


@dataclass
class Circumference:
    """Outer circumference of belt 1 at the level of 13.3.1."""
    h: float
    length_circle: float       # 2*pi*R of the circle fitted to belt 1
    length_profile: float      # perimeter of the measured radius profile
    radius: float
    coverage: float            # share of azimuth covered by wall points
    n_points: int


@dataclass
class Tilt:
    """Tilt degree eta and direction phi from generatrix 0, clockwise."""
    eta: float
    phi: float
    chime_heights: np.ndarray  # equivalent heights at generatrices, m
    eta_from_chime: float      # eta recomputed from chime heights


@dataclass
class TankGeometry:
    """Everything derived for one tank."""
    frame: TankFrame
    levels: BeltLevels
    n_generatrices: int
    sections: List[SectionValue]
    circumference: Circumference
    tilt: Tilt
    wall: np.ndarray           # accepted wall points (azimuth, r, h)
    warnings: List[str] = field(default_factory=list)

    @property
    def radius_deviation(self) -> Dict[int, Dict[str, float]]:
        """
        Radial deviation of each section from belt 1 on the same
        generatrix, mm, positive outwards: {generatrix: {"2 lower": dr}}.
        """
        out: Dict[int, Dict[str, float]] = {}
        by_g: Dict[int, List[SectionValue]] = {}
        for s in self.sections:
            by_g.setdefault(s.generatrix, []).append(s)
        for g, vals in by_g.items():
            ref = next((v.radius for v in vals if v.section == "circ"), None)
            out[g] = {}
            for v in vals:
                if v.section == "circ" or ref is None or v.radius is None:
                    continue
                out[g][f"{v.belt} {v.section}"] = (v.radius - ref) * 1000.0
        return out


# =========================
# Helpers
# =========================

def _azimuth(x, y, xy_order: str) -> np.ndarray:
    if xy_order == "NE":
        a = np.degrees(np.arctan2(y, x))
    elif xy_order == "EN":
        a = np.degrees(np.arctan2(x, y))
    else:
        raise ValueError("xy_order must be 'NE' or 'EN'")
    return np.mod(a, 360.0)


def _ang_diff(a, b) -> np.ndarray:
    """Signed difference a - b in degrees, in (-180, 180]."""
    return (np.asarray(a) - b + 180.0) % 360.0 - 180.0


def _cluster_levels(z: np.ndarray, tol: float) -> List[np.ndarray]:
    order = np.sort(z)
    groups = [[order[0]]]
    for v in order[1:]:
        if v - groups[-1][-1] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [np.asarray(g) for g in groups]


# =========================
# Frame and belt levels
# =========================

def build_frame(
    wall: np.ndarray,
    belt_points: Sequence[np.ndarray] = (),
    plane_a_point: Optional[np.ndarray] = None,
    xy_order: str = "NE",
    seam_tolerance: float = 0.15,
    chime_tolerance: float = 0.3,
    belt_height: Optional[float] = None,
):
    """
    Filter the wall, fit the axis and find the bottom and seam levels.

    Returns (frame, levels, accepted wall points in the original system).
    """
    filt = filter_tank_points(np.asarray(wall, float))
    axis = filt.axis
    accepted = np.asarray(wall, float)[filt.mask]
    rotation = rotation_matrix_from_vectors(axis.direction, np.array([0.0, 0.0, 1.0]))

    def local(p):
        return (rotation @ (np.asarray(p, float).reshape(-1, 3) - axis.point).T).T

    wall_z = local(accepted)[:, 2]
    warnings: List[str] = []

    if not len(belt_points) and belt_height:
        # no seam points yet: assume belts of the nominal height from the
        # lowest wall point (good enough to plan the survey)
        n = int(np.ceil((wall_z.max() - wall_z.min()) / belt_height - 0.2))
        levels = wall_z.min() + belt_height * np.arange(max(n, 1) + 1)
        counts = [0] * len(levels)
        warnings.append(
            f"нет точек швов: пояса приняты по {belt_height:.3f} м от нижней точки стенки"
        )
    elif len(belt_points):
        bz = local(np.asarray(belt_points))[:, 2]
        groups = _cluster_levels(bz, seam_tolerance)
        levels = np.array([np.median(g) for g in groups])
        counts = [len(g) for g in groups]
    else:
        levels, counts = np.array([]), []
        warnings.append("нет точек швов поясов (belt): высоты поясов не определены")

    wall_min = wall_z.min()
    nominal = not len(belt_points) and bool(belt_height)
    if nominal:
        z_bottom, bottom_from_points = wall_min, False
    elif levels.size and levels[0] <= wall_min + chime_tolerance:
        z_bottom = levels[0]
        bottom_from_points = True
    else:
        z_bottom = wall_min
        bottom_from_points = False
        warnings.append(
            "нет точки шва у днища: за низ резервуара принята нижняя точка стенки"
        )
        if levels.size:
            levels = np.concatenate([[z_bottom], levels])
            counts = [0] + counts

    seams = levels - z_bottom if levels.size else np.array([0.0])
    heights = np.diff(seams)
    if heights.size:
        med = np.median(heights)
        odd = [i + 1 for i, h in enumerate(heights) if abs(h - med) > 0.1 * med]
        if odd:
            warnings.append(
                "высоты поясов "
                + ", ".join(str(i) for i in odd)
                + f" отличаются от типичной ({med:.3f} м) больше чем на 10 %: "
                "проверьте точки швов"
            )

    if plane_a_point is not None:
        pa = local(plane_a_point)[0]
        azimuth0 = float(_azimuth(pa[0], pa[1], xy_order))
    else:
        azimuth0 = 0.0
        warnings.append(
            "нет точки люка: образующая 0 взята по направлению оси x, "
            "а не по плоскости А"
        )

    frame = TankFrame(axis, rotation, float(z_bottom), azimuth0, xy_order)
    belt_levels = BeltLevels(seams, heights, counts, bottom_from_points, warnings)
    return frame, belt_levels, accepted


# =========================
# Sections and radii
# =========================

def gost_sections(levels: BeltLevels, circ_h: float, offset: float = 0.25):
    """
    Sections of 13.4: (belt, kind, h). Belt 1 at the circumference level,
    each upper belt at ``offset`` above its lower seam and below its
    upper seam.
    """
    out = [(1, "circ", circ_h)]
    for i in range(1, len(levels.heights)):
        lo, hi = levels.seams[i], levels.seams[i + 1]
        out.append((i + 1, "lower", lo + offset))
        out.append((i + 1, "upper", hi - offset))
    return out


def local_radius(
    wall_tank: np.ndarray,
    azimuth: float,
    h: float,
    h_range=(-np.inf, np.inf),
    arc_window: float = 1.0,
    h_window: float = 0.6,
    min_points: int = 3,
):
    """
    Wall radius at (azimuth, h) from nearby points of the same belt.

    Points within ``arc_window`` along the wall and ``h_window`` in height
    are used; with 6 or more a plane r = a + b*arc + c*dh is fitted with
    Gaussian weights, otherwise their weighted mean is taken.
    Returns (radius or None, number of points).
    """
    az, r, hh = wall_tank[:, 0], wall_tank[:, 1], wall_tank[:, 2]
    r_mean = np.median(r)
    arc = np.radians(_ang_diff(az, azimuth)) * r_mean
    dh = hh - h
    near = (np.abs(dh) <= h_window) & (hh >= h_range[0]) & (hh <= h_range[1])
    # a tachymeter scans in vertical columns about 1-1.5 m apart: widen
    # the window up to twice until points of a neighbouring column fall in
    for win in (arc_window, 1.5 * arc_window, 2.0 * arc_window):
        sel = near & (np.abs(arc) <= win)
        n = int(sel.sum())
        if n >= min_points:
            arc_window = win
            break
    else:
        return None, n
    a, d, rr = arc[sel], dh[sel], r[sel]
    w = np.exp(-0.5 * ((a / (arc_window / 2)) ** 2 + (d / (h_window / 2)) ** 2))
    if n >= 6:
        A = np.column_stack([np.ones(n), a, d]) * np.sqrt(w)[:, None]
        coef, *_ = np.linalg.lstsq(A, rr * np.sqrt(w), rcond=None)
        value = coef[0]
        # a plane extrapolated off a lopsided cloud is not trusted
        if abs(value - np.median(rr)) > 0.05:
            value = float(np.average(rr, weights=w))
        return float(value), n
    return float(np.average(rr, weights=w)), n


def circumference_from_scan(
    wall_tank: np.ndarray,
    levels: BeltLevels,
    circ_h: float,
    n_profile: int = 72,
) -> Circumference:
    """Outer circumference of belt 1 at ``circ_h``."""
    top1 = levels.seams[1] if len(levels.seams) > 1 else np.inf
    in1 = wall_tank[(wall_tank[:, 2] >= 0) & (wall_tank[:, 2] <= top1)]
    az = np.radians(in1[:, 0])
    xy = np.column_stack([in1[:, 1] * np.cos(az), in1[:, 1] * np.sin(az)])
    cx, cy, R = fit_circle_xy_robust(xy) if len(xy) >= 5 else (0.0, 0.0, np.median(wall_tank[:, 1]))

    angles = np.arange(n_profile) * 360.0 / n_profile
    radii, covered = [], 0
    for a in angles:
        r, _ = local_radius(in1, a, circ_h, (0, top1), arc_window=1.0, h_window=0.8)
        if r is None:
            # no data: take the fitted circle in that direction
            t = np.radians(a)
            d = np.array([np.cos(t), np.sin(t)])
            c = np.array([cx, cy])
            b = c @ d
            r = b + np.sqrt(b * b - c @ c + R * R)
        else:
            covered += 1
        radii.append(r)
    radii = np.asarray(radii)
    t = np.radians(angles)
    poly = np.column_stack([radii * np.cos(t), radii * np.sin(t)])
    perim = float(np.sum(np.linalg.norm(np.roll(poly, -1, axis=0) - poly, axis=1)))
    # a polygon is shorter than the curve it samples: correct to first order
    perim *= (np.pi / n_profile) / np.sin(np.pi / n_profile)
    return Circumference(
        h=circ_h,
        length_circle=float(2 * np.pi * R),
        length_profile=perim,
        radius=float(R),
        coverage=covered / n_profile,
        n_points=len(in1),
    )


# =========================
# Tilt
# =========================

def tilt_from_axis(frame: TankFrame, n_generatrices: int, radius: float) -> Tilt:
    """
    Tilt degree and direction from the axis, and the heights of the
    bottom chime at each generatrix that a staff would show if the bottom
    is perpendicular to the axis (lower on the side the tank leans to).
    """
    d = frame.axis.direction / np.linalg.norm(frame.axis.direction)
    eta = float(np.hypot(d[0], d[1]) / d[2])
    # azimuth of the lean in the original plan, then from generatrix 0
    lean = float(_azimuth(d[0], d[1], frame.xy_order))
    phi = float((lean - frame.azimuth0) % 360.0) if eta > 0 else 0.0

    g_az = np.arange(n_generatrices) * 360.0 / n_generatrices
    chime = -eta * radius * np.cos(np.radians(g_az - phi))
    half = n_generatrices // 2
    diffs = np.abs(chime[:half] - chime[half:2 * half])
    eta_chime = float(diffs.max() / (2 * radius)) if half else 0.0
    return Tilt(eta=eta, phi=phi, chime_heights=chime, eta_from_chime=eta_chime)


# =========================
# Public API
# =========================

def analyse_tank(
    wall: np.ndarray,
    belt_points: Sequence[np.ndarray] = (),
    plane_a_point: Optional[np.ndarray] = None,
    circ_points: Sequence[np.ndarray] = (),
    capacity_m3: Optional[float] = None,
    xy_order: str = "NE",
    section_offset: float = 0.25,
    belt_height: Optional[float] = None,
) -> TankGeometry:
    """
    Derive the belt geometry of one tank as GOST R 8.996 section 13 asks.

    Parameters
    ----------
    wall : (N, 3) wall points
    belt_points : seam points (labels belt<N>-<k> / p..)
    plane_a_point : point of the measuring hatch (or base-height point);
        generatrix 0 lies in the plane through it and the axis
    circ_points : circumference level points (circ / okr), optional
    capacity_m3 : nominal capacity; estimated from the scan if missing
    belt_height : nominal belt height, used only when there are no seam points
    """
    frame, levels, accepted = build_frame(
        wall, belt_points, plane_a_point, xy_order=xy_order, belt_height=belt_height
    )
    wall_tank = frame.to_tank(accepted)
    warnings = list(levels.warnings)

    radius = float(np.median(wall_tank[:, 1]))
    total_h = levels.seams[-1] if len(levels.seams) > 1 else wall_tank[:, 2].max()
    if capacity_m3 is None:
        capacity_m3 = np.pi * radius ** 2 * total_h
        warnings.append(
            f"номинальная вместимость не задана, оценена по скану: {capacity_m3:.0f} м3"
        )
    n_gen = generatrix_count(capacity_m3)

    h1 = levels.heights[0] if levels.heights.size else 1.5
    if len(circ_points):
        circ_h = float(np.median(frame.to_tank(np.asarray(circ_points))[:, 2]))
    else:
        circ_h = circumference_height(h1)

    sections: List[SectionValue] = []
    for g in range(n_gen):
        az = g * 360.0 / n_gen
        for belt, kind, h in gost_sections(levels, circ_h, section_offset):
            lo = levels.seams[belt - 1] if belt - 1 < len(levels.seams) else 0.0
            hi = levels.seams[belt] if belt < len(levels.seams) else np.inf
            r, n = local_radius(wall_tank, az, h, (lo, hi))
            sections.append(SectionValue(g, az, belt, kind, h, r, n))

    missing = sum(s.radius is None for s in sections)
    if missing:
        warnings.append(
            f"нет точек стенки для {missing} из {len(sections)} сечений "
            "(не отсканированные участки)"
        )

    circ = circumference_from_scan(wall_tank, levels, circ_h)
    if circ.coverage < 0.6:
        warnings.append(
            f"окружность 1-го пояса покрыта точками на {circ.coverage:.0%}: "
            "длина окружности по большей части восстановлена по вписанной окружности"
        )
    tilt = tilt_from_axis(frame, n_gen, circ.radius)
    if tilt.eta > 0.01:
        warnings.append(f"степень наклона {tilt.eta:.4f} больше допустимой 0,01")

    return TankGeometry(
        frame=frame,
        levels=levels,
        n_generatrices=n_gen,
        sections=sections,
        circumference=circ,
        tilt=tilt,
        wall=wall_tank,
        warnings=warnings,
    )
