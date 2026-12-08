"""
Survey coverage against GOST R 8.996 section 13 and aiming points.

After a station (or the whole survey) is shot, ``coverage`` tells which
GOST sections of which generatrices have no wall points nearby, and gives
the survey coordinates of the wall at each of them. Loaded into the
tachymeter as known points, they show where to aim the next scan area.

Author: tank-calibration project
"""

from dataclasses import dataclass
from typing import List

import numpy as np

from .belts import TankGeometry, _ang_diff

# GOST R 8.996 13.4.3 note 1: the sight line may be shifted along the wall
# by up to 300 mm from the generatrix. In height a section is the band
# 200-300 mm from a seam; a point within 150 mm of the section height is
# accepted as measuring it.
ARC_TOLERANCE = 0.30
H_TOLERANCE = 0.15

_KIND = {"circ": "c", "lower": "l", "upper": "u"}


@dataclass
class Target:
    """A GOST section on a generatrix, on the wall in survey coordinates."""
    name: str          # t<generatrix>-<belt><c|l|u>, e.g. t3-2l
    generatrix: int
    azimuth: float
    belt: int
    section: str
    xyz: np.ndarray
    covered: bool      # a wall point within the GOST tolerances
    n_points: int      # points used for the radius estimate


def _measured(wall_tank, azimuth, h, h_range, radius,
              arc_tol=ARC_TOLERANCE, h_tol=H_TOLERANCE) -> bool:
    """True if a wall point lies within the tolerances of the section."""
    arc = np.radians(_ang_diff(wall_tank[:, 0], azimuth)) * radius
    hh = wall_tank[:, 2]
    near = (
        (np.abs(arc) <= arc_tol)
        & (np.abs(hh - h) <= h_tol)
        & (hh >= h_range[0])
        & (hh <= h_range[1])
    )
    return bool(near.any())


def targets(geometry: TankGeometry) -> List[Target]:
    """
    All GOST sections of the tank as points on the wall. A section counts
    as covered only if a wall point lies within 300 mm of the generatrix
    and 150 mm of the section height; the radius estimate itself may use
    points further away.
    """
    radius = geometry.circumference.radius
    seams = geometry.levels.seams
    out = []
    for s in geometry.sections:
        lo = seams[s.belt - 1] if s.belt - 1 < len(seams) else 0.0
        hi = seams[s.belt] if s.belt < len(seams) else np.inf
        r = s.radius if s.radius is not None else radius
        xyz = geometry.frame.from_tank([s.azimuth], [r], [s.h])[0]
        out.append(Target(
            name=f"t{s.generatrix}-{s.belt}{_KIND[s.section]}",
            generatrix=s.generatrix,
            azimuth=s.azimuth,
            belt=s.belt,
            section=s.section,
            xyz=xyz,
            covered=_measured(geometry.wall, s.azimuth, s.h, (lo, hi), radius),
            n_points=s.n_points,
        ))
    return out


def coverage_map(geometry: TankGeometry) -> str:
    """
    Text map: rows are sections from the top down, columns generatrices;
    '+' has wall points, '.' needs shooting.
    """
    ts = targets(geometry)
    rows = []
    for t in ts:
        key = (t.belt, t.section)
        if key not in rows:
            rows.append(key)
    rows.sort(key=lambda k: (k[0], {"circ": 0, "lower": 0, "upper": 1}[k[1]]), reverse=True)
    n = geometry.n_generatrices
    head = "пояс/сеч " + "".join(f"{g:>3}" for g in range(n))
    lines = [head]
    cov = {(t.belt, t.section, t.generatrix): t.covered for t in ts}
    for belt, sec in rows:
        cells = "".join(f"{'+' if cov[(belt, sec, g)] else '.':>3}" for g in range(n))
        lines.append(f"{belt:>4} {_KIND[sec]:<4}" + cells)
    done = sum(t.covered for t in ts)
    lines.append(f"покрыто {done} из {len(ts)} сечений")
    return "\n".join(lines)
