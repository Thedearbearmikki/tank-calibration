"""
Reading a tachymeter survey of one or several vertical tanks.

A survey file has lines ``label,x,y,z`` in one closed coordinate system.
Labels tell what each point is (see docs/naming.md). Both the current
naming scheme and the older labels used in earlier surveys are accepted:

=============  ==============================  ===========================
kind           current label                   older labels
=============  ==============================  ===========================
station        st<k>                           -
mark           m<k>                            mx.., mm.., mmb.., prizma
area           a<N>-<1..4>, a<N>-g<k>-<1..4>  a<k>
wall           1, 2, 3 ...                     m<k> (in some old files)
belt           belt<N>-<k>                     p<k>, p<N>-<k>
hatch          hatch<N>                        luk<N>, HATCH
base_height    bh<N>                           kor<N>, baz, kbaz
circ           circ<N>-<k>                     okr<N>-<k>
pipe           pipe<N>-<k>                     prp<N>-<k>
benchmark      bm<k>                           rep<k>
gauge          gauge<N>                        luk-uravnemer..
other          anything else                   B.., pipi.., p-overlap..
=============  ==============================  ===========================

Wall points are grouped into scan areas: every 4 area labels close one
area, and the wall points that follow belong to it. Tank walls are
found in plan as circles (RANSAC), and every area is assigned to the
circle that holds most of its points. Tanks that stand close to each
other are separated this way, and areas on the roof or on other objects
are left out.

Author: tank-calibration project
"""

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Dict, List, Optional

import numpy as np

from ..geometry.axis import fit_circle_xy_robust


# =========================
# Label classification
# =========================

_TANK = r"(?P<tank>\d+(?:-\d+)?)"

_RULES = [
    ("wall", re.compile(r"^\d+$")),
    ("station", re.compile(r"^st\d+$", re.I)),
    ("area", re.compile(r"^a(?:(?P<tank>\d+(?:-\d+)?)-)?\d+$", re.I)),
    # corners of scan areas along generatrices written by check_coverage
    ("area", re.compile(r"^a(?:(?P<tank>\d+(?:-\d+)?)-)?g\d+-[1-4]$", re.I)),
    ("belt", re.compile(r"^(?:belt|p)(?:(?P<tank>\d+)-)?(?P<k>\d+)$", re.I)),
    ("gauge", re.compile(r"^(?:gauge\d*|luk-uravnemer.*)$", re.I)),
    ("hatch", re.compile(rf"^(?:hatch|luk){_TANK}?$", re.I)),
    # bh<N>; old kor<N>-<k> carries a tank number, kor<k> only a point index
    ("base_height", re.compile(r"^bh(?P<tank>\d+)?(?:-\d+)?$", re.I)),
    ("base_height", re.compile(r"^(?:kor|k?baz)(?P<tank>\d+)-\d+$", re.I)),
    ("base_height", re.compile(r"^(?:kor|k?baz)\d*$", re.I)),
    ("circ", re.compile(r"^(?:circ|okr)(?P<tank>\d+)?(?:-\d+)?$", re.I)),
    ("pipe", re.compile(r"^(?:pipe|prp)(?P<tank>\d+)?(?:-\d+)?$", re.I)),
    ("benchmark", re.compile(r"^(?:bm|rep)\d*$", re.I)),
    ("mark", re.compile(r"^(?:m[\w.-]*|prizma\w*)$", re.I)),
]


def classify_label(label: str):
    """
    Return (kind, tank_id) for a point label. tank_id may be None.
    """
    label = label.strip()
    for kind, rx in _RULES:
        m = rx.match(label)
        if m:
            tank = m.groupdict().get("tank")
            return kind, tank
    return "other", None


# =========================
# Data structures
# =========================

@dataclass
class SurveyPoint:
    label: str
    kind: str
    tank_id: Optional[str]
    xyz: np.ndarray
    line: int


@dataclass
class TankSurvey:
    """
    Points of one tank taken from a survey.

    Attributes
    ----------
    name : str
        Tank number from labels (hatch, belt, ...) or "?" if unknown
    wall : np.ndarray
        Wall points, shape (N, 3)
    areas : list of int
        Indices of scan areas that belong to this tank
    center_xy, radius : float
        Rough circle fit used for grouping
    features : dict
        Other labelled points of this tank by kind (belt, hatch, ...)
    """
    name: str
    wall: np.ndarray
    areas: List[int]
    center_xy: np.ndarray
    radius: float
    features: Dict[str, List[SurveyPoint]] = field(default_factory=dict)


@dataclass
class Survey:
    path: Path
    points: List[SurveyPoint]
    tanks: List[TankSurvey]
    unassigned_wall: np.ndarray
    wall_labelled_as_marks: bool

    def by_kind(self, kind: str) -> List[SurveyPoint]:
        return [p for p in self.points if p.kind == kind]


# =========================
# Parsing
# =========================

def parse_points(filepath, delimiter: str = ",") -> List[SurveyPoint]:
    points = []
    with open(filepath, encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh, start=1):
            parts = [p.strip() for p in line.strip().split(delimiter)]
            if len(parts) < 4 or not parts[0]:
                continue
            try:
                xyz = np.array([float(v) for v in parts[1:4]])
            except ValueError:
                continue
            kind, tank = classify_label(parts[0])
            points.append(SurveyPoint(parts[0], kind, tank, xyz, i))
    if not points:
        raise ValueError(f"No points in survey file: {filepath}")
    return points


def _split_areas(points: List[SurveyPoint], min_run: int):
    """
    Assign wall points to scan areas.

    Every 4th area label closes an area; wall points after it belong to
    it. If the file has no numeric wall labels, long runs of 'm<k>'
    points after an area are taken as wall (old files).
    Returns (area index per point or -1, wall flag per point, used_marks,
    tank number per area from a<N>-<k> labels).
    """
    has_numeric = any(p.kind == "wall" for p in points)
    is_wall = np.array([p.kind == "wall" for p in points])
    used_marks = False

    if not has_numeric:
        plain_m = np.array(
            [bool(re.fullmatch(r"m\d+", p.label, re.I)) for p in points]
        )
        # runs of consecutive plain m<k> labels
        i = 0
        while i < len(points):
            if plain_m[i]:
                j = i
                while j < len(points) and plain_m[j]:
                    j += 1
                if j - i >= min_run:
                    is_wall[i:j] = True
                    used_marks = True
                i = j
            else:
                i += 1

    area_of = np.full(len(points), -1)
    area_tank: Dict[int, str] = {}
    n_area_labels = 0
    current = -1
    for i, p in enumerate(points):
        if p.kind == "area":
            n_area_labels += 1
            if n_area_labels % 4 == 0:
                current = n_area_labels // 4 - 1
                if p.tank_id:
                    area_tank[current] = p.tank_id
        elif is_wall[i]:
            area_of[i] = current if current >= 0 else 0

    return area_of, is_wall, used_marks, area_tank


def find_circles_ransac(
    xy: np.ndarray,
    min_points: int = 100,
    tol: float = 0.06,
    r_min: float = 2.0,
    r_max: float = 25.0,
    neighbourhood: float = 12.0,
    iterations: int = 3000,
    seed: int = 0,
) -> List[tuple]:
    """
    Find tank walls in plan as circles, one after another (RANSAC).

    Three points are sampled from a neighbourhood, a circle is built
    through them, and inliers within ``tol`` are counted. The best
    circle is refined on its inliers, its points are removed and the
    search repeats while a circle with ``min_points`` inliers exists.

    Returns
    -------
    list of (cx, cy, r, n_inliers)
    """
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    remaining = np.arange(len(xy))
    circles = []

    while len(remaining) >= min_points:
        pts = xy[remaining]
        tree = cKDTree(pts)
        best = None
        best_n = 0
        for _ in range(iterations):
            i = rng.integers(len(pts))
            nb = tree.query_ball_point(pts[i], neighbourhood)
            if len(nb) < 3:
                continue
            j, k = rng.choice(nb, 2, replace=False)
            c = _circle_3pts(pts[i], pts[j], pts[k])
            if c is None or not (r_min <= c[2] <= r_max):
                continue
            res = np.abs(np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]) - c[2])
            n = int((res < tol).sum())
            if n > best_n:
                best, best_n = c, n
        if best is None or best_n < min_points:
            break

        # refine on inliers
        cx, cy, r = best
        for _ in range(3):
            res = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
            inl = res < max(tol, 0.1)
            cx, cy, r = fit_circle_xy_robust(pts[inl])
        res = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
        inl = res < max(tol, 0.1)
        circles.append((float(cx), float(cy), float(r), int(inl.sum())))
        remaining = remaining[~inl]

    return circles


def _circle_3pts(p1, p2, p3):
    ax, ay = p1
    bx, by = p2
    cx, cy = p3
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-9:
        return None
    a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    return ux, uy, float(np.hypot(ax - ux, ay - uy))


def _assign_areas(area_pts: Dict[int, np.ndarray], circles, tol: float):
    """
    Assign each scan area to the circle that holds most of its points
    on the wall (within ``tol``). Areas with no such circle (roof,
    bottom, other objects) are returned separately.
    """
    groups: List[List[int]] = [[] for _ in circles]
    rest: List[int] = []
    for a, pts in area_pts.items():
        shares = [
            np.mean(np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r) < tol)
            for cx, cy, r, _ in circles
        ]
        if shares and max(shares) >= 0.3:
            groups[int(np.argmax(shares))].append(a)
        else:
            rest.append(a)
    return groups, rest


def read_survey(
    filepath,
    delimiter: str = ",",
    min_mark_run: int = 20,
    group_tolerance: float = 0.3,
    wall_band: float = 0.5,
    min_tank_points: int = 100,
) -> Survey:
    """
    Read a survey file and split it into tanks.

    Parameters
    ----------
    filepath : str or Path
    delimiter : str, optional
    min_mark_run : int, optional
        In files without numeric labels, a run of at least this many
        'm<k>' points is treated as wall points
    group_tolerance : float, optional
        Max distance (m) from a tank circle for a point to count as wall
        when assigning areas to tanks
    wall_band : float, optional
        Points of an assigned area farther than this (m) from the tank
        circle in plan (roof, bottom, pipes, neighbouring objects) are
        not taken as wall. Default 0.5 m leaves room for tilt and
        deformations; the fine cleaning is done by filtering.
    min_tank_points : int, optional
        Groups with fewer wall points are not reported as tanks

    Returns
    -------
    Survey
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Survey file not found: {filepath}")

    points = parse_points(filepath, delimiter)
    area_of, is_wall, used_marks, area_tank = _split_areas(points, min_mark_run)

    xyz = np.array([p.xyz for p in points])
    area_pts = {
        a: xyz[(area_of == a) & is_wall]
        for a in np.unique(area_of[is_wall])
    }
    area_pts = {a: p for a, p in area_pts.items() if len(p) >= 5}

    wall_xyz = xyz[is_wall & (area_of >= 0)]
    circles = find_circles_ransac(wall_xyz[:, :2], min_points=min_tank_points)
    groups, rest = _assign_areas(area_pts, circles, group_tolerance)

    tanks: List[TankSurvey] = []
    leftover = [area_pts[a] for a in rest]
    for areas, (cx, cy, r, _) in zip(groups, circles):
        if not areas:
            continue
        pts = np.vstack([area_pts[a] for a in areas])
        dist = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
        near = dist < wall_band
        wall = pts[near]
        leftover.append(pts[~near])
        if len(wall) < min_tank_points:
            leftover.append(wall)
            continue
        tanks.append(
            TankSurvey(
                name="?",
                wall=wall,
                areas=sorted(int(a) for a in areas),
                center_xy=np.array([cx, cy]),
                radius=float(r),
            )
        )

    _attach_features(points, is_wall, tanks, area_tank)

    unassigned = np.vstack(leftover) if leftover else np.empty((0, 3))
    return Survey(filepath, points, tanks, unassigned, used_marks)


def _attach_features(
    points, is_wall, tanks: List[TankSurvey], area_tank: Dict[int, str]
) -> None:
    """
    Attach labelled feature points to the nearest tank wall and name
    tanks by the tank numbers found in their labels.
    """
    if not tanks:
        return
    feature_kinds = {"belt", "hatch", "base_height", "circ", "pipe", "gauge"}

    for i, p in enumerate(points):
        if is_wall[i] or p.kind not in feature_kinds:
            continue
        d = [
            abs(np.hypot(*(p.xyz[:2] - t.center_xy)) - t.radius)
            for t in tanks
        ]
        t = tanks[int(np.argmin(d))]
        t.features.setdefault(p.kind, []).append(p)

    # Old belt labels p<a>-<b> are ambiguous (tank-belt or belt-point):
    # trust them as tank numbers only if the file has several of them.
    belt_ids = {p.tank_id for p in points if p.kind == "belt" and p.tank_id}
    trust_belts = len(belt_ids) > 1

    weights = {"hatch": 100, "base_height": 2, "pipe": 2, "circ": 1, "belt": 3}
    for t in tanks:
        votes: Dict[str, int] = {}
        for kind, w in weights.items():
            for p in t.features.get(kind, []):
                if not p.tank_id:
                    continue
                if kind == "belt" and not (
                    trust_belts or p.label.lower().startswith("belt")
                ):
                    continue
                votes[p.tank_id] = votes.get(p.tank_id, 0) + w
        # a<N>-<k> labels of the tank's areas (current naming scheme)
        for a in t.areas:
            if a in area_tank:
                votes[area_tank[a]] = votes.get(area_tank[a], 0) + 100
        if votes:
            t.name = max(votes, key=votes.get)
