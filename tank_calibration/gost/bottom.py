"""
Bottom survey and dead cavity by GOST R 8.996-2020, 11.5 / 13.7 and D.6.

The bottom is surveyed from a station inside the tank, in any coordinate
system of its own: points along N radii (table 7), the same number of
points on each radius from the wall towards the centre, the point where
the dip weight touches the bottom, and the cut of the receiving pipe
(two readings each, within 1 mm).

Tie-in to the tank
------------------
The coordinate system of the bottom survey does not have to match the
wall scan:

* the tank axis is the centre of the circle through the outermost point
  of each radius (the wall foot), which replaces the station offsets
  a, b of D.6, D.7 in D.35 and D.38;
* all heights are taken from the touch point (Z = h - b_n, D.38);
* the touch point height above the wall foot, b_l of the table, is the
  touch point height minus the mean height of the wall foot points. The
  mean over the whole circle cancels the tank tilt.

Mirroring the plan (N/E swapped) does not change any volume.

Dead cavity volume (D.39-D.43)
------------------------------
Sectors between neighbouring radii and neighbouring points, area
S = pi * dphi / 360 * (r_i^2 - r_(i-1)^2) with r_i the mean distance of
the two points from the axis (D.40, D.41: the printed formula drops the
squares, which an annular sector needs), height h - mean Z of the four
corners (D.42). A sector whose corners are above the level gives zero
instead of a negative volume. The disc inside the innermost points is
counted with the height over those two points.

Label rules in the bottom file (``label,x,y,z``, metres):
``dn<m>-<i>`` bottom point i on radius m, ``tp`` or ``tp-<k>`` touch point,
``pipe`` or ``pipe-<k>`` pipe cut; ``st..`` and ``m..`` are ignored.

Author: tank-calibration project
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np

from ..geometry.axis import fit_circle_xy_robust
from .belts import generatrix_count

_BOTTOM = re.compile(r"^dn(?P<m>\d+)-(?P<i>\d+)$", re.I)
_TOUCH = re.compile(r"^tp(?:-\d+)?$", re.I)
_PIPE = re.compile(r"^(?:pipe|prp)\d*(?:-\d+)?$", re.I)
_IGNORE = re.compile(r"^(?:st\d*|m[\w.-]*|bm\d*|rep\d*)$", re.I)


@dataclass
class BottomSurvey:
    radii: List[np.ndarray]          # per radius: (n, 3) points, mm, axis at 0, sorted outward
    azimuths_deg: np.ndarray         # mean direction of each radius, sorted
    touch_mm: np.ndarray             # (k, 3), axis at 0
    pipe_mm: np.ndarray              # (k, 3) or empty
    wall_radius_mm: float            # circle through the wall foot points
    labels: List[List[str]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    # ---- heights from the touch point (D.35-D.38) ----

    @property
    def touch_z(self) -> float:
        return float(self.touch_mm[:, 2].mean())

    def z(self, m: int) -> np.ndarray:
        """Z of the points on radius m from the touch point (D.38)."""
        return self.radii[m][:, 2] - self.touch_z

    @property
    def dead_cavity_height_mm(self) -> Optional[float]:
        """h_mp = th_mp - b_n (D.36), None without a pipe point."""
        if len(self.pipe_mm) == 0:
            return None
        return float(self.pipe_mm[:, 2].mean() - self.touch_z)

    @property
    def unevenness_height_mm(self) -> float:
        """h_nd = max Z (D.37)."""
        return float(max(self.z(m).max() for m in range(len(self.radii))))

    @property
    def touch_point_height_mm(self) -> float:
        """b_l: touch point above the mean wall foot."""
        foot = np.mean([r[-1, 2] for r in self.radii])
        return float(self.touch_z - foot)

    # ---- volume ----

    def volume(self, level_mm) -> np.ndarray:
        """Volume (m3) between the bottom and the level(s) from the touch point (D.39-D.43)."""
        lv = np.atleast_1d(np.asarray(level_mm, dtype=float))
        out = np.zeros_like(lv)
        n_rad = len(self.radii)
        for m in range(n_rad):
            a, b = self.radii[m - 1], self.radii[m]
            za, zb = self.z(m - 1), self.z(m)
            dphi = (self.azimuths_deg[m] - self.azimuths_deg[m - 1]) % 360.0
            ra = np.hypot(a[:, 0], a[:, 1])
            rb = np.hypot(b[:, 0], b[:, 1])
            r = (ra + rb) / 2
            for i in range(len(r)):
                r0 = r[i - 1] if i else 0.0
                S = np.pi * dphi / 360.0 * (r[i] ** 2 - r0 ** 2)
                if i:
                    zc = (za[i - 1] + za[i] + zb[i - 1] + zb[i]) / 4
                else:
                    zc = (za[0] + zb[0]) / 2
                out += 1e-9 * S * np.clip(lv - zc, 0.0, None)
        return out if np.ndim(level_mm) else out[0]


def _read_points(path) -> Dict[str, np.ndarray]:
    pts = {}
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        parts = [p.strip() for p in line.strip().rstrip(",").split(",")]
        if len(parts) < 4 or not parts[0]:
            continue
        try:
            pts[parts[0]] = np.array([float(v) for v in parts[1:4]])
        except ValueError:
            continue
    return pts


def _spread(v) -> float:
    return float(np.max(v) - np.min(v)) if len(v) else 0.0


def read_bottom(path: Union[str, Path], capacity_m3: Optional[float] = None) -> BottomSurvey:
    """Read a bottom survey file and tie it to the tank axis."""
    pts = _read_points(path)
    by_radius: Dict[int, List] = {}
    touch, pipe, unknown = [], [], []
    for name, xyz in pts.items():
        mo = _BOTTOM.match(name)
        if mo:
            by_radius.setdefault(int(mo["m"]), []).append((name, xyz * 1000.0))
        elif _TOUCH.match(name):
            touch.append(xyz * 1000.0)
        elif _PIPE.match(name):
            pipe.append(xyz * 1000.0)
        elif not _IGNORE.match(name):
            unknown.append(name)
    return bottom_from_points(by_radius, touch, pipe, capacity_m3, unknown)


def bottom_from_points(by_radius, touch, pipe, capacity_m3=None, unknown=()) -> BottomSurvey:
    """``by_radius``: {m: [(label, xyz_mm), ...]}; touch, pipe: lists of xyz in mm."""
    warnings: List[str] = []
    if len(by_radius) < 3:
        raise ValueError("в съёмке днища меньше трёх радиусов (точки dn<m>-<i>)")
    if not touch:
        raise ValueError("в съёмке днища нет точки касания днища грузом рулетки (tp)")
    counts = {m: len(v) for m, v in by_radius.items()}
    if len(set(counts.values())) > 1:
        raise ValueError(
            "на радиусах разное число точек (ГОСТ Р 8.996, 11.5.1, прим. 3): "
            + ", ".join(f"dn{m}: {c}" for m, c in sorted(counts.items()))
        )
    if unknown:
        warnings.append("в файле днища не распознаны метки: " + ", ".join(sorted(unknown)[:10]))

    # wall foot: the point of each radius farthest from the others' centre
    rough = np.mean([xyz[:2] for v in by_radius.values() for _, xyz in v], axis=0)
    foot = []
    for v in by_radius.values():
        d = [np.hypot(*(xyz[:2] - rough)) for _, xyz in v]
        foot.append(v[int(np.argmax(d))][1][:2])
    foot = np.array(foot)
    cx, cy, R = fit_circle_xy_robust(foot / 1000.0)
    c = np.array([cx, cy]) * 1000.0
    R *= 1000.0
    res = np.hypot(*(foot - c).T) - R
    if np.max(np.abs(res)) > 50:
        warnings.append(
            f"крайние точки радиусов отходят от окружности стенки до {np.max(np.abs(res)):.0f} мм: "
            "проверьте, что первая точка каждого радиуса стоит у стенки"
        )

    def shift(xyz):
        return np.array([xyz[0] - c[0], xyz[1] - c[1], xyz[2]])

    radii, labels, az = [], [], []
    for m in sorted(by_radius):
        v = [(name, shift(xyz)) for name, xyz in by_radius[m]]
        v.sort(key=lambda t: np.hypot(t[1][0], t[1][1]))
        arr = np.array([p for _, p in v])
        radii.append(arr)
        labels.append([name for name, _ in v])
        # direction of the radius: weighted by distance, the inner points are noisy
        w = np.hypot(arr[:, 0], arr[:, 1])
        az.append(np.degrees(np.arctan2((arr[:, 1] * w).sum(), (arr[:, 0] * w).sum())) % 360)
    order = np.argsort(az)
    radii = [radii[k] for k in order]
    labels = [labels[k] for k in order]
    az = np.array(az)[order]

    steps = np.diff(np.concatenate([az, [az[0] + 360]]))
    if steps.max() > 2.5 * 360 / len(az):
        warnings.append(f"между радиусами есть пропуск {steps.max():.0f}°: проверьте нумерацию dn<m>")
    if capacity_m3:
        need = generatrix_count(capacity_m3)
        if len(radii) < need:
            warnings.append(
                f"радиусов {len(radii)}, по таблице 7 для {capacity_m3:.0f} м³ нужно {need}"
            )

    touch = np.array([shift(p) for p in touch])
    pipe = np.array([shift(p) for p in pipe]) if pipe else np.zeros((0, 3))
    if _spread(touch[:, 2]) > 1.0:
        warnings.append(f"точка касания: расхождение высот {_spread(touch[:, 2]):.1f} мм больше 1 мм")
    if len(pipe) and _spread(pipe[:, 2]) > 1.0:
        warnings.append(f"срез ПРП: расхождение высот {_spread(pipe[:, 2]):.1f} мм больше 1 мм")
    if len(pipe) == 1 or len(touch) == 1:
        warnings.append("точку касания и срез ПРП измеряют два раза (ГОСТ Р 8.996, 11.5.2, 11.5.3)")

    return BottomSurvey(
        radii=radii, azimuths_deg=az, touch_mm=touch, pipe_mm=pipe,
        wall_radius_mm=float(R), labels=labels, warnings=warnings,
    )


def bottom_volume_uncertainty(b: BottomSurvey, level_mm, u_l: float, u_phi: float,
                              u_h_level: float) -> np.ndarray:
    """
    Standard uncertainty (m3) of the bottom volume below the level(s),
    after I.44-I.54: u(Z) = u(l)/sqrt(6) for each point, u(r) = u(l),
    u(dphi) = sqrt(2)*u(phi); sectors are summed in quadrature (the
    factor 1/(8N) printed in I.54 is not applied, see docs/uncertainty.md).
    ``u_h_level`` is the uncertainty of the level itself (h_mp), common to
    all sectors; 0 for the levels of a table, which are exact by definition.
    """
    lv = np.atleast_1d(np.asarray(level_mm, dtype=float))
    var = np.zeros_like(lv)
    wet_area = np.zeros_like(lv)
    u_z = u_l / np.sqrt(6.0)
    for m in range(len(b.radii)):
        a, c = b.radii[m - 1], b.radii[m]
        za, zc = b.z(m - 1), b.z(m)
        dphi = np.radians((b.azimuths_deg[m] - b.azimuths_deg[m - 1]) % 360.0)
        r = (np.hypot(a[:, 0], a[:, 1]) + np.hypot(c[:, 0], c[:, 1])) / 2
        for i in range(len(r)):
            r0 = r[i - 1] if i else 0.0
            S = dphi / 2 * (r[i] ** 2 - r0 ** 2)
            u_S = np.sqrt((S / dphi * np.sqrt(2) * u_phi) ** 2
                          + (dphi * r[i] * u_l) ** 2 + (dphi * r0 * u_l if i else 0.0) ** 2)
            if i:
                zm, nz = (za[i - 1] + za[i] + zc[i - 1] + zc[i]) / 4, 4
            else:
                zm, nz = (za[0] + zc[0]) / 2, 2
            h = np.clip(lv - zm, 0.0, None)
            u_h = u_z / np.sqrt(nz)          # mean of nz corner heights
            wet = h > 0
            var += np.where(wet, (1e-9 * u_S * h) ** 2 + (1e-9 * S * u_h) ** 2, 0.0)
            wet_area += np.where(wet, S, 0.0)
    # the level error is common to all sectors
    out = np.sqrt(var + (1e-9 * wet_area * u_h_level) ** 2)
    return out if np.ndim(level_mm) else out[0]
