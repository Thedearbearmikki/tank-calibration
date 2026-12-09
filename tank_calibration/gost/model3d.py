"""
Cross-check of the calibration table with a 3D model of the tank,
GOST R 8.996-2020 appendix E (total station, CAD model).

The steps of table E.1 done without a CAD system:

* stages 4-5, 7: the wall surface of each belt. At node heights through
  the belt (every ``node_step`` m, not across seams) a smooth closed
  curve r(phi) is fitted to the scan points around that height: a
  trigonometric series of low order (order 1 is a circle with an offset
  centre) by least squares with a small penalty on the higher
  harmonics. With columns of points 1-1.5 m apart and gaps in coverage a
  cubic spline through the points can swing between columns; the series
  keeps the curve smooth and closed, and on full coverage it follows the
  same shape. The inner surface is the outer one minus wall, paint and
  coating thickness and the radius increase by the liquid during
  calibration (as in D.14, D.21);
* stage 6: the bottom surface, a Delaunay triangulation of the bottom
  survey points (with the touch point) closed by the wall foot circle;
* stages 9-11: internal details, the dead cavity at h_mp and the
  capacity at every 10 mm (sections parallel to the reference plane),
  with the hydrostatic correction (D.58) and the reduction to 15/20 C
  (D.61, D.62) applied the same way as in the table by appendix D.

The model is built in the frame of the tank axis; sections are taken
perpendicular to the axis and scaled by sqrt(1 + eta^2), as in D.52-D.57.

``compare`` returns the model capacity at the levels of the table and
the differences; a difference larger than the expanded uncertainty of
the table at that level is reported.

Author: tank-calibration project
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

from ..params import TankParams
from .belts import TankGeometry
from .bottom import BottomSurvey
from .capacity import ALPHA_STEEL, CalibrationTable, details_volume, hydro_correction

N_PHI = 720


# =========================
# Wall
# =========================

def fit_ring(az_deg: np.ndarray, r: np.ndarray, max_order: int = 6, penalty: float = 1e-3):
    """
    Closed curve r(phi) = a0 + sum(a_k cos k phi + b_k sin k phi) fitted to
    the points; the order is limited by the azimuth coverage. Returns the
    coefficients (a0, a1, b1, ...).
    """
    phi = np.radians(az_deg)
    bins = np.unique(np.floor(np.mod(az_deg, 360.0) / 10.0))
    a = np.sort(np.mod(az_deg, 360.0))
    gap = np.max(np.diff(np.concatenate([a, [a[0] + 360.0]]))) if len(a) else 360.0
    # a harmonic of order k is trusted only if no gap is longer than a
    # third of its period: across longer gaps it would swing freely
    order = int(max(1, min(max_order, len(bins) // 4, 120.0 // max(gap, 1e-9))))
    cols = [np.ones_like(phi)]
    for k in range(1, order + 1):
        cols += [np.cos(k * phi), np.sin(k * phi)]
    A = np.column_stack(cols)
    # penalty grows with the harmonic: keeps the gaps smooth
    w = np.array([0.0] + [penalty * k ** 2 for k in range(1, order + 1) for _ in (0, 1)])
    w[1:3] = 0.0                                   # the circle itself is free
    lhs = A.T @ A + len(phi) * np.diag(w)
    coef = np.linalg.solve(lhs, A.T @ r)
    return coef


def ring_radius(coef: np.ndarray, phi: np.ndarray) -> np.ndarray:
    out = np.full_like(phi, coef[0], dtype=float)
    for k in range(1, (len(coef) - 1) // 2 + 1):
        out += coef[2 * k - 1] * np.cos(k * phi) + coef[2 * k] * np.sin(k * phi)
    return out


@dataclass
class WallModel:
    phi: np.ndarray                      # N_PHI angles, rad
    node_h: List[np.ndarray]             # per belt: node heights, m from the bottom
    node_r: List[np.ndarray]             # per belt: (n_nodes, N_PHI) inner radius, m
    seams: np.ndarray                    # m

    def area(self, z_m: np.ndarray) -> np.ndarray:
        """Inner cross-section area (m2) at heights z along the axis."""
        z = np.clip(np.atleast_1d(np.asarray(z_m, dtype=float)), self.seams[0], self.seams[-1])
        out = np.zeros_like(z, dtype=float)
        dphi = 2 * np.pi / len(self.phi)
        for k in range(len(self.node_h)):
            lo, hi = self.seams[k], self.seams[k + 1]
            sel = (z >= lo) & (z < hi) if k < len(self.node_h) - 1 else (z >= lo) & (z <= hi)
            if not sel.any():
                continue
            a_nodes = 0.5 * (self.node_r[k] ** 2).sum(axis=1) * dphi
            out[sel] = np.interp(z[sel], self.node_h[k], a_nodes)
        return out

    def radius_at(self, z_m: float) -> np.ndarray:
        k = int(np.clip(np.searchsorted(self.seams, z_m, side="right") - 1, 0, len(self.node_h) - 1))
        h, R = self.node_h[k], self.node_r[k]
        return np.array([np.interp(z_m, h, R[:, j]) for j in range(R.shape[1])])


def wall_model(geometry: TankGeometry, table: CalibrationTable, params: TankParams,
               node_step: float = 0.25, window: float = 0.3, margin: float = 0.05) -> WallModel:
    w = geometry.wall
    seams = geometry.levels.seams
    phi = np.linspace(0, 2 * np.pi, N_PHI, endpoint=False)
    node_h, node_r = [], []
    for k, bc in enumerate(table.belts):
        lo, hi = seams[k] + margin, seams[k + 1] - margin
        hs = np.arange(lo, hi + 1e-9, node_step)
        if len(hs) < 2:
            hs = np.array([lo, hi])
        b = params.belts[k]
        shrink = (bc.thickness_mm + b.paint_mm + b.coating_mm + bc.hydro_dr_mm) / 1000.0
        belt_pts = w[(w[:, 2] >= lo) & (w[:, 2] <= hi)]
        rows, used = [], []
        for h in hs:
            pts = belt_pts[np.abs(belt_pts[:, 2] - h) <= window]
            if len(pts) < 8:
                continue
            coef = fit_ring(pts[:, 0], pts[:, 1])
            rows.append(ring_radius(coef, phi) - shrink)
            used.append(h)
        if not rows:                       # no points: the circle of the table
            r = bc.diameter_mm / 2000.0
            rows = [np.full(N_PHI, r), np.full(N_PHI, r)]
            used = [lo, hi]
        elif len(rows) == 1:
            rows, used = rows * 2, [lo, hi]
        node_h.append(np.array(used))
        node_r.append(np.array(rows))
    return WallModel(phi, node_h, node_r, np.asarray(seams))


# =========================
# Bottom
# =========================

@dataclass
class BottomModel:
    xy: np.ndarray            # (n, 2) mm, axis at 0
    z: np.ndarray             # (n,) mm from the touch point
    triangles: np.ndarray     # (m, 3)

    def volume(self, level_mm) -> np.ndarray:
        """Volume (m3) between the bottom surface and the level(s)."""
        lv = np.atleast_1d(np.asarray(level_mm, dtype=float))
        P = self.xy[self.triangles]
        Z = self.z[self.triangles]
        area = 0.5 * np.abs((P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1])
                            - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1]))
        # each triangle split into 16 sub-triangles: depth at their centroids
        n = 4
        bary = []
        for i in range(n):
            for j in range(n - i):
                bary.append(((i + 1 / 3) / n, (j + 1 / 3) / n))
                if i + j < n - 1:
                    bary.append(((i + 2 / 3) / n, (j + 2 / 3) / n))
        bary = np.array(bary)
        zc = (Z[:, 0][:, None] * (1 - bary[:, 0] - bary[:, 1]) + Z[:, 1][:, None] * bary[:, 0]
              + Z[:, 2][:, None] * bary[:, 1])            # (m, n*n)
        sub = area / len(bary)
        out = np.array([1e-9 * (np.clip(h - zc, 0, None).sum(axis=1) * sub).sum() for h in lv])
        return out if np.ndim(level_mm) else out[0]


def bottom_model(b: BottomSurvey, wall_radius_mm: Optional[float] = None, n_rim: int = 360) -> BottomModel:
    from scipy.spatial import Delaunay

    pts = np.vstack([np.column_stack([r[:, 0], r[:, 1], b.z(m)]) for m, r in enumerate(b.radii)])
    tp = np.column_stack([b.touch_mm[:, 0], b.touch_mm[:, 1], b.touch_mm[:, 2] - b.touch_z]).mean(axis=0)
    pts = np.vstack([pts, tp])
    # close the surface at the wall: rim points at the wall foot radius,
    # heights interpolated along the azimuth between the foot points
    R = wall_radius_mm or b.wall_radius_mm
    foot_az = np.array([np.degrees(np.arctan2(r[-1, 1], r[-1, 0])) % 360 for r in b.radii])
    foot_z = np.array([b.z(m)[-1] for m in range(len(b.radii))])
    o = np.argsort(foot_az)
    az = np.linspace(0, 360, n_rim, endpoint=False)
    zr = np.interp(az, foot_az[o], foot_z[o], period=360)
    rim = np.column_stack([R * np.cos(np.radians(az)), R * np.sin(np.radians(az)), zr])
    pts = np.vstack([pts, rim])
    tri = Delaunay(pts[:, :2])
    return BottomModel(pts[:, :2], pts[:, 2], tri.simplices)


# =========================
# Capacity and comparison
# =========================

@dataclass
class ModelComparison:
    levels_mm: np.ndarray
    model_m3: np.ndarray
    table_m3: np.ndarray
    diff_m3: np.ndarray
    diff_pct: np.ndarray
    U_m3: Optional[np.ndarray]
    belt_mean_diameter_mm: List[float]
    exceed: np.ndarray            # |diff| > U at the level
    touch_point_mm: float = 0.0   # b_l: touch point above the wall foot
    wall: WallModel = None
    bottom: Optional[BottomModel] = None
    warnings: List[str] = field(default_factory=list)


def compare(table: CalibrationTable, geometry: TankGeometry, params: TankParams,
            bottom: Optional[BottomSurvey] = None, uncertainty=None,
            node_step: float = 0.25) -> ModelComparison:
    warnings: List[str] = []
    wall = wall_model(geometry, table, params, node_step=node_step)
    s = np.sqrt(1 + table.eta ** 2)
    b_l = table.touch_point_mm
    levels = table.levels_mm
    h_mp = table.dead_cavity_height_mm
    z_top = (max(h_mp, table.unevenness_height_mm) if table.unevenness_height_mm is not None else h_mp) + b_l

    bm = None
    if table.dead_cavity_source == "bottom_survey" and bottom is not None:
        bm = bottom_model(bottom, wall_radius_mm=wall.radius_at(0.05).mean() * 1000)
        det_mp = details_volume(np.array([h_mp]), params, b_l)[0]
        V_base = bm.volume(np.minimum(levels, z_top - b_l)) - det_mp
    else:
        V_base = np.full_like(levels, table.dead_cavity_volume_m3, dtype=float)
        if table.dead_cavity_source:
            warnings.append("мёртвая полость в модели взята как в таблице (нет съёмки днища)")

    # wall part: cumulative integral of the section area, 1 mm step
    top = wall.seams[-1] * 1000.0
    zg = np.append(np.arange(z_top, top, 1.0), top)
    A = wall.area(zg / 1000.0)                       # m2
    cum = np.concatenate([[0.0], np.cumsum((A[1:] + A[:-1]) / 2 * np.diff(zg) * 1e-3)])
    z = levels + b_l
    V = V_base + s * np.interp(np.clip(z, z_top, top), zg, cum)

    # same corrections as the table by appendix D
    rho = params.liquid.stored_density_kg_m3
    tops = [bc.bottom_mm + bc.height_mm for bc in table.belts]
    hts = [bc.height_mm for bc in table.belts]
    th = [bc.thickness_mm for bc in table.belts]
    D1 = table.belts[0].diameter_mm
    dV = hydro_correction(z, tops, hts, th, D1, table.eta, rho)
    dV -= hydro_correction(np.array([h_mp + b_l]), tops, hts, th, D1, table.eta, rho)[0]
    V = V + dV
    V = V - (details_volume(levels, params, b_l) - details_volume(np.array([h_mp]), params, b_l)[0])

    mask = np.ones_like(levels, dtype=bool)
    if table.float_level_mm is not None:
        fc = params.floating_cover
        disp = fc.mass_kg / rho - (0.0 if fc.supports_on_bottom else fc.supports_volume_m3)
        V = np.where(levels > table.float_level_mm, V - disp, V)
        mask = levels > table.float_level_mm
        warnings.append("ниже уровня всплытия покрытия сравнение не проводится")

    t = params.wall_temperature_c if params.wall_temperature_c is not None else table.reference_temperature_c
    k_t = 1 + 2 * ALPHA_STEEL * (t - table.reference_temperature_c)
    V_fixed = table.dead_cavity_volume_m3 if (table.dead_cavity_source == "previous_table"
                                              and bm is None) else 0.0
    V = np.round(V_fixed + (V - V_fixed) / k_t, 3)

    diff = V - table.volumes_m3
    with np.errstate(divide="ignore", invalid="ignore"):
        pct = np.where(table.volumes_m3 > 0, diff / table.volumes_m3 * 100, 0.0)
    U = uncertainty.U_m3 if uncertainty is not None else None
    exceed = (np.abs(diff) > U) & mask if U is not None else np.zeros_like(mask)

    dmean = []
    dphi = 2 * np.pi / N_PHI
    for k in range(len(wall.node_h)):
        a = 0.5 * (wall.node_r[k] ** 2).sum(axis=1) * dphi
        dmean.append(float(2 * np.sqrt(a.mean() / np.pi) * 1000))

    if exceed.any():
        i = int(np.argmax(np.abs(diff) * exceed))
        warnings.append(
            f"модель расходится с таблицей больше расширенной неопределённости на {int(exceed.sum())} "
            f"уровнях; наибольшее {diff[i]:+.3f} м³ на {levels[i]:.0f} мм"
        )
    return ModelComparison(levels, V, table.volumes_m3, diff, pct, U, dmean, exceed, b_l, wall, bm, warnings)


# =========================
# Export
# =========================

def write_obj(cmp: ModelComparison, path, n_az: int = 180) -> None:
    """Wall (inner surface at the nodes) and bottom as a Wavefront OBJ, metres, tank frame."""
    wall = cmp.wall
    step = max(1, N_PHI // n_az)
    phi = wall.phi[::step]
    lines = ["# tank model, metres, axis = z, from the wall foot"]
    verts = []
    faces = []
    for k in range(len(wall.node_h)):
        rows = wall.node_r[k][:, ::step]
        hs = wall.node_h[k]
        base = len(verts)
        for i, h in enumerate(hs):
            for j, ph in enumerate(phi):
                verts.append((rows[i, j] * np.cos(ph), rows[i, j] * np.sin(ph), h))
        n = len(phi)
        if k > 0:                         # close the gap across the seam
            prev = base - n
            for j in range(n):
                a, b = prev + j, prev + (j + 1) % n
                faces.append((a, b, b + n, a + n))
        for i in range(len(hs) - 1):
            for j in range(n):
                a = base + i * n + j
                b = base + i * n + (j + 1) % n
                faces.append((a, b, b + n, a + n))
    if cmp.bottom is not None:
        base = len(verts)
        bl = cmp.touch_point_mm          # bottom z counts from the touch point
        for (x, y), zz in zip(cmp.bottom.xy, cmp.bottom.z):
            verts.append((x / 1000, y / 1000, (zz + bl) / 1000))
        for tri in cmp.bottom.triangles:
            faces.append(tuple(base + int(v) for v in tri))
    lines += [f"v {x:.4f} {y:.4f} {z:.4f}" for x, y, z in verts]
    lines += ["f " + " ".join(str(v + 1) for v in f) for f in faces]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def comparison_summary(cmp: ModelComparison, table: CalibrationTable) -> str:
    lines = ["Сверка с 3D-моделью (прил. Е):"]
    for bc, d in zip(table.belts, cmp.belt_mean_diameter_mm):
        lines.append(f"  пояс {bc.number:>2}: D по модели {d:8.0f} мм, по прил. Д {bc.diameter_mm:8.0f} мм "
                     f"({d - bc.diameter_mm:+.1f})")
    top = len(cmp.levels_mm) - 1
    for frac in (0.0, 0.25, 0.5, 1.0):
        j = int(round(frac * top))
        u = f", U = {cmp.U_m3[j]:.3f}" if cmp.U_m3 is not None else ""
        lines.append(f"  {cmp.levels_mm[j]:7.0f} мм: модель {cmp.model_m3[j]:10.3f}, таблица "
                     f"{cmp.table_m3[j]:10.3f}, разница {cmp.diff_m3[j]:+.3f} м³ ({cmp.diff_pct[j]:+.3f} %{u})")
    lines.append(f"  уровней с разницей больше U: {int(cmp.exceed.sum())} из {len(cmp.levels_mm)}")
    return "\n".join(lines)


def write_comparison_csv(cmp: ModelComparison, path) -> None:
    import csv
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["level_mm", "table_m3", "model_m3", "diff_m3", "diff_pct", "U_m3", "exceeds_U"])
        for i, h in enumerate(cmp.levels_mm):
            w.writerow([round(float(h)), f"{cmp.table_m3[i]:.3f}", f"{cmp.model_m3[i]:.3f}",
                        f"{cmp.diff_m3[i]:+.3f}", f"{cmp.diff_pct[i]:+.4f}",
                        f"{cmp.U_m3[i]:.3f}" if cmp.U_m3 is not None else "",
                        int(bool(cmp.exceed[i]))])
