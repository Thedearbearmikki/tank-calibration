"""
Standard uncertainty of the tank capacity at each level of the table,
GOST R 8.996-2020 appendix I (processing by appendix D, total station),
up to I.76.

Inputs are the accuracy figures of ``params.accuracy`` (table I.1), the
scan geometry and the calibration table. The scan replaces the
generatrix-by-generatrix readings of section 13, so the uncertainty of
the radii comes from the circle fits of the wall points of each belt;
everything else follows table I.2. Places where the printed formulas
are dimensionally inconsistent and a corrected form is used are listed
in docs/uncertainty.md.

All lengths in millimetres, volumes in cubic metres.

Author: tank-calibration project
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from ..geometry.axis import fit_circle_xy_robust
from ..params import Accuracy, TankParams
from .belts import TankGeometry
from .bottom import BottomSurvey, bottom_volume_uncertainty
from .capacity import ALPHA_STEEL, CalibrationTable, E_STEEL, details_volume, hydro_correction

U_PI = 0.000012      # I.30
S_FIT = 0.001        # s, table I.1, mm

# 6.1.2: capacity uncertainty the method provides, % (by nominal capacity)
LIMITS = ((3000, 0.20), (4999, 0.15), (float("inf"), 0.10))


@dataclass
class Uncertainty:
    levels_mm: np.ndarray
    u_m3: np.ndarray                  # standard uncertainty, I.76
    U_m3: np.ndarray                  # expanded, k
    rel_pct: np.ndarray               # U / V, %
    k: float
    inputs: Dict[str, float] = field(default_factory=dict)   # u of the inputs, mm or 1
    belts_u_D_mm: List[float] = field(default_factory=list)
    belts_u_h_mm: List[float] = field(default_factory=list)
    limit_pct: Optional[float] = None
    warnings: List[str] = field(default_factory=list)

    def at(self, level_mm: float) -> float:
        return float(np.interp(level_mm, self.levels_mm, self.u_m3))


def tape_U_mm(length_m: float, tape_class: int) -> float:
    """U^ML of a tape by GOST 7502 for a segment of ``length_m`` (table I.1)."""
    n = max(1, int(np.ceil(length_m)))
    if tape_class == 3:
        return 0.40 + 0.20 * (n - 1)
    return 0.30 + 0.15 * (n - 1)


def tape_e1_mm(length_mm: float) -> float:
    """e1, table I.3."""
    for lim, e1 in ((25000, 2), (50000, 3), (100000, 5), (200000, 6)):
        if length_mm <= lim:
            return e1
    return 8


def distance_u(acc: Accuracy, distance_m: float) -> float:
    """u(l) = U(l)/k, I.2."""
    return (acc.distance_U_mm + acc.distance_U_ppm * distance_m * 1e-3) / acc.coverage_k


def angle_u(acc: Accuracy) -> float:
    """u(phi) = u(V), rad, I.3."""
    return np.pi / 180 * np.hypot(acc.angle_U_arcsec / 3600 / (2 * np.sqrt(3)),
                                  acc.vertical_axis_arcsec / 3600 / np.sqrt(3))


def belt_fit_u(geometry: TankGeometry, u_pt: float, margin: float = 0.1) -> List[float]:
    """
    u(R) of each belt circle (mm) from the covariance of the circle fit with
    the scatter of the wall points about it (not below the point
    uncertainty), plus the fitting term s/sqrt(n) (I.12, I.14, I.18 in the
    form for n scan points instead of N+1 generatrices).
    """
    w = geometry.wall
    seams = geometry.levels.seams
    out = []
    for k in range(len(seams) - 1):
        lo, hi = seams[k] + margin, seams[k + 1] - margin
        pts = w[(w[:, 2] >= lo) & (w[:, 2] <= hi)]
        if len(pts) < 5:
            out.append(np.nan)
            continue
        a = np.radians(pts[:, 0])
        xy = np.column_stack([pts[:, 1] * np.cos(a), pts[:, 1] * np.sin(a)])
        cx, cy, r = fit_circle_xy_robust(xy)
        dx, dy = xy[:, 0] - cx, xy[:, 1] - cy
        rr = np.hypot(dx, dy)
        res = (rr - r) * 1000.0
        sigma = max(float(np.std(res)), u_pt)
        # covariance of (cx, cy, r) of the linearised fit: a short arc
        # constrains the radius worse than a full circle
        J = np.column_stack([-dx / rr, -dy / rr, -np.ones_like(rr)])
        try:
            cov = sigma ** 2 * np.linalg.inv(J.T @ J)
            u_r = float(np.sqrt(cov[2, 2]))
        except np.linalg.LinAlgError:
            u_r = sigma
        n = len(pts)
        out.append(float(np.sqrt(u_r ** 2 + S_FIT ** 2 / n)))
    return out


def capacity_uncertainty(
    table: CalibrationTable,
    geometry: TankGeometry,
    params: TankParams,
    bottom: Optional[BottomSurvey] = None,
) -> Uncertainty:
    acc = params.accuracy
    warnings: List[str] = []
    k = acc.coverage_k
    levels = table.levels_mm
    b_l = table.touch_point_mm
    s = np.sqrt(1 + table.eta ** 2)
    eta = table.eta

    u_l = distance_u(acc, acc.sight_distance_m)
    u_phi = angle_u(acc)
    d_mm = acc.sight_distance_m * 1000.0
    u_pt = float(np.hypot(u_l, u_phi * d_mm))

    # ---- belt 1 circumference and diameter (I.21-I.30) ----
    L = table.outer_circumference_mm
    if table.circumference_source == "tape":
        S_lay = max(1, int(np.ceil(L / (acc.tape_length_m * 1000.0))))
        e = acc.tape_division_mm
        u_read = e * np.sqrt(S_lay / 12)                    # I.21
        u_pos = tape_e1_mm(L) / (2 * np.sqrt(3))            # I.22
        u_join = e * np.sqrt(S_lay / 12)                    # I.23
        seg = min(L / 1000.0, acc.tape_length_m)
        u_ML = tape_U_mm(seg, acc.tape_class) / np.sqrt(3) * np.sqrt(S_lay)
        u_L = np.sqrt((u_read ** 2 + u_pos ** 2 + u_join ** 2) / 3 + (2 * u_ML) ** 2)  # I.25
    else:
        u_R1 = belt_fit_u(geometry, u_pt)[0]
        if not np.isfinite(u_R1):
            u_R1 = u_pt
        # a constant distance error shifts the whole circle
        u_L = 2 * np.pi * float(np.hypot(u_R1, u_l))
    u_R = belt_fit_u(geometry, u_pt)

    def u_delta(b) -> float:                                # I.26
        parts = [acc.thickness_U_mm]
        if b.paint_mm:
            parts.append(acc.paint_U_mm)
        if b.coating_mm:
            parts.append(acc.paint_U_mm)
        return float(np.sqrt(sum(x ** 2 for x in parts)) / (2 * np.sqrt(3)))

    pb = params.belts
    L_in1 = table.belts[0].inner_circumference_mm
    u_Lin = np.hypot(u_L, 2 * np.pi * u_delta(pb[0]))       # I.28
    u_D1 = np.hypot(u_Lin / np.pi, L_in1 * U_PI / np.pi ** 2)  # I.30

    # upper belts: D_k = L/pi + 2 a_k - 2 delta_k, a_k = R_k - R_1 from the fits
    u_D = [float(u_D1)]
    for i in range(1, len(table.belts)):
        ua = np.hypot(u_R[i], u_R[0]) if np.isfinite(u_R[i]) and np.isfinite(u_R[0]) else u_pt
        u_D.append(float(np.sqrt((u_L / np.pi) ** 2 + (2 * ua) ** 2 + (2 * u_delta(pb[i])) ** 2)))

    # ---- heights (I.20, corrected) ----
    e_aim = acc.display_mm / (2 * np.sqrt(3))
    tops = [bc.bottom_mm + bc.height_mm for bc in table.belts]
    seam_levels = [0.0] + tops

    def u_th(h_mm: float) -> float:
        l = np.hypot(d_mm, h_mm)
        return float(np.sqrt((u_l * h_mm / l) ** 2 + (u_phi * d_mm) ** 2 + e_aim ** 2))

    u_seam = [u_th(h) for h in seam_levels]
    u_h = [float(np.hypot(u_seam[i], u_seam[i + 1])) for i in range(len(table.belts))]

    # ---- tilt (I.40) ----
    dl = eta * L / np.pi
    u_eta = float(np.pi * u_l / L) if dl < 1e-9 else float(
        eta * np.hypot(u_l / dl, u_L / L))

    # ---- belt volumes (I.61, I.62) at each level ----
    z = levels + b_l
    z_top = (table.dead_cavity_height_mm if table.unevenness_height_mm is None
             else max(table.dead_cavity_height_mm, table.unevenness_height_mm)) + b_l
    var = np.zeros_like(levels, dtype=float)
    for i, bc in enumerate(table.belts):
        lo = max(bc.bottom_mm, z_top)
        hi = bc.bottom_mm + bc.height_mm
        if hi <= lo:
            continue
        H = np.clip(z - lo, 0.0, hi - lo)
        full = z >= hi
        uH = np.where(full, u_h[i], u_seam[i])
        D = bc.diameter_mm
        c_D = np.pi * D * H * s / 2e9 * u_D[i]
        c_H = np.pi * D ** 2 * s / 4e9 * uH * (H > 0)
        c_eta = np.pi * D ** 2 * H / 4e9 * eta * u_eta / s
        var += c_D ** 2 + c_H ** 2 + c_eta ** 2

    # ---- dead cavity (I.54-I.56) ----
    h_mp = table.dead_cavity_height_mm
    u_mp = 0.0
    src = table.dead_cavity_source
    if src == "bottom_survey" and bottom is not None:
        # h_mp = th_pipe - b_n, each the mean of two readings: u = u(l)
        u_mp = float(bottom_volume_uncertainty(bottom, h_mp, u_l, u_phi, u_l))
        # between h_mp and h_nd (when the bottom is higher) the volume still
        # follows the bottom; its own scatter is added on top of u(V_mp)
        if z_top - b_l > h_mp:
            below = np.minimum(levels, z_top - b_l)
            extra = (bottom_volume_uncertainty(bottom, below, u_l, u_phi, 0.0) ** 2
                     - bottom_volume_uncertainty(bottom, h_mp, u_l, u_phi, 0.0) ** 2)
            var += np.clip(extra, 0.0, None)
    elif src in ("previous_table", "volumetric") and table.dead_cavity_volume_m3:
        warnings.append(
            "неопределённость мёртвой полости из предыдущей ГТ или по дозам не задана: принята 0"
        )
    var += u_mp ** 2

    # ---- internal details ----
    if params.internal_details:
        u_det = acc.detail_U_m3 / np.sqrt(3)
        for d in params.internal_details:
            share = details_volume(levels, TankParams(internal_details=[d]), b_l) / max(d.volume_m3, 1e-12)
            var += (u_det * share) ** 2

    # ---- hydrostatic correction (I.66-I.69) ----
    rho = params.liquid.stored_density_kg_m3
    if rho:
        heights = [bc.height_mm for bc in table.belts]
        dV = hydro_correction(z, tops, heights, [bc.thickness_mm for bc in table.belts],
                              table.belts[0].diameter_mm, eta, rho)
        u_E = acc.modulus_e_pa / (2 * np.sqrt(3))
        rel = np.sqrt((acc.density_U_kg_m3 / k / rho) ** 2
                      + (3 * u_D1 / table.belts[0].diameter_mm) ** 2
                      + (eta ** 2 * u_eta / (1 + eta ** 2)) ** 2
                      + (u_E / E_STEEL) ** 2)
        var += (dV * rel) ** 2

    # ---- floating cover (I.58) ----
    fc = params.floating_cover
    if table.float_level_mm is not None and fc and rho and fc.mass_kg:
        disp = fc.mass_kg / rho
        var += np.where(levels >= table.float_level_mm,
                        (2 * u_D1 / table.belts[0].diameter_mm * disp) ** 2, 0.0)

    # ---- reduction to 15/20 C (I.73-I.76) ----
    t = params.wall_temperature_c
    t0 = table.reference_temperature_c
    if t is None:
        t = t0
    kt = 1 + 2 * ALPHA_STEEL * (t - t0)
    V_cal = table.volumes_m3 * kt
    u_V = np.sqrt(var) / kt
    u_alpha = acc.alpha_e / (2 * np.sqrt(3))                # I.15
    u_t = np.hypot(acc.wall_temperature_e_c / (2 * np.sqrt(3)),       # I.63
                   acc.wall_temperature_spread_c / (2 * np.sqrt(3)))  # I.16
    u_a = 2 * u_alpha * V_cal * abs(t - t0) / kt ** 2
    u_tt = 2 * u_t * V_cal * ALPHA_STEEL / kt ** 2
    u = np.sqrt(u_V ** 2 + u_a ** 2 + u_tt ** 2)            # I.76

    U = k * u
    with np.errstate(divide="ignore", invalid="ignore"):
        rel_pct = np.where(table.volumes_m3 > 0, U / table.volumes_m3 * 100, 0.0)

    limit = None
    cap = params.tank.nominal_capacity_m3
    if cap:
        limit = next(p for c, p in LIMITS if cap <= c)
        if rel_pct[-1] > limit:
            warnings.append(
                f"расширенная неопределённость вместимости на верхнем уровне {rel_pct[-1]:.3f} % "
                f"больше {limit:.2f} % (ГОСТ Р 8.996, 6.1.2)"
            )

    return Uncertainty(
        levels_mm=levels, u_m3=u, U_m3=U, rel_pct=rel_pct, k=k,
        inputs={
            "u_l_mm": float(u_l), "u_phi_rad": float(u_phi), "u_point_mm": u_pt,
            "u_L_mm": float(u_L), "u_D1_mm": float(u_D1), "u_eta": u_eta,
            "u_dead_cavity_m3": u_mp, "u_t_c": float(u_t),
        },
        belts_u_D_mm=u_D, belts_u_h_mm=u_h, limit_pct=limit, warnings=warnings,
    )
