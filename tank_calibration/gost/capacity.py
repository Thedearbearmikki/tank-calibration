"""
Tank capacity and calibration table by GOST R 8.996-2020, appendix D
(external measurements with a tachymeter), from the scan geometry and
the hand-entered parameters.

What comes from where
---------------------
* belt 1 outer circumference L_n: tape (D.12, with detour corrections)
  if entered, otherwise the scan;
* radial deviations of upper belts from belt 1 (D.17-D.19): difference of
  outer radii of circles fitted to all wall points of each belt, which is
  the mean over all generatrices and heights that D.18 approximates;
* inner circumferences and diameters (D.13, D.16, D.20, D.22) with wall,
  paint and coating thickness;
* hydrostatic deformation during calibration (D.14, D.15, D.21). D.21a is
  printed in the standard without L^2 and wall thickness; the
  dimensionally consistent form of D.15 is used for every belt:
  dr = rho * g * L^2 * (H - chi) / (4e3 * pi^2 * E * delta);
* belt heights from seam points with overlap correction (D.23, D.24);
* tilt degree eta from the tank axis (D.31 equivalent);
* belt volumes (D.52-D.57), hydrostatic correction for the stored liquid
  (D.58, D.59), floating cover (D.44-D.48), internal details, total
  capacity (D.60) and reduction to 15 or 20 C (D.61, D.62);
* dead cavity: from a previous table, the volumetric method, or the
  bottom survey (D.6, see bottom.py). With the bottom survey the volume
  follows the bottom up to max(h_mp, h_nd) and the belts above it (D.49,
  D.50), and a separate dead cavity table is made from the touch point
  to h_mp (16.2.5).

Levels H of the table count from the point where the dip weight touches
the bottom (b_l above the lowest point of the wall). All lengths are in
millimetres and volumes in cubic metres, as in the standard.

Author: tank-calibration project
"""

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ..geometry.axis import fit_circle_xy_robust
from ..params import TankParams
from .belts import TankGeometry
from .bottom import BottomSurvey

G = 9.8066           # m/s2
E_STEEL = 2.1e11     # Pa
ALPHA_STEEL = 12.5e-6  # 1/C, D.61/D.62


@dataclass
class BeltCalc:
    number: int
    height_mm: float              # h_k after overlap correction
    bottom_mm: float              # level of the lower edge, from the bottom
    radius_dev_mm: float          # outer radius minus belt 1 outer radius
    thickness_mm: float
    inner_circumference_mm: float
    hydro_dr_mm: float            # radius increase by liquid at calibration
    diameter_mm: float            # undeformed inner diameter
    coefficient_m3_per_mm: float = 0.0


@dataclass
class CalibrationTable:
    levels_mm: np.ndarray         # from the touch point, step 10 mm
    volumes_m3: np.ndarray        # at the reference temperature, 0.001 m3
    belts: List[BeltCalc]
    outer_circumference_mm: float
    circumference_source: str     # "tape" or "scan"
    eta: float
    touch_point_mm: float
    dead_cavity_height_mm: float
    dead_cavity_volume_m3: float
    reference_temperature_c: int
    float_level_mm: Optional[float] = None
    unevenness_height_mm: Optional[float] = None
    dead_cavity_source: str = ""
    # table of the dead cavity itself, from the touch point to h_mp (16.2.5)
    dead_cavity_levels_mm: np.ndarray = field(default_factory=lambda: np.zeros(0))
    dead_cavity_volumes_m3: np.ndarray = field(default_factory=lambda: np.zeros(0))
    warnings: List[str] = field(default_factory=list)

    def volume_at(self, level_mm: float) -> float:
        return float(np.interp(level_mm, self.levels_mm, self.volumes_m3))


# =========================
# Pieces
# =========================

def belt_radii_from_scan(geometry: TankGeometry, margin: float = 0.1) -> List[float]:
    """Outer radius (m) of a circle fitted to the wall points of each belt."""
    w = geometry.wall
    seams = geometry.levels.seams
    radii = []
    for k in range(len(seams) - 1):
        lo, hi = seams[k] + margin, seams[k + 1] - margin
        pts = w[(w[:, 2] >= lo) & (w[:, 2] <= hi)]
        if len(pts) < 5:
            radii.append(np.nan)
            continue
        a = np.radians(pts[:, 0])
        xy = np.column_stack([pts[:, 1] * np.cos(a), pts[:, 1] * np.sin(a)])
        radii.append(fit_circle_xy_robust(xy)[2])
    return radii


def belt_heights(raw_mm: List[float], params: TankParams) -> List[float]:
    """D.23, D.24: h_k = th_k - S_k * h_ov,k + S_k+1 * h_ov,k+1."""
    b = params.belts
    out = []
    for k, h in enumerate(raw_mm):
        v = h - b[k].overlap_sign * b[k].overlap_mm
        if k + 1 < len(b):
            v += b[k + 1].overlap_sign * b[k + 1].overlap_mm
        out.append(v)
    return out


def hydro_dr(rho, L_mm, H_mm, chi_mm, delta_mm, ring=False) -> float:
    """Radius increase (mm) of a belt by a liquid column H - chi (D.15)."""
    if not rho or H_mm is None or H_mm < 3000 or chi_mm >= H_mm:
        return 0.0
    dr = rho * G * L_mm ** 2 * (H_mm - chi_mm) / (4e3 * np.pi ** 2 * E_STEEL * delta_mm)
    return dr * (0.4 if ring else 1.0)


def hydro_correction(levels_mm, tops_mm, heights, thicknesses, D1, eta, rho) -> np.ndarray:
    """
    D.58, D.59: capacity increase by the stored liquid, computed at belt
    tops and interpolated linearly inside belts. Levels and tops count
    from the bottom. As printed in D.58, at the top of belt k the upper
    belts are summed for n = 2..k-1 (the filled belt k itself is not).
    """
    if not rho:
        return np.zeros_like(levels_mm, dtype=float)
    A2 = rho * G * np.pi * D1 ** 3 * np.sqrt(1 + eta ** 2) / (4e12 * E_STEEL)
    h1, d1 = heights[0], thicknesses[0]
    dv = [0.0]
    for k in range(1, len(heights) + 1):
        H = tops_mm[k - 1]
        s = 0.8 * h1 / d1 * (H - h1 / 2)
        z = h1
        for n in range(2, k):
            hn, dn = heights[n - 1], thicknesses[n - 1]
            s += hn / dn * (H - (z + hn / 2))
            z += hn
        dv.append(A2 * s)
    return np.interp(levels_mm, [0.0] + list(tops_mm), dv)


def details_volume(levels_mm, params: TankParams, b_l: float) -> np.ndarray:
    """Volume of internal details below each level, spread evenly in height."""
    v = np.zeros_like(levels_mm, dtype=float)
    for d in params.internal_details:
        lo, hi = d.h_from_mm, d.h_to_mm
        if hi <= lo:
            v += np.where(levels_mm >= lo, d.volume_m3, 0.0)
        else:
            v += d.volume_m3 * np.clip((levels_mm - lo) / (hi - lo), 0.0, 1.0)
    return v


# =========================
# Public API
# =========================

def calibration_table(
    geometry: TankGeometry,
    params: TankParams,
    step_mm: float = 10.0,
    bottom: Optional[BottomSurvey] = None,
) -> CalibrationTable:
    """
    Calibration table at the reference temperature, step ``step_mm``.
    ``bottom`` is the bottom survey, needed when the dead cavity source is
    "bottom_survey" (D.6, D.49, D.50).
    """
    warnings: List[str] = list(geometry.warnings)
    n = len(geometry.levels.heights)
    if n == 0:
        raise ValueError("нет высот поясов: снимите швы (belt) или задайте пояса")
    if len(params.belts) != n:
        raise ValueError(
            f"в параметрах {len(params.belts)} поясов, по скану {n}: приведите в соответствие"
        )
    for b in params.belts:
        if b.thickness is None:
            raise ValueError(f"пояс {b.number}: не задана толщина стенки")

    eta = geometry.tilt.eta
    s = np.sqrt(1 + eta ** 2)
    dc = params.dead_cavity
    use_bottom = dc.source == "bottom_survey" and bottom is not None
    if dc.source == "bottom_survey" and bottom is None:
        warnings.append("мёртвая полость по съёмке днища: файл съёмки не прочитан")
    if use_bottom:
        warnings += [f"днище: {m}" for m in bottom.warnings]
    if params.touch_point_height_mm is not None:
        b_l = params.touch_point_height_mm
        if use_bottom and abs(bottom.touch_point_height_mm - b_l) > 3:
            warnings.append(
                f"b_л по съёмке днища {bottom.touch_point_height_mm:.0f} мм, в параметрах {b_l:.0f} мм: "
                "взято из параметров"
            )
    elif use_bottom:
        b_l = bottom.touch_point_height_mm
    else:
        b_l = 0.0
        warnings.append("высота точки касания (b_л) не задана: уровни отсчитываются от низа стенки")

    # heights and seam levels from the bottom
    raw = list(np.asarray(geometry.levels.heights) * 1000.0)
    heights = belt_heights(raw, params)
    tops = list(np.cumsum(heights))
    bottoms = [0.0] + tops[:-1]

    # circumference of belt 1
    if params.tape_circumference_mm:
        L_n, src = params.tape_circumference_mm, "tape"
        scan_L = geometry.circumference.length_profile * 1000.0
        rel = (scan_L - L_n) / L_n * 100
        if abs(rel) > 0.05:
            warnings.append(
                f"длина окружности по скану {scan_L:.0f} мм отличается от рулетки "
                f"{L_n:.0f} мм на {rel:+.3f} %"
            )
    else:
        L_n, src = geometry.circumference.length_profile * 1000.0, "scan"

    radii = belt_radii_from_scan(geometry)
    r1 = radii[0] if np.isfinite(radii[0]) else geometry.circumference.radius
    lq = params.liquid
    belts: List[BeltCalc] = []
    for k, b in enumerate(params.belts):
        dev = 0.0 if k == 0 else (radii[k] - r1) * 1000.0
        if not np.isfinite(dev):
            dev = 0.0
            warnings.append(f"пояс {k + 1}: нет точек стенки, отклонение от 1-го пояса принято 0")
        L_in = L_n + 2 * np.pi * dev - 2 * np.pi * (b.thickness + b.paint_mm + b.coating_mm)
        chi = 0.75 * heights[0] if k == 0 else bottoms[k] + heights[k] / 2 - b_l
        dr = hydro_dr(lq.density_kg_m3, L_in, lq.level_mm, chi, b.thickness, b.stiffening_ring)
        L_c = L_in - 2 * np.pi * dr
        belts.append(BeltCalc(
            number=b.number, height_mm=heights[k], bottom_mm=bottoms[k],
            radius_dev_mm=dev, thickness_mm=b.thickness,
            inner_circumference_mm=L_in, hydro_dr_mm=dr, diameter_mm=L_c / np.pi,
        ))

    # dead cavity. Up to h_top the volume comes from the bottom itself
    # (D.49, D.50: up to max(h_mp, h_nd)), above it from the belts.
    h_nd = None
    mp_levels = np.zeros(0)
    mp_vols = np.zeros(0)
    bottom_vol = None
    if use_bottom:
        h_mp = bottom.dead_cavity_height_mm
        if h_mp is None:
            h_mp = dc.height
            if h_mp is None:
                h_mp = 0.0
                warnings.append("нет среза ПРП (pipe) в съёмке днища и высоты мёртвой полости в параметрах")
        elif dc.height is not None and abs(dc.height - h_mp) > 1:
            warnings.append(
                f"высота мёртвой полости по съёмке днища {h_mp:.0f} мм, в параметрах {dc.height:.0f} мм: "
                "взята по съёмке"
            )
        h_mp = round(h_mp)
        h_nd = round(bottom.unevenness_height_mm)
        h_top = max(h_mp, h_nd)
        det_mp = details_volume(np.array([h_mp]), params, b_l)[0]

        def bottom_vol(lv):
            return bottom.volume(lv) - det_mp

        V_mp = float(bottom_vol(h_mp))
        mp_levels = np.arange(0.0, h_mp, step_mm)
        mp_levels = np.concatenate([mp_levels, [h_mp]]) if h_mp > 0 else np.zeros(0)
        mp_vols = bottom.volume(mp_levels) - details_volume(mp_levels, params, b_l)
    elif dc.source == "volumetric" and dc.doses and dc.height is not None:
        lv = [d.level_mm for d in dc.doses]
        vv = [d.volume_m3 for d in dc.doses]
        h_mp = dc.height
        V_mp = float(np.interp(h_mp, lv, vv))
        mp_levels = np.concatenate([np.arange(max(lv[0], 0.0), h_mp, step_mm), [h_mp]])
        mp_vols = np.interp(mp_levels, lv, vv)
    elif dc.source == "previous_table" and dc.height is not None and dc.volume_m3 is not None:
        h_mp, V_mp = dc.height, dc.volume_m3
    else:
        h_mp, V_mp = 0.0, 0.0
        warnings.append(
            "мёртвая полость не задана: таблица начинается от точки касания с нулевой вместимостью"
        )
    if bottom_vol is None:
        h_top = h_mp

    # levels from the touch point
    H_max = tops[-1] - b_l
    start = np.ceil(h_mp / step_mm) * step_mm
    levels = np.arange(start, H_max + 1e-6, step_mm)
    if levels[0] > h_mp:
        levels = np.concatenate([[h_mp], levels])
    z = levels + b_l                        # from the bottom
    z_mp = h_mp + b_l
    z_top = h_top + b_l

    # geometric volume: the bottom part up to h_top, the belts above it
    if bottom_vol is None:
        V = np.full_like(levels, V_mp, dtype=float)
    else:
        V = bottom_vol(np.minimum(levels, h_top))
    for bc in belts:
        lo = np.maximum(bc.bottom_mm, z_top)
        hi = np.minimum(bc.bottom_mm + bc.height_mm, z)
        V += np.pi * bc.diameter_mm ** 2 * s / 4e9 * np.clip(hi - lo, 0.0, None)

    # hydrostatic correction for the stored liquid
    rho_x = lq.stored_density_kg_m3
    if not rho_x:
        warnings.append("нет плотности хранимой жидкости: поправка на гидростатику не учтена")
    dV = hydro_correction(z, tops, heights, [b.thickness_mm for b in belts],
                          belts[0].diameter_mm, eta, rho_x)
    dV -= hydro_correction(np.array([z_mp]), tops, heights,
                           [b.thickness_mm for b in belts], belts[0].diameter_mm, eta, rho_x)[0]
    V += dV

    # internal details above the dead cavity
    V -= details_volume(levels, params, b_l) - details_volume(np.array([h_mp]), params, b_l)[0]

    # floating cover: below the float level the volume grows linearly to
    # V_mp + V_float, above it the displaced volume stays subtracted
    H_float = None
    fc = params.floating_cover
    if params.tank.type in ("pontoon", "floating_roof") and fc and rho_x and fc.mass_kg:
        V_p = fc.mass_kg / rho_x
        V_sup = 0.0 if fc.supports_on_bottom else fc.supports_volume_m3
        area = np.pi * (fc.diameter_mm ** 2 - sum(d ** 2 for d in fc.hole_diameters_mm)) / 4e9
        H_p = fc.lower_position_mm - b_l
        H_float = H_p + (V_p - V_sup) / area
        disp = V_p - V_sup
        geo_at_float = float(np.interp(H_float, levels, V))
        V_float_total = geo_at_float - disp
        below = levels <= H_float
        V[below] = V_mp + (V_float_total - V_mp) * (levels[below] - h_mp) / max(H_float - h_mp, 1e-9)
        V[~below] -= disp
    elif params.tank.type in ("pontoon", "floating_roof"):
        warnings.append("плавающее покрытие не учтено: нет массы покрытия или плотности продукта")

    # reduction to the reference temperature
    t = params.wall_temperature_c
    t_ref = params.tank.reference_temperature_c
    if t is None:
        warnings.append(f"нет температуры стенки: принята {t_ref} °С, приведение не выполнено")
        t = t_ref
    # the dead cavity from a previous table is already at the reference
    # temperature; only the capacity measured now is reduced
    k_t = 1 + 2 * ALPHA_STEEL * (t - t_ref)
    V_fixed = V_mp if dc.source == "previous_table" and not use_bottom else 0.0
    V = np.round(V_fixed + (V - V_fixed) / k_t, 3)
    if len(mp_vols):
        mp_vols = np.round(mp_vols / k_t, 3)
        V_mp = float(mp_vols[-1])

    # capacity per mm in each belt (from the table itself)
    for bc in belts:
        lo = max(bc.bottom_mm - b_l, h_mp)
        hi = min(bc.bottom_mm + bc.height_mm - b_l, levels[-1])
        if hi > lo:
            bc.coefficient_m3_per_mm = (
                np.interp(hi, levels, V) - np.interp(lo, levels, V)
            ) / (hi - lo)

    if not params.base_height_measurements_mm:
        warnings.append("базовая высота не измерена: таблица не соответствует ГОСТ")

    return CalibrationTable(
        levels_mm=levels, volumes_m3=V, belts=belts,
        outer_circumference_mm=L_n, circumference_source=src, eta=eta,
        touch_point_mm=b_l, dead_cavity_height_mm=h_mp, dead_cavity_volume_m3=V_mp,
        reference_temperature_c=t_ref, float_level_mm=H_float,
        unevenness_height_mm=h_nd, dead_cavity_source=dc.source if (use_bottom or V_mp) else "",
        dead_cavity_levels_mm=mp_levels, dead_cavity_volumes_m3=mp_vols, warnings=warnings,
    )
