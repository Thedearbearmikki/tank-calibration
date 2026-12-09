"""Calculation results as JSON for the course viewer and other programs."""

import json
from pathlib import Path

import numpy as np

from .gost8996 import Calculation, tank_designation


def viewer_dict(c: Calculation) -> dict:
    p, g, t, u = c.params, c.geometry, c.table, c.uncertainty
    return {
        "tank": {"id": p.tank.id, "site": p.tank.site, "date": p.tank.date,
                 "designation": tank_designation(p), "type": p.tank.type,
                 "nominal_capacity_m3": p.tank.nominal_capacity_m3},
        "standard": p.tank.standard,
        "reference_temperature_c": t.reference_temperature_c,
        "eta": t.eta, "tilt_direction_deg": float(g.tilt.phi),
        "touch_point_mm": t.touch_point_mm,
        "outer_circumference_mm": t.outer_circumference_mm,
        "circumference_source": t.circumference_source,
        "dead_cavity": {"source": t.dead_cavity_source, "height_mm": t.dead_cavity_height_mm,
                        "volume_m3": t.dead_cavity_volume_m3,
                        "levels_mm": np.asarray(t.dead_cavity_levels_mm).tolist(),
                        "volumes_m3": np.asarray(t.dead_cavity_volumes_m3).tolist()},
        "belts": [{"number": b.number, "bottom_mm": b.bottom_mm, "height_mm": b.height_mm,
                   "inner_diameter_mm": b.diameter_mm, "thickness_mm": b.thickness_mm,
                   "radius_deviation_mm": b.radius_dev_mm,
                   "capacity_per_mm_m3": b.coefficient_m3_per_mm,
                   "u_diameter_mm": u.belts_u_D_mm[i], "u_height_mm": u.belts_u_h_mm[i]}
                  for i, b in enumerate(t.belts)],
        "table": {"levels_mm": t.levels_mm.tolist(), "volumes_m3": t.volumes_m3.tolist(),
                  "u_m3": np.round(u.u_m3, 4).tolist(), "U_pct": np.round(u.rel_pct, 4).tolist(),
                  "k": u.k},
        "warnings": list(t.warnings) + list(u.warnings),
    }


def write_viewer_json(c: Calculation, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(viewer_dict(c), ensure_ascii=False, indent=1), encoding="utf-8")
