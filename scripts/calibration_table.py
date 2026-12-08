"""
Calibration table of a tank from its survey and parameter file.

Usage (from the repository root):
    python -m scripts.calibration_table data/params/<site>/<date>_tank-<N>.json [--step 10] [--force]

Parameter errors stop the calculation; --force builds the table anyway
(for trials only).

The survey is taken from "tank.survey" in the parameter file, the bottom
survey from "dead_cavity.bottom_survey" when the dead cavity source is
"bottom_survey". Writes
out/tables/<date>_tank-<N>.xlsx (level - capacity only, for level gauge
software) and .csv, <stem>_u.csv with the capacity uncertainty at each
level (appendix I), and prints the belt summary.
"""

import sys
from pathlib import Path

from tank_calibration import params as tp
from tank_calibration.io.survey import read_survey
from tank_calibration.gost import analyse_tank, calibration_table
from tank_calibration.gost.bottom import read_bottom
from tank_calibration.gost.export import (
    summary, uncertainty_summary, write_level_volume_csv, write_level_volume_xlsx,
    write_uncertainty_csv,
)
from tank_calibration.gost.uncertainty import capacity_uncertainty
from scripts.gost_belts import _xyz, plane_a_point


def main(path: str = "", *args) -> None:
    if not path:
        print(__doc__)
        sys.exit(2)
    step = float(args[args.index("--step") + 1]) if "--step" in args else 10.0
    p = tp.load(path)
    chk = tp.check(p)
    for m in chk.errors:
        print(f"  ✗ {m}")
    for m in chk.warnings:
        print(f"  ! {m}")
    if not chk.ok and "--force" not in args:
        sys.exit("в параметрах есть ошибки: таблица не строится (--force, чтобы построить всё равно)")
    survey = read_survey(p.tank.survey)
    tank = next((t for t in survey.tanks if t.name.replace("?", "x") == p.tank.id), None)
    if tank is None:
        sys.exit(f"в съёмке {p.tank.survey} нет резервуара {p.tank.id}")
    g = analyse_tank(
        tank.wall, _xyz(tank.features.get("belt", [])), plane_a_point(tank),
        _xyz(tank.features.get("circ", [])), capacity_m3=p.tank.nominal_capacity_m3,
    )
    bottom = None
    if p.dead_cavity.source == "bottom_survey" and p.dead_cavity.bottom_survey:
        bottom = read_bottom(p.dead_cavity.bottom_survey, capacity_m3=p.tank.nominal_capacity_m3)
    table = calibration_table(g, p, step_mm=step, bottom=bottom)
    unc = capacity_uncertainty(table, g, p, bottom=bottom)
    print(summary(table))
    print(uncertainty_summary(table, unc))
    for m in table.warnings + unc.warnings:
        print(f"  ! {m}")
    stem = Path(path).stem
    out = Path("out/tables")
    write_level_volume_xlsx(table, out / f"{stem}.xlsx")
    write_level_volume_csv(table, out / f"{stem}.csv")
    write_uncertainty_csv(table, unc, out / f"{stem}_u.csv")
    print(f"-> {out / (stem + '.xlsx')}, {out / (stem + '.csv')}, {out / (stem + '_u.csv')}")


if __name__ == "__main__":
    main(*sys.argv[1:])
