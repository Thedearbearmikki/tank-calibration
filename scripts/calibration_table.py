"""
Calibration table of a tank from its survey and parameter file.

Usage (from the repository root):
    python -m scripts.calibration_table data/params/<site>/<date>_tank-<N>.json [--step 10] [--force]
        [--docs] [--no-pdf] [--model3d]

Parameter errors stop the calculation; --force builds the table anyway
(for trials only).

The survey is taken from "tank.survey" in the parameter file, the bottom
survey from "dead_cavity.bottom_survey" when the dead cavity source is
"bottom_survey". Writes
out/tables/<date>_tank-<N>.xlsx (level - capacity only, for level gauge
software) and .csv, <stem>_u.csv with the capacity uncertainty at each
level (appendix I), and prints the belt summary.

--docs also writes the documents by the GOST R 8.996 forms to
out/docs/<stem>/: protocol (app. B), calibration table with title page
(app. G), processing journal (app. L) and, when the previous base height
is given, the base height act (app. V), each as xlsx, docx and pdf
(pdf needs LibreOffice; --no-pdf skips it), plus <stem>.json with the
results for the viewer.

--model3d cross-checks the table with a 3D model of the tank (appendix E):
prints the belt diameters and capacities by the model, writes
out/tables/<stem>_3d.csv (table, model, difference, U at every level) and
out/tables/<stem>.obj (wall and bottom surfaces, metres).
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
    if "--docs" in args and step != 10.0:
        sys.exit("документы по формам ГОСТ строятся только с шагом 10 мм (посантиметровая таблица)")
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

    if "--docs" in args:
        from tank_calibration.report import (
            Calculation, all_documents, write_docx, write_pdf, write_viewer_json, write_xlsx,
        )
        calc = Calculation(p, g, table, unc, bottom)
        dd = Path("out/docs") / stem
        for name, doc in all_documents(calc).items():
            write_xlsx([doc], dd / f"{name}.xlsx")
            write_docx([doc], dd / f"{name}.docx")
            if "--no-pdf" not in args and not write_pdf([doc], dd / f"{name}.pdf"):
                print("  ! LibreOffice не найден: pdf не создан")
        write_viewer_json(calc, dd / f"{stem}.json")
        print(f"-> {dd}/")

    if "--model3d" in args:
        from tank_calibration.gost.model3d import (
            compare, comparison_summary, write_comparison_csv, write_obj,
        )
        cmp = compare(table, g, p, bottom=bottom, uncertainty=unc)
        print(comparison_summary(cmp, table))
        for m in cmp.warnings:
            print(f"  ! {m}")
        write_comparison_csv(cmp, out / f"{stem}_3d.csv")
        write_obj(cmp, out / f"{stem}.obj")
        print(f"-> {out / (stem + '_3d.csv')}, {out / (stem + '.obj')}")


if __name__ == "__main__":
    main(*sys.argv[1:])
