"""
Tank parameter files (values entered by hand).

Usage (from the repository root):
    python -m scripts.tank_params new <survey.txt> [--tank N]
        writes data/params/<site>/<date>_tank-<N>.json for every tank of
        the survey (or only tank N), belts taken from the scan
    python -m scripts.tank_params check <params.json> [...]
        checks the values against GOST R 8.996 / GOST 8.570
"""

import sys
from pathlib import Path

from tank_calibration import params as tp
from tank_calibration.io.survey import read_survey
from tank_calibration.gost import analyse_tank
from scripts.gost_belts import _xyz, plane_a_point


def new(survey_path: str, tank: str = None) -> None:
    path = Path(survey_path)
    survey = read_survey(path)
    site = path.parent.name
    date = path.stem.split("_")[0]
    for t in survey.tanks:
        if tank and t.name != tank:
            continue
        g = analyse_tank(
            t.wall, _xyz(t.features.get("belt", [])), plane_a_point(t),
            _xyz(t.features.get("circ", [])),
        )
        name = t.name.replace("?", "x")
        p = tp.template(g, tank_id=name, survey=str(path))
        p.tank.site = site
        p.tank.date = date
        out = Path("data/params") / site / f"{date}_tank-{name}.json"
        if out.exists():
            print(f"{out}: уже есть, не перезаписываю")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        tp.save(p, out)
        print(f"{out}: {len(p.belts)} поясов из скана")


def check(*files: str) -> int:
    bad = 0
    for f in files:
        try:
            p = tp.load(f)
        except (ValueError, TypeError) as exc:
            print(f"{f}: не читается: {exc}")
            bad += 1
            continue
        r = tp.check(p)
        print(f"{f}: {'OK' if r.ok else 'ОШИБКИ'}")
        for m in r.errors:
            print(f"  ✗ {m}")
        for m in r.warnings:
            print(f"  ! {m}")
        bad += not r.ok
    return bad


def main(cmd: str = "", *args) -> None:
    if cmd == "new" and args:
        tank = None
        args = list(args)
        if "--tank" in args:
            i = args.index("--tank")
            tank = args[i + 1]
            del args[i:i + 2]
        for a in args:
            new(a, tank)
    elif cmd == "check" and args:
        sys.exit(1 if check(*args) else 0)
    else:
        print(__doc__)
        sys.exit(2)


if __name__ == "__main__":
    main(*sys.argv[1:])
