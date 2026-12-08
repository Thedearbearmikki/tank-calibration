"""
Check a survey against the GOST R 8.996 sections and write aiming points.

Prints, for every tank, a map of generatrices x sections ('+' shot,
'.' missing) and writes out/<survey>/tank-<N>_targets.txt with the
missing sections as ``name,x,y,z`` (same order as the survey, N,E,Z)
to load into the tachymeter as known points.

Usage (from the repository root):
    python -m scripts.check_coverage <survey.txt> [--belt-height 1.5] [--all]

--belt-height  nominal belt height when seams are not shot yet
--all          write every section, not only the missing ones
"""

import sys
from pathlib import Path

from tank_calibration.io.survey import read_survey
from tank_calibration.gost import analyse_tank, coverage_map, targets
from scripts.gost_belts import _xyz, plane_a_point


def main(*args) -> None:
    args = list(args)
    write_all = "--all" in args
    belt_height = None
    if "--belt-height" in args:
        i = args.index("--belt-height")
        belt_height = float(args[i + 1])
        del args[i:i + 2]
    paths = [a for a in args if not a.startswith("--")]
    for path in map(Path, paths):
        survey = read_survey(path)
        for t in survey.tanks:
            try:
                g = analyse_tank(
                    t.wall,
                    _xyz(t.features.get("belt", [])),
                    plane_a_point(t),
                    _xyz(t.features.get("circ", [])),
                    belt_height=belt_height,
                )
            except (RuntimeError, ValueError) as exc:
                print(f"{path} tank {t.name}: not processed: {exc}")
                continue
            print(f"{path} tank {t.name}: N={g.n_generatrices}")
            print(coverage_map(g))
            for w in g.warnings:
                print(f"  ! {w}")
            out = Path("out") / path.stem
            out.mkdir(parents=True, exist_ok=True)
            name = t.name.replace("?", "x")
            f = out / f"tank-{name}_targets.txt"
            with open(f, "w", encoding="utf-8") as fh:
                for tg in targets(g):
                    if write_all or not tg.covered:
                        x, y, z = tg.xyz
                        fh.write(f"{tg.name},{x:.3f},{y:.3f},{z:.3f}\n")
            print(f"  -> {f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
