"""
Check a survey against the GOST R 8.996 sections and write aiming points.

Prints, for every tank, a map of generatrices x sections ('+' shot,
'.' missing) and writes, in out/<survey>/:

* tank-<N>_targets.txt - missing sections as ``name,x,y,z`` (same order
  as the survey, N,E,Z), to stake out / turn the instrument to;
* all_areas.txt - the same for all tanks of a group survey in one file;
* tank-<N>_areas.txt - 4 corner points of a narrow scan area along each
  generatrix that still has missing sections, for MAGNET Field
  "Scan without image -> 4 points" (see docs/field_coverage.md).

Usage (from the repository root):
    python -m scripts.check_coverage <survey.txt> [--belt-height 1.5] [--all]

--belt-height  nominal belt height when seams are not shot yet
--all          write every section, not only the missing ones
"""

import sys
from pathlib import Path

from tank_calibration.io.survey import read_survey
from tank_calibration.gost import analyse_tank, coverage_map, scan_areas, targets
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
        all_areas = []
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
                for tg in targets(g, tank=t.name):
                    if write_all or not tg.covered:
                        x, y, z = tg.xyz
                        fh.write(f"{tg.name},{x:.3f},{y:.3f},{z:.3f}\n")
            print(f"  -> {f}")
            areas = scan_areas(g, only_missing=not write_all, tank=t.name)
            fa = out / f"tank-{name}_areas.txt"
            with open(fa, "w", encoding="utf-8") as fh:
                for a in areas:
                    for n, (x, y, z) in zip(a.names, a.corners):
                        fh.write(f"{n},{x:.3f},{y:.3f},{z:.3f}\n")
            for a in areas:
                all_areas.append(a)
                print(
                    f"  область {a.names[0][:-2]}: h {a.h_range[0]:.2f}-{a.h_range[1]:.2f} м, "
                    f"точек по горизонтали {a.n_horizontal}, по вертикали {a.n_vertical}"
                )
            print(f"  -> {fa}")
        if len(survey.tanks) > 1 and all_areas:
            # one file for the whole group project
            fall = Path("out") / path.stem / "all_areas.txt"
            with open(fall, "w", encoding="utf-8") as fh:
                for a in all_areas:
                    for n, (x, y, z) in zip(a.names, a.corners):
                        fh.write(f"{n},{x:.3f},{y:.3f},{z:.3f}\n")
            print(f"{path}: области всех резервуаров -> {fall}")


if __name__ == "__main__":
    main(*sys.argv[1:])
