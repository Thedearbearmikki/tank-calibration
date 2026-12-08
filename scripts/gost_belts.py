"""
Belt geometry by GOST R 8.996-2020 section 13 for every tank of a survey.

Prints belt heights, circumference of belt 1, tilt and the share of
GOST sections that have wall points nearby; with --tables writes the
protocol-style tables (radii at sections, equivalent chime heights) as
CSV next to the survey in out/<survey>/.

Usage (from the repository root):
    python -m scripts.gost_belts data/scans
    python -m scripts.gost_belts data/scans/bioen/2025-03-12_tank-12,14.txt --tables
"""

import csv
import sys
from pathlib import Path

import numpy as np

from tank_calibration.io.survey import read_survey
from tank_calibration.gost import analyse_tank


def _xyz(points):
    return np.array([p.xyz for p in points]) if points else np.empty((0, 3))


def plane_a_point(tank):
    for kind in ("hatch", "base_height", "gauge"):
        pts = tank.features.get(kind)
        if pts:
            return pts[0].xyz
    return None


def write_tables(g, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"tank-{name}_sections.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["образующая", "азимут, град", "пояс", "сечение", "h, мм", "R, мм", "точек"])
        for s in g.sections:
            w.writerow([
                s.generatrix, f"{s.azimuth:.1f}", s.belt, s.section, round(s.h * 1000),
                "" if s.radius is None else round(s.radius * 1000), s.n_points,
            ])
    with open(out_dir / f"tank-{name}_chime.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["образующая", "азимут, град", "превышение утора, мм"])
        for k, l in enumerate(g.tilt.chime_heights):
            w.writerow([k, f"{k * 360 / g.n_generatrices:.1f}", round(l * 1000, 1)])


def summarize(path: Path, tables: bool) -> None:
    survey = read_survey(path)
    print(f"{path}: {len(survey.tanks)} tank(s)")
    for t in survey.tanks:
        try:
            g = analyse_tank(
                t.wall,
                _xyz(t.features.get("belt", [])),
                plane_a_point(t),
                _xyz(t.features.get("circ", [])),
            )
        except (RuntimeError, ValueError) as exc:
            print(f"  tank {t.name:>5}: not processed: {exc}")
            continue
        h = ", ".join(f"{x * 1000:.0f}" for x in g.levels.heights)
        c = g.circumference
        filled = sum(s.radius is not None for s in g.sections)
        print(
            f"  tank {t.name:>5}: N={g.n_generatrices}  belts [{h}] mm\n"
            f"         L1={c.length_profile * 1000:.0f} mm (circle {c.length_circle * 1000:.0f}, "
            f"h={c.h * 1000:.0f}, coverage {c.coverage:.0%})  "
            f"eta={g.tilt.eta:.5f} phi={g.tilt.phi:.0f} deg  "
            f"sections {filled}/{len(g.sections)}"
        )
        for wmsg in g.warnings:
            print(f"         ! {wmsg}")
        if tables:
            write_tables(g, Path("out") / path.stem, t.name.replace("?", "x"))


def main(*args) -> None:
    tables = "--tables" in args
    paths = [a for a in args if a != "--tables"] or ["data/scans"]
    for target in map(Path, paths):
        files = (
            sorted(f for f in target.rglob("*.txt") if not f.name.endswith(".info.txt"))
            if target.is_dir() else [target]
        )
        for f in files:
            summarize(f, tables)


if __name__ == "__main__":
    main(*sys.argv[1:])
