"""
Split tachymeter surveys into tanks and print a geometry summary.

Usage (from the repository root):
    python -m scripts.process_survey data/scans
    python -m scripts.process_survey data/scans/bioen/2025-03-12_tank-12,14.txt
"""

import sys
from pathlib import Path

import numpy as np

from tank_calibration.io.survey import read_survey
from tank_calibration.filtering import filter_tank_points
from tank_calibration.geometry.cylinder_fit import fit_cylinder_xy
from tank_calibration.geometry.tilt import compute_tank_tilt


def summarize(path: Path) -> None:
    survey = read_survey(path)
    note = "  (wall labelled m<k>)" if survey.wall_labelled_as_marks else ""
    print(f"{path}: {len(survey.tanks)} tank(s){note}")
    for t in survey.tanks:
        feats = ", ".join(f"{k} {len(v)}" for k, v in sorted(t.features.items()))
        try:
            filt = filter_tank_points(t.wall)
            wall = filt.points_tank[filt.mask]
            cyl = fit_cylinder_xy(wall)
            tilt = compute_tank_tilt(filt.axis)
            geo = (
                f"D={2 * cyl.r:6.3f} m  H={np.ptp(wall[:, 2]):5.2f} m  "
                f"RMSE={cyl.rmse * 1000:5.1f} mm  tilt={tilt.angle_deg:.2f} deg  "
                f"wall {filt.n_accepted}/{len(t.wall)}"
            )
        except RuntimeError as exc:
            geo = f"not processed: {exc}"
        print(f"  tank {t.name:>5}: {geo}  [{feats}]")


def main(target: str = "data/scans") -> None:
    target = Path(target)
    if target.is_dir():
        files = sorted(
            f for f in target.rglob("*.txt") if not f.name.endswith(".info.txt")
        )
    else:
        files = [target]
    for f in files:
        summarize(f)


if __name__ == "__main__":
    main(*sys.argv[1:])
