"""
Process a tank scan and print its geometry summary.

Usage (from the repository root):
    python -m scripts.process_scan [path/to/scan.csv]
"""

import sys

import numpy as np

from tank_calibration.io.read_scan import read_scan
from tank_calibration.filtering import filter_tank_points
from tank_calibration.geometry.cylinder_fit import fit_cylinder_xy
from tank_calibration.geometry.tilt import compute_tank_tilt, check_tilt_gost
from tank_calibration.geometry.radius_profile import compute_radius_profile


def main(path: str = "data/scan.csv") -> None:
    points = read_scan(path)

    filt = filter_tank_points(points)
    wall = filt.points_tank[filt.mask]

    print(f"Scan: {path}")
    print(f"  points after reading : {points.shape[0]}")
    print(f"  wall points          : {filt.n_accepted}")
    print(f"  rejected as outliers : {filt.n_rejected}")
    print(f"  threshold            : {filt.threshold * 1000:.1f} mm")
    print(f"  iterations           : {filt.n_iterations} {filt.history}")

    cyl = fit_cylinder_xy(wall)
    print()
    print("Cylinder fit (tank frame):")
    print(f"  R    = {cyl.r:.4f} m  (D = {2 * cyl.r:.3f} m)")
    print(f"  RMSE = {cyl.rmse * 1000:.1f} mm")
    print(f"  X0, Y0 = {cyl.x0 * 1000:.1f}, {cyl.y0 * 1000:.1f} mm")
    print(f"  wall height covered: {np.ptp(wall[:, 2]):.2f} m")

    tilt = compute_tank_tilt(filt.axis)
    print()
    print("Tilt:")
    print(f"  angle   = {tilt.angle_deg:.4f} deg")
    print(f"  degree  = {tilt.degree:.5f} (GOST limit ok: {check_tilt_gost(tilt)})")
    print(f"  azimuth = {tilt.azimuth_deg:.1f} deg")

    profile = compute_radius_profile(wall)
    print()
    print(f"Radius profile: {len(profile.slices)} slices")
    for s in profile.slices:
        print(
            f"  z = {s.z_mean:6.2f}  r = {s.r_mean:.4f}  "
            f"ovality = {s.ovality * 1000:5.1f} mm  n = {s.n_points}"
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
