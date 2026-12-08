from pathlib import Path

import numpy as np
import pytest

from tank_calibration.filtering import filter_tank_points, robust_threshold
from tank_calibration.geometry.cylinder_fit import fit_cylinder_xy
from tank_calibration.geometry.tilt import compute_tank_tilt
from tank_calibration.io.read_scan import read_scan

from .synthetic import make_tank

DATA = Path(__file__).resolve().parent.parent / "data"


def test_robust_threshold_ignores_outliers():
    rng = np.random.default_rng(1)
    res = np.concatenate([rng.normal(0, 0.01, 1000), np.full(50, 3.0)])
    thr = robust_threshold(res, k=3.0, min_tolerance=0.0)
    assert 0.025 < thr < 0.035


def test_robust_threshold_lower_bound():
    assert robust_threshold(np.zeros(10), min_tolerance=0.05) == 0.05


def test_filter_removes_outside_and_roof_points():
    points, is_wall, direction = make_tank(
        tilt_deg=0.4, n_outside=300, n_roof=60, seed=3
    )

    filt = filter_tank_points(points)

    # All injected outliers are rejected, almost all wall points kept
    assert not filt.mask[~is_wall].any()
    assert filt.mask[is_wall].mean() > 0.99

    tilt = compute_tank_tilt(filt.axis)
    assert abs(tilt.angle_deg - 0.4) < 0.02

    cyl = fit_cylinder_xy(filt.points_tank[filt.mask])
    assert abs(cyl.r - 7.6) < 0.002


def test_filter_keeps_real_wall_dent():
    # A 3 cm dent on the wall is geometry, not an outlier
    points, is_wall, _ = make_tank(tilt_deg=0.0, noise=0.002, seed=5)
    center = np.array([40.0, 30.0, 2.0])
    local = points - center
    phi = np.arctan2(local[:, 1], local[:, 0])
    dent = (np.abs(phi) < 0.2) & (local[:, 2] > 4) & (local[:, 2] < 6)
    local[dent, :2] *= (7.6 - 0.03) / 7.6
    points = local + center

    filt = filter_tank_points(points)
    assert filt.mask[dent].all()


def test_filter_on_example_scan():
    points = read_scan(DATA / "scan.csv")
    filt = filter_tank_points(points)

    cyl = fit_cylinder_xy(filt.points_tank[filt.mask])
    assert cyl.rmse < 0.015
    assert 7.5 < cyl.r < 7.7
    assert filt.n_rejected < 0.15 * points.shape[0]


def test_filter_rejects_bad_shape():
    with pytest.raises(ValueError):
        filter_tank_points(np.zeros((10, 2)))
