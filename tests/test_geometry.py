import numpy as np

from tank_calibration.geometry.axis import compute_tank_axis
from tank_calibration.geometry.cylinder_fit import fit_cylinder_xy
from tank_calibration.geometry.tilt import compute_tank_tilt
from tank_calibration.geometry.transform import transform_to_tank_frame

from .synthetic import make_tank


def test_clean_cylinder_axis_tilt_radius():
    points, _, direction = make_tank(tilt_deg=0.5, tilt_azimuth_deg=60.0)

    axis = compute_tank_axis(points)
    assert np.degrees(np.arccos(abs(axis.direction @ direction))) < 0.02

    tilt = compute_tank_tilt(axis)
    assert abs(tilt.angle_deg - 0.5) < 0.02
    assert abs(tilt.azimuth_deg - 60.0) < 3.0

    points_tank, _ = transform_to_tank_frame(points, axis)
    cyl = fit_cylinder_xy(points_tank)
    assert abs(cyl.r - 7.6) < 0.002
    assert cyl.rmse < 0.005


def test_axis_points_up():
    points, _, _ = make_tank(tilt_deg=0.0)
    axis = compute_tank_axis(points)
    assert axis.direction[2] > 0


def test_rotation_handles_tiny_tilt():
    import numpy as np
    from tank_calibration.geometry.transform import rotation_matrix_from_vectors

    d = np.array([0.0012, 0.0033, 1.0])
    d /= np.linalg.norm(d)
    R = rotation_matrix_from_vectors(d, np.array([0.0, 0.0, 1.0]))
    assert np.allclose(R @ d, [0.0, 0.0, 1.0], atol=1e-12)
