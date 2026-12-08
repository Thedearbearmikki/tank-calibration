"""Synthetic tank point clouds with known geometry for tests."""

import numpy as np

from tank_calibration.geometry.transform import rotation_matrix_axis_angle


def make_tank(
    radius: float = 7.6,
    height: float = 11.0,
    center=(40.0, 30.0, 2.0),
    tilt_deg: float = 0.5,
    tilt_azimuth_deg: float = 60.0,
    noise: float = 0.003,
    n_points: int = 3000,
    n_outside: int = 0,
    n_roof: int = 0,
    seed: int = 0,
):
    """
    Return (points, is_wall, axis_direction).

    Wall points lie on a tilted cylinder. Outliers imitate nearby objects
    (0.3..5 m outside the wall) and roof points (inside, above the wall).
    """
    rng = np.random.default_rng(seed)

    phi = rng.uniform(0, 2 * np.pi, n_points)
    z = rng.uniform(0, height, n_points)
    r = radius + rng.normal(0, noise, n_points)
    wall = np.column_stack([r * np.cos(phi), r * np.sin(phi), z])

    phi_o = rng.uniform(0, 2 * np.pi, n_outside)
    r_o = radius + rng.uniform(0.3, 5.0, n_outside)
    z_o = rng.uniform(0, height, n_outside)
    outside = np.column_stack([r_o * np.cos(phi_o), r_o * np.sin(phi_o), z_o])

    phi_r = rng.uniform(0, 2 * np.pi, n_roof)
    r_r = rng.uniform(0, radius * 0.8, n_roof)
    z_r = height + rng.uniform(0.2, 1.0, n_roof)
    roof = np.column_stack([r_r * np.cos(phi_r), r_r * np.sin(phi_r), z_r])

    local = np.vstack([wall, outside, roof])
    is_wall = np.zeros(local.shape[0], dtype=bool)
    is_wall[:n_points] = True

    # Tilt: rotate around a horizontal axis perpendicular to the azimuth
    az = np.radians(tilt_azimuth_deg)
    rot_axis = np.array([-np.sin(az), np.cos(az), 0.0])
    R = rotation_matrix_axis_angle(rot_axis, np.radians(tilt_deg))

    points = (R @ local.T).T + np.asarray(center)
    direction = R @ np.array([0.0, 0.0, 1.0])

    perm = rng.permutation(points.shape[0])
    return points[perm], is_wall[perm], direction
