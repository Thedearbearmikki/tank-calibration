import numpy as np
import pytest

from tank_calibration.geometry.transform import rotation_matrix_axis_angle
from tank_calibration.gost import analyse_tank, circumference_height, generatrix_count


def make_belted_tank(
    radius=11.7,
    belt_h=1.5,
    n_belts=8,
    tilt_deg=0.2,
    lean_az=70.0,
    hatch_az=30.0,
    bulge=None,
    spacing=0.45,
    noise=0.003,
    seed=1,
):
    """
    Tank on a grid like a tachymeter scan (x = North, y = East), with seam
    points on one generatrix and a hatch point. ``bulge`` = (belt, dr)
    widens one belt.
    """
    rng = np.random.default_rng(seed)
    H = belt_h * n_belts
    n_az = int(2 * np.pi * radius / spacing)
    az = np.repeat(np.arange(n_az) * 2 * np.pi / n_az, int(H / spacing))
    z = np.tile((np.arange(int(H / spacing)) + 0.5) * spacing, n_az)
    r = radius + rng.normal(0, noise, az.size)
    if bulge is not None:
        b, dr = bulge
        r = r + np.where((z >= (b - 1) * belt_h) & (z < b * belt_h), dr, 0.0)
    wall = np.column_stack([r * np.cos(az), r * np.sin(az), z])
    a0 = np.radians(hatch_az + 15)
    seams = np.array(
        [[radius * np.cos(a0), radius * np.sin(a0), k * belt_h] for k in range(n_belts + 1)]
    )
    ah = np.radians(hatch_az)
    hatch = np.array([[(radius - 0.8) * np.cos(ah), (radius - 0.8) * np.sin(ah), H + 0.3]])

    lean = np.radians(lean_az)
    R = rotation_matrix_axis_angle(
        np.array([-np.sin(lean), np.cos(lean), 0.0]), np.radians(tilt_deg)
    )
    shift = np.array([50.0, 40.0, 1.3])

    def move(p):
        return (R @ p.T).T + shift

    return move(wall), move(seams), move(hatch)[0]


def test_table7_and_circ_height():
    assert generatrix_count(2000) == 10
    assert generatrix_count(3000) == 10
    assert generatrix_count(5000) == 12
    assert generatrix_count(20000) == 16
    assert generatrix_count(200000) == 36
    assert circumference_height(1.5) == pytest.approx(1.125)
    assert circumference_height(3.0) == pytest.approx(1.8)


def test_belts_circumference_and_tilt_values():
    wall, seams, hatch = make_belted_tank()
    g = analyse_tank(wall, seams, hatch)

    assert g.n_generatrices == 12
    assert g.circumference.length_circle == pytest.approx(2 * np.pi * 11.7, abs=0.01)
    assert g.circumference.length_profile == pytest.approx(2 * np.pi * 11.7, abs=0.02)
    assert g.circumference.coverage > 0.95
    assert g.tilt.eta == pytest.approx(np.tan(np.radians(0.2)), rel=0.05)
    # lean at 70 deg, generatrix 0 at the hatch (30 deg): phi = 40 deg
    assert g.tilt.phi == pytest.approx(40.0, abs=3.0)
    assert g.tilt.eta_from_chime == pytest.approx(g.tilt.eta, rel=0.05)
    radii = [s.radius for s in g.sections if s.radius is not None]
    assert len(radii) == len(g.sections)
    assert np.allclose(radii, 11.7, atol=0.006)  # 3 mm noise, ~8 points each


def test_bulged_belt_shows_in_deviations():
    wall, seams, hatch = make_belted_tank(bulge=(4, 0.02), tilt_deg=0.0)
    g = analyse_tank(wall, seams, hatch)
    dev = g.radius_deviation
    for gen in range(g.n_generatrices):
        assert dev[gen]["4 lower"] == pytest.approx(20.0, abs=4.0)
        assert dev[gen]["3 upper"] == pytest.approx(0.0, abs=4.0)


def test_partial_scan_is_reported():
    wall, seams, hatch = make_belted_tank()
    keep = np.arctan2(wall[:, 1] - 40.0, wall[:, 0] - 50.0) > 0  # half the tank
    g = analyse_tank(wall[keep], seams, hatch)
    assert any(s.radius is None for s in g.sections)
    assert g.circumference.coverage < 0.6
    assert g.circumference.length_circle == pytest.approx(2 * np.pi * 11.7, abs=0.03)
    assert any("сечений" in w for w in g.warnings)


def test_frame_round_trip():
    wall, seams, hatch = make_belted_tank()
    g = analyse_tank(wall, seams, hatch)
    back = g.frame.from_tank(g.wall[:, 0], g.wall[:, 1], g.wall[:, 2])
    again = g.frame.to_tank(back)
    assert np.allclose(again, g.wall, atol=1e-9)


def test_targets_point_at_missing_sections():
    from tank_calibration.gost import coverage_map, targets

    wall, seams, hatch = make_belted_tank()
    keep = np.arctan2(wall[:, 1] - 40.0, wall[:, 0] - 50.0) > 0
    g = analyse_tank(wall[keep], seams, hatch)
    ts = targets(g)
    missing = [t for t in ts if not t.covered]
    assert missing
    full = analyse_tank(wall, seams, hatch)
    for t in missing:
        # the aiming point lies on the real wall at the section height
        d = np.hypot(*(t.xyz[:2] - np.array([50.0, 40.0])))
        assert d == pytest.approx(11.7, abs=0.05)
        s = next(s for s in full.sections
                 if s.generatrix == t.generatrix and s.belt == t.belt and s.section == t.section)
        assert full.frame.to_tank([t.xyz])[0, 2] == pytest.approx(s.h, abs=0.05)
    m = coverage_map(g)
    assert "+" in m and "." in m


def test_nominal_belts_without_seams():
    wall, seams, hatch = make_belted_tank(tilt_deg=0.0)
    g = analyse_tank(wall, (), hatch, belt_height=1.5)
    assert len(g.levels.heights) == 8
    assert np.allclose(g.levels.heights, 1.5)
    assert any("пояса приняты" in w for w in g.warnings)


def test_far_points_do_not_count_as_covered():
    from tank_calibration.gost import targets

    # columns 1.3 m apart, like the tachymeter scans: radii are estimated
    # between columns, but only sections near a column count as shot
    wall, seams, hatch = make_belted_tank(spacing=1.3, tilt_deg=0.0)
    g = analyse_tank(wall, seams, hatch)
    ts = targets(g)
    with_radius = sum(s.radius is not None for s in g.sections)
    covered = sum(t.covered for t in ts)
    assert 0 < covered < with_radius


def test_scan_areas_cover_missing_sections():
    from tank_calibration.gost import scan_areas, targets

    wall, seams, hatch = make_belted_tank()
    keep = np.arctan2(wall[:, 1] - 40.0, wall[:, 0] - 50.0) > 0
    g = analyse_tank(wall[keep], seams, hatch)
    areas = scan_areas(g)
    missing = {t.generatrix for t in targets(g) if not t.covered}
    assert {a.generatrix for a in areas} == missing
    for a in areas:
        loc = g.frame.to_tank(np.array(a.corners))
        assert np.allclose(loc[:, 1], g.circumference.radius, atol=1e-6)
        d = (loc[2, 0] - loc[1, 0] + 180.0) % 360.0 - 180.0
        width = np.radians(abs(d)) * g.circumference.radius
        assert width == pytest.approx(0.6, abs=0.01)
        assert loc[:, 2].min() >= 0.0
