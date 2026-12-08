import numpy as np
import pytest

from tank_calibration import params as tp
from tank_calibration.gost import analyse_tank, calibration_table
from tank_calibration.gost.capacity import ALPHA_STEEL
from tests.test_gost_belts import make_belted_tank

R_OUT = 11.7  # m
DELTA = 10.0  # mm


def setup(tilt_deg=0.0, **kw):
    wall, seams, hatch = make_belted_tank(tilt_deg=tilt_deg, noise=0.0005, **kw)
    g = analyse_tank(wall, seams, hatch)
    p = tp.TankParams()
    p.belts = [tp.Belt(number=i, thickness_mm=DELTA, paint_mm=0.0, coating_mm=0.0)
               for i in range(1, 9)]
    p.circumference_tape.measurements_mm = [2 * np.pi * R_OUT * 1000] * 2
    p.touch_point_height_mm = 0.0
    p.wall_temperature_c = 20.0
    return g, p


def ideal(level_mm, eta=0.0):
    d = 2 * (R_OUT * 1000 - DELTA)
    return np.pi * d ** 2 / 4e9 * level_mm * np.sqrt(1 + eta ** 2)


def test_cylinder_volume():
    g, p = setup()
    t = calibration_table(g, p)
    assert t.levels_mm[0] == 0 and t.levels_mm[1] == 10
    assert t.levels_mm[-1] == pytest.approx(12000, abs=10)
    for h in (1000, 5000, 11990):
        assert t.volume_at(h) == pytest.approx(ideal(h), rel=2e-4)
    for b in t.belts:
        assert b.coefficient_m3_per_mm == pytest.approx(ideal(1), rel=2e-4)


def test_tilt_factor():
    g, p = setup(tilt_deg=0.3)
    t = calibration_table(g, p)
    eta = np.tan(np.radians(0.3))
    assert t.eta == pytest.approx(eta, rel=0.05)
    assert t.volume_at(11000) == pytest.approx(ideal(11000, eta), rel=2e-4)


def test_temperature_reduction():
    g, p = setup()
    p.wall_temperature_c = 30.0
    t = calibration_table(g, p)
    assert t.volume_at(6000) == pytest.approx(ideal(6000) / (1 + 2 * ALPHA_STEEL * 10), rel=2e-4)


def test_hydrostatic_correction_grows_with_level():
    g, p = setup()
    base = calibration_table(g, p)
    p.liquid.stored_density_kg_m3 = 1000.0
    t = calibration_table(g, p)
    d = t.volumes_m3 - base.volumes_m3
    assert d[0] == 0
    assert np.all(np.diff(d) >= -0.0011)
    # thin-wall estimate for water, R = 11.7 m, delta = 10 mm, H = 12 m:
    # dr at the bottom ~7.7 mm, dV ~ 2*pi*R * sum(dr_n * h_n) ~ 3 m3
    assert 2.0 < d[-1] < 4.5


def test_dead_cavity_and_details():
    g, p = setup()
    p.dead_cavity = tp.DeadCavity(source="previous_table", height_mm=300.0, volume_m3=40.0)
    p.internal_details = [tp.InternalDetail(name="труба", volume_m3=0.5, h_from_mm=1000, h_to_mm=2000)]
    t = calibration_table(g, p)
    assert t.levels_mm[0] == 300
    assert t.volumes_m3[0] == pytest.approx(40.0)
    expect = 40.0 + ideal(3000 - 300) - 0.5
    assert t.volume_at(3000) == pytest.approx(expect, rel=2e-4)


def test_overlap_changes_heights():
    g, p = setup()
    for b in p.belts[1:]:
        b.overlap_mm = 30.0
    t = calibration_table(g, p)
    assert t.belts[0].height_mm == pytest.approx(1500 + 30, abs=3)
    assert t.belts[-1].height_mm == pytest.approx(1500 - 30, abs=3)


def test_floating_cover_reduces_volume_above_float():
    g, p = setup()
    base = calibration_table(g, p)
    p.tank.type = "pontoon"
    p.liquid.stored_density_kg_m3 = 850.0
    p.floating_cover = tp.FloatingCover(mass_kg=17000.0, diameter_mm=23000.0, lower_position_mm=1800.0)
    no_cover = calibration_table(g, p)
    disp = 17000.0 / 850.0
    hyd = no_cover.volume_at(6000) - base.volume_at(6000)
    assert no_cover.float_level_mm > 1800
    assert hyd < 0
    assert abs(hyd + disp) < 3.0  # the rest is the hydrostatic correction


def test_belt_count_mismatch():
    g, p = setup()
    p.belts = p.belts[:5]
    with pytest.raises(ValueError, match="поясов"):
        calibration_table(g, p)
