import numpy as np
import pytest

from tank_calibration import params as tp
from tank_calibration.gost import calibration_table
from tank_calibration.gost.bottom import read_bottom
from tank_calibration.gost.model3d import (
    compare, comparison_summary, fit_ring, ring_radius, write_comparison_csv, write_obj,
)
from tank_calibration.gost.uncertainty import capacity_uncertainty
from tests.test_bottom import exact_volume, write_bottom
from tests.test_capacity import ideal, setup


def test_fit_ring_recovers_ellipse_and_bridges_gaps():
    az = np.concatenate([np.arange(0, 150, 3.0), np.arange(170, 345, 3.0)])
    phi = np.radians(az)
    r = 11.7 + 0.01 * np.cos(phi - 0.4) + 0.02 * np.cos(2 * phi)
    coef = fit_ring(az, r)
    full = np.radians(np.arange(0, 360, 1.0))
    exp = 11.7 + 0.01 * np.cos(full - 0.4) + 0.02 * np.cos(2 * full)
    assert np.abs(ring_radius(coef, full) - exp).max() < 0.002


def test_fit_ring_order_follows_coverage():
    az = np.arange(0, 40, 1.0)                      # 4 bins of 10 deg: a circle only
    coef = fit_ring(az, np.full(az.size, 11.7))
    assert len(coef) == 3


def test_cylinder_model_matches_table():
    g, p = setup()
    t = calibration_table(g, p)
    u = capacity_uncertainty(t, g, p)
    c = compare(t, g, p, uncertainty=u)
    for d, bc in zip(c.belt_mean_diameter_mm, t.belts):
        assert d == pytest.approx(bc.diameter_mm, abs=1.0)
    assert not c.exceed.any()
    assert np.abs(c.diff_m3).max() < 0.02
    assert c.model_m3[-1] == pytest.approx(ideal(t.levels_mm[-1]), rel=2e-4)


def test_tilted_tank_with_bottom_survey(tmp_path):
    g, p = setup(tilt_deg=0.3)
    p.touch_point_height_mm = None
    p.dead_cavity = tp.DeadCavity(source="bottom_survey", bottom_survey="b.txt")
    p.liquid.stored_density_kg_m3 = 850.0
    p.internal_details = [tp.InternalDetail(name="опора", volume_m3=0.2, h_from_mm=0, h_to_mm=100)]
    f = tmp_path / "b.txt"
    b_l = write_bottom(f)
    b = read_bottom(f)
    t = calibration_table(g, p, bottom=b)
    u = capacity_uncertainty(t, g, p, bottom=b)
    c = compare(t, g, p, bottom=b, uncertainty=u)
    # the triangulated bottom is close to the exact cone (chords of 16 radii)
    h_mp = t.dead_cavity_height_mm
    assert c.bottom.volume(h_mp) == pytest.approx(exact_volume(h_mp, b_l), rel=3e-3)
    assert not c.exceed.any()
    # the difference does not grow along the wall: same tilt and hydrostatics
    assert abs(c.diff_m3[-1] - c.diff_m3[0]) < 0.05
    assert "Сверка" in comparison_summary(c, t)
    # in the OBJ the bottom meets the wall: the rim is at the wall foot (z = 0)
    write_obj(c, tmp_path / "m.obj")
    xyz = np.array([[float(x) for x in l.split()[1:]] for l in
                    (tmp_path / "m.obj").read_text().splitlines() if l.startswith("v ")])
    rim = np.hypot(xyz[:, 0], xyz[:, 1]) > 11.6
    low = rim & (xyz[:, 2] < 0.04)
    assert low.sum() >= 300 and np.abs(xyz[low, 2]).max() < 0.005


def test_deformed_belt_is_reported():
    g, p = setup()
    t = calibration_table(g, p)
    u = capacity_uncertainty(t, g, p)
    # the table says belt 4 is 40 mm wider than the scan
    t.belts[3].diameter_mm += 40
    lo, hi = t.belts[3].bottom_mm, t.belts[3].bottom_mm + t.belts[3].height_mm
    add = np.pi * ((t.belts[3].diameter_mm) ** 2 - (t.belts[3].diameter_mm - 40) ** 2) / 4e9
    t.volumes_m3 = t.volumes_m3 + add * np.clip(t.levels_mm - lo, 0, hi - lo)
    c = compare(t, g, p, uncertainty=u)
    assert c.belt_mean_diameter_mm[3] == pytest.approx(t.belts[3].diameter_mm - 40, abs=1.0)
    assert c.exceed.any()
    assert any("расходится" in w for w in c.warnings)


def test_obj_and_csv(tmp_path):
    g, p = setup()
    t = calibration_table(g, p)
    c = compare(t, g, p)
    assert not c.exceed.any() and c.U_m3 is None
    write_obj(c, tmp_path / "m.obj", n_az=90)
    lines = (tmp_path / "m.obj").read_text().splitlines()
    v = [l for l in lines if l.startswith("v ")]
    fc = [l for l in lines if l.startswith("f ")]
    assert v and fc
    xyz = np.array([[float(x) for x in l.split()[1:]] for l in v])
    assert np.hypot(xyz[:, 0], xyz[:, 1]).mean() == pytest.approx(11.69, abs=0.01)
    assert max(int(i) for l in fc for i in l.split()[1:]) == len(v)
    write_comparison_csv(c, tmp_path / "c.csv")
    rows = (tmp_path / "c.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0].startswith("level_mm;") and len(rows) == len(t.levels_mm) + 1
