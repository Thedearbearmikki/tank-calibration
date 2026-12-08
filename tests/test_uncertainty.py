import numpy as np
import pytest

from tank_calibration import params as tp
from tank_calibration.gost import analyse_tank, calibration_table
from tank_calibration.gost.bottom import read_bottom
from tank_calibration.gost.uncertainty import capacity_uncertainty, tape_U_mm, tape_e1_mm
from tests.test_bottom import write_bottom, R_IN
from tests.test_capacity import setup
from tests.test_gost_belts import make_belted_tank


def run(p=None, g=None, **kw):
    if g is None:
        g, p0 = setup(tilt_deg=0.1)
        p = p or p0
    p.tank.nominal_capacity_m3 = 5000
    p.liquid.stored_density_kg_m3 = 850
    t = calibration_table(g, p, **kw)
    return t, capacity_uncertainty(t, g, p, **kw)


def test_tape_tables():
    assert tape_U_mm(1, 2) == pytest.approx(0.30)
    assert tape_U_mm(50, 2) == pytest.approx(0.30 + 0.15 * 49)
    assert tape_U_mm(10, 3) == pytest.approx(0.40 + 0.20 * 9)
    assert tape_e1_mm(20000) == 2 and tape_e1_mm(73000) == 5 and tape_e1_mm(300000) == 8


def test_within_gost_limit_and_grows_with_level():
    t, u = run()
    assert u.limit_pct == 0.10
    assert 0.01 < u.rel_pct[-1] < 0.10
    assert not u.warnings
    assert np.all(np.diff(u.u_m3) > -1e-9)
    assert u.U_m3[-1] == pytest.approx(2 * u.u_m3[-1])


def test_tape_and_scan_circumference():
    g, p = setup(tilt_deg=0.1)
    _, tape = run(p, g)
    p.circumference_tape.measurements_mm = []
    _, scan = run(p, g)
    # tape of class 2 over ~73 m: U ~ 7.65 mm per 50 m laying
    assert 8 < tape.inputs["u_L_mm"] < 16
    assert 2 < scan.inputs["u_L_mm"] < tape.inputs["u_L_mm"]


def test_noisier_scan_larger_uncertainty():
    wall, seams, hatch = make_belted_tank(tilt_deg=0.1, noise=0.0005)
    g1 = analyse_tank(wall, seams, hatch)
    wall, seams, hatch = make_belted_tank(tilt_deg=0.1, noise=0.01)
    g2 = analyse_tank(wall, seams, hatch)
    _, p = setup()
    p.circumference_tape.measurements_mm = []
    _, u1 = run(p, g1)
    _, u2 = run(p, g2)
    assert u2.belts_u_D_mm[3] > u1.belts_u_D_mm[3]
    assert u2.u_m3[-1] > u1.u_m3[-1]


def test_temperature_terms():
    g, p = setup()
    p.wall_temperature_c = 20.0
    _, a = run(p, g)
    p.wall_temperature_c = -10.0
    _, b = run(p, g)
    assert b.u_m3[-1] > a.u_m3[-1]


def test_bad_instrument_triggers_limit_warning():
    g, p = setup(tilt_deg=0.1)
    p.accuracy.distance_U_mm = 60.0
    p.circumference_tape.measurements_mm = []
    _, u = run(p, g)
    assert u.rel_pct[-1] > 0.10
    assert any("6.1.2" in w for w in u.warnings)


def test_dead_cavity_from_bottom(tmp_path):
    g, p = setup(tilt_deg=0.1)
    p.touch_point_height_mm = None
    f = tmp_path / "b.txt"
    write_bottom(f)
    p.dead_cavity = tp.DeadCavity(source="bottom_survey", bottom_survey=str(f))
    b = read_bottom(f)
    t, u = run(p, g, bottom=b)
    # dominated by the level error u(l) over the whole bottom area
    area = np.pi * R_IN ** 2 / 1e9
    assert u.inputs["u_dead_cavity_m3"] == pytest.approx(area * u.inputs["u_l_mm"], rel=0.2)
    assert u.u_m3[0] >= u.inputs["u_dead_cavity_m3"]


def test_previous_table_dead_cavity_noted():
    g, p = setup(tilt_deg=0.1)
    p.dead_cavity = tp.DeadCavity(source="previous_table", height_mm=300.0, volume_m3=40.0)
    _, u = run(p, g)
    assert any("мёртвой полости" in w for w in u.warnings)
