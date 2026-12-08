import json

import pytest

from tank_calibration import params as tp


def filled():
    p = tp.TankParams()
    p.tank.id = "12"
    p.tank.nominal_capacity_m3 = 5000
    p.base_height_measurements_mm = [15120.0, 15121.0]
    p.touch_point_height_mm = 0.0
    p.belts = [
        tp.Belt(number=i, thickness_mm=t) for i, t in enumerate([10, 9, 8, 7, 6], 1)
    ]
    p.wall_temperature_c = 5.0
    p.liquid.stored_density_kg_m3 = 850.0
    p.dead_cavity = tp.DeadCavity(source="previous_table", height_mm=350.0, volume_m3=12.5)
    return p


def test_filled_file_passes():
    r = tp.check(filled())
    assert r.ok, r.errors
    assert r.warnings == []


def test_round_trip(tmp_path):
    p = filled()
    p.floating_cover = tp.FloatingCover(mass_kg=8000, diameter_mm=22800, lower_position_mm=1800)
    p.dead_cavity.doses = [tp.Dose(10, 0.5), tp.Dose(40, 2.0)]
    f = tmp_path / "t.json"
    tp.save(p, f)
    q = tp.load(f)
    assert q == p
    assert isinstance(q.belts[0], tp.Belt)
    assert isinstance(q.dead_cavity.doses[1], tp.Dose)


def test_unknown_field_is_reported(tmp_path):
    f = tmp_path / "t.json"
    data = json.loads(tp.dumps(filled()))
    data["tank"]["colour"] = "red"
    f.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="colour"):
        tp.load(f)


def test_base_height_rules():
    p = filled()
    p.base_height_measurements_mm = [15120.0, 15123.0]
    assert any("2 мм" in e for e in tp.check(p).errors)
    p.base_height_measurements_mm = [15120.0]
    assert any("двух раз" in e for e in tp.check(p).errors)
    p.base_height_measurements_mm = []
    r = tp.check(p)
    assert r.ok and any("не соответствует ГОСТ" in w for w in r.warnings)


def test_tape_circumference():
    p = filled()
    p.circumference_tape.measurements_mm = [73500.0, 73509.0]   # 0.012 %
    assert any("0,01 %" in e for e in tp.check(p).errors)
    p.circumference_tape.measurements_mm = [73500.0, 73500.0, 74000.0]
    assert any("0,01 %" in e for e in tp.check(p).errors)
    p.circumference_tape.measurements_mm = [73500.0, 73504.0]
    p.circumference_tape.detour_corrections_mm = [3.0, 2.0]
    assert tp.check(p).ok
    assert p.tape_circumference_mm == pytest.approx(73497.0)


def test_measured_thickness():
    p = filled()
    p.belts[0].thickness_mm = None
    p.belts[0].thickness_source = "measured"
    p.belts[0].thickness_measurements_mm = [9.8, 10.1]
    assert any("0,2 мм" in e for e in tp.check(p).errors)
    p.belts[0].thickness_measurements_mm = [9.9, 10.0]
    assert tp.check(p).ok
    assert p.belts[0].thickness == pytest.approx(9.95)


def test_pontoon_needs_cover():
    p = filled()
    p.tank.type = "pontoon"
    assert any("floating_cover" in e for e in tp.check(p).errors)
    p.floating_cover = tp.FloatingCover(mass_kg=8000, diameter_mm=22800, lower_position_mm=1800)
    assert any("газового" in e for e in tp.check(p).errors)
    p.floating_cover.gas_space_measurements_mm = [300.0, 302.0]
    assert any("газового" in e for e in tp.check(p).errors)
    p.floating_cover.gas_space_measurements_mm = [300.0, 300.5]
    assert tp.check(p).ok


def test_volumetric_dead_cavity():
    p = filled()
    p.dead_cavity = tp.DeadCavity(source="volumetric", doses=[tp.Dose(10, 0.4), tp.Dose(5, 0.8)])
    assert any("возрастать" in e for e in tp.check(p).errors)
    p.dead_cavity.doses = [tp.Dose(10, 0.4), tp.Dose(40, 1.6), tp.Dose(70, 2.9)]
    assert tp.check(p).ok


def test_hydrostatic_needs_density():
    p = filled()
    p.liquid.level_mm = 3500.0
    assert any("плотность" in e for e in tp.check(p).errors)


def test_template_from_scan():
    from tests.test_gost_belts import make_belted_tank
    from tank_calibration.gost import analyse_tank

    g = analyse_tank(*make_belted_tank())
    p = tp.template(g, tank_id="7")
    assert len(p.belts) == 8
    assert all(b.height_scan_mm == pytest.approx(1500, abs=3) for b in p.belts)
    assert [b.number for b in p.belts] == list(range(1, 9))
