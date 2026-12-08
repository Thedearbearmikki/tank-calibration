import numpy as np
import pytest

from tank_calibration import params as tp
from tank_calibration.gost import calibration_table
from tank_calibration.gost.bottom import read_bottom
from tests.test_capacity import setup, ideal

_trapz = getattr(np, "trapezoid", None) or np.trapz
R_IN = 11690.0  # mm, inner radius of the tank in test_capacity.setup


def cone(r, sag=60.0):
    """Bottom height (mm): lowest at the centre, rising linearly to the wall."""
    return -sag * (1 - r / R_IN)


def write_bottom(path, n_rad=16, n_pts=8, sag=60.0, tilt=0.0, pipe_mm=250.0,
                 touch_r=10500.0, touch_az=30.0, shift=(503.2, -811.7), rot_deg=37.0,
                 mirror=True, z0=100.0, drop=()):
    """Bottom survey in a foreign coordinate system (shifted, rotated, mirrored)."""
    rot = np.radians(rot_deg)
    tilt_dir = np.radians(70.0)

    def h(x, y):
        r = np.hypot(x, y)
        return z0 + cone(r, sag) + tilt * (x * np.cos(tilt_dir) + y * np.sin(tilt_dir))

    def out(x, y, z):
        u = x * np.cos(rot) - y * np.sin(rot) + shift[0]
        v = x * np.sin(rot) + y * np.cos(rot) + shift[1]
        if mirror:
            u, v = v, u
        return f"{u / 1000:.4f},{v / 1000:.4f},{z / 1000:.4f}"

    lines = ["st1,0.0,0.0,1.5"]
    for m in range(n_rad):
        a = np.radians(360.0 / n_rad * m + 5.0)
        for i in range(n_pts, 0, -1):
            if (m, i) in drop:
                continue
            r = R_IN * i / n_pts * (0.98 + 0.04 * ((m * 7 + i) % 5) / 4 if i < n_pts else 1)
            x, y = r * np.cos(a), r * np.sin(a)
            lines.append(f"dn{m}-{9 - i}," + out(x, y, h(x, y)))
    ta = np.radians(touch_az)
    tx, ty = touch_r * np.cos(ta), touch_r * np.sin(ta)
    tz = h(tx, ty)
    lines += [f"tp-1,{out(tx, ty, tz)}", f"tp-2,{out(tx, ty, tz + 0.5)}"]
    px, py = R_IN - 300, 0.0
    lines += [f"pipe-1,{out(px, py, tz + pipe_mm)}", f"pipe-2,{out(px, py, tz + pipe_mm)}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tz + 0.25 - z0  # touch point above the wall foot (mean of 2 readings)


def exact_volume(level_from_touch, touch_above_foot, sag=60.0):
    """Volume of the cone bottom below a level, analytic (m3)."""
    r = np.linspace(0, R_IN, 20001)
    z = cone(r, sag) - (touch_above_foot - 0.0)  # bottom from the touch point, foot at 0
    depth = np.clip(level_from_touch - z, 0, None)
    return float(_trapz(2 * np.pi * r * depth, r) / 1e9)


def test_tie_in_and_heights(tmp_path):
    f = tmp_path / "b.txt"
    b_l = write_bottom(f)
    b = read_bottom(f, capacity_m3=5000)
    assert b.wall_radius_mm == pytest.approx(R_IN, abs=1)
    assert b.touch_point_height_mm == pytest.approx(b_l, abs=0.5)
    assert b.dead_cavity_height_mm == pytest.approx(250 - 0.25, abs=0.1)
    # highest bottom point is at the wall, i.e. -b_l from the touch point
    assert b.unevenness_height_mm == pytest.approx(-b_l, abs=0.5)
    assert not [w for w in b.warnings if "радиус" in w]


def test_volume_of_cone_bottom(tmp_path):
    f = tmp_path / "b.txt"
    b_l = write_bottom(f)
    b = read_bottom(f)
    for lv in (-b_l + 1, 0.0, 30.0, 250.0):
        assert b.volume(lv) == pytest.approx(exact_volume(lv, b_l), rel=0.03, abs=0.05), lv
    # above every point the volume grows like a cylinder of the wall radius
    dv = b.volume(400.0) - b.volume(300.0)
    assert dv == pytest.approx(np.pi * R_IN ** 2 * 100 / 1e9, rel=0.01)


def test_tilt_cancels_in_touch_height(tmp_path):
    f = tmp_path / "b.txt"
    b_l = write_bottom(f, tilt=0.004)  # 4 mm per metre: +-47 mm at the wall
    b = read_bottom(f)
    assert b.touch_point_height_mm == pytest.approx(b_l, abs=1.0)


def test_unequal_radii_rejected(tmp_path):
    f = tmp_path / "b.txt"
    write_bottom(f, drop={(3, 4)})
    with pytest.raises(ValueError, match="разное число точек"):
        read_bottom(f)


def test_too_few_radii_warns(tmp_path):
    f = tmp_path / "b.txt"
    write_bottom(f, n_rad=10)
    b = read_bottom(f, capacity_m3=20000)
    assert any("таблице 7" in w for w in b.warnings)


def test_table_with_bottom_survey(tmp_path):
    g, p = setup()
    p.touch_point_height_mm = None
    p.dead_cavity = tp.DeadCavity(source="bottom_survey", bottom_survey="b.txt")
    p.internal_details = [tp.InternalDetail(name="опора", volume_m3=0.2, h_from_mm=0, h_to_mm=100)]
    f = tmp_path / "b.txt"
    b_l = write_bottom(f)
    b = read_bottom(f)
    t = calibration_table(g, p, bottom=b)

    assert t.touch_point_mm == pytest.approx(b_l, abs=0.5)
    h_mp = round(b.dead_cavity_height_mm)
    assert t.dead_cavity_height_mm == h_mp
    assert t.levels_mm[0] == h_mp
    assert t.dead_cavity_volume_m3 == pytest.approx(b.volume(h_mp) - 0.2, abs=0.002)
    # dead cavity table: from the touch point up to h_mp, ends at V_mp
    assert t.dead_cavity_levels_mm[0] == 0 and t.dead_cavity_levels_mm[-1] == h_mp
    assert t.dead_cavity_volumes_m3[-1] == pytest.approx(t.volumes_m3[0], abs=0.001)
    assert np.all(np.diff(t.dead_cavity_volumes_m3) >= 0)
    # no jump where the bottom part meets the belts, and the cylinder above
    step = np.diff(t.volumes_m3)
    assert step.max() < ideal(10) * 1.01
    assert t.volume_at(5000) - t.volume_at(1000) == pytest.approx(ideal(4000), rel=3e-4)
    # total from the bottom: the cone volume plus the cylinder above the foot
    exp = exact_volume(5000, b_l) - 0.2
    assert t.volume_at(5000) == pytest.approx(exp, rel=1e-3)


def test_level_volume_file_starts_at_touch_point(tmp_path):
    from tank_calibration.gost.export import write_level_volume_csv
    g, p = setup()
    p.touch_point_height_mm = None
    p.dead_cavity = tp.DeadCavity(source="bottom_survey", bottom_survey="b.txt")
    f = tmp_path / "b.txt"
    write_bottom(f)
    t = calibration_table(g, p, bottom=read_bottom(f))
    out = tmp_path / "t.csv"
    write_level_volume_csv(t, out)
    rows = out.read_text(encoding="utf-8").splitlines()
    assert rows[1].startswith("0;")
    lv = [int(r.split(";")[0]) for r in rows[1:]]
    assert lv == sorted(set(lv))
    assert t.dead_cavity_height_mm in lv
