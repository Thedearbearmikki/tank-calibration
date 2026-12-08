from pathlib import Path

import numpy as np
import pytest

from tank_calibration.filtering import filter_tank_points
from tank_calibration.geometry.cylinder_fit import fit_cylinder_xy
from tank_calibration.io.survey import classify_label, read_survey

SCANS = Path(__file__).resolve().parent.parent / "data" / "scans"


@pytest.mark.parametrize(
    "label, kind, tank",
    [
        ("123", "wall", None),
        ("st2", "station", None),
        ("m1", "mark", None),
        ("mx4-1", "mark", None),
        ("prizma", "mark", None),
        ("a17", "area", None),
        ("a12-3", "area", None),
        ("p5", "belt", None),
        ("p13-4", "belt", "13"),
        ("belt12-0", "belt", "12"),
        ("luk", "hatch", None),
        ("luk6-9", "hatch", "6-9"),
        ("hatch22", "hatch", "22"),
        ("HATCH", "hatch", None),
        ("kor", "base_height", None),
        ("kor1", "base_height", None),
        ("kor28-1", "base_height", "28"),
        ("kbaz", "base_height", None),
        ("bh12", "base_height", "12"),
        ("okr1-5", "circ", "1"),
        ("prp3-2", "pipe", "3"),
        ("pipe12", "pipe", "12"),
        ("rep1", "benchmark", None),
        ("luk-uravnemer-baza", "gauge", None),
        ("p-overlap1", "other", None),
        ("B4", "other", None),
    ],
)
def test_classify_label(label, kind, tank):
    assert classify_label(label) == (kind, tank)


# file -> expected tank names (as found in labels; "?" = no number in labels)
EXPECTED = {
    "unknown/2021-06-07_tank-1,2,3,4.txt": ["1", "2", "3", "4"],
    "unknown/2024-09-02_tank-1,2,3,4,5,6,7,8.txt": [str(i) for i in range(1, 9)],
    "unknown/2024-05-23_tank-6-7,6-8,6-9.txt": ["6-7", "6-8", "6-9"],
    "unknown/2024-10-15_tank-26,28.txt": ["28", "?"],
    "bioen/2024-10-31_tank-7,8,10,11.txt": ["10", "11", "7", "8"],
    "bioen/2024-12-12_tank-9,16.txt": ["16", "9"],
    "bioen/2025-03-12_tank-12,14.txt": ["12", "14"],
    "bioen/2025-04-07_tank-13,15.txt": ["13", "15"],
    "bioen-terminal/2021-12-10_tank-1,2,3,4,5,6.txt": ["1", "2", "3", "4", "5", "6"],
    "unknown/2025-07-08_tank-12.txt": ["12"],
    "unknown/2026-05-21_tank-x.txt": ["?"],
}


@pytest.mark.parametrize("name, tanks", sorted(EXPECTED.items()))
def test_survey_split_into_tanks(name, tanks):
    survey = read_survey(SCANS / name)
    assert sorted(t.name for t in survey.tanks) == sorted(tanks)


def _all_surveys():
    return sorted(p.relative_to(SCANS).as_posix() for p in SCANS.rglob("*.txt"))


# RVS-300 surveys cover only 2.5-3.9 m of height: not enough to fit an axis
NOT_PROCESSABLE = {
    "bioen-klm/2023-11-27_tank-11.txt",
    "bioen-klm/2023-11-27_tank-7.txt",
}


@pytest.mark.parametrize("name", _all_surveys())
def test_every_tank_fits_a_cylinder(name):
    survey = read_survey(SCANS / name)
    assert survey.tanks, "no tank found"
    for tank in survey.tanks:
        if name in NOT_PROCESSABLE:
            with pytest.raises(RuntimeError):
                filter_tank_points(tank.wall)
            continue
        filt = filter_tank_points(tank.wall)
        cyl = fit_cylinder_xy(filt.points_tank[filt.mask])
        assert cyl.rmse < 0.03, f"tank {tank.name}: RMSE {cyl.rmse:.3f} m"
        assert filt.mask.mean() > 0.8
        assert np.ptp(filt.points_tank[filt.mask][:, 2]) > 5.0


def test_old_wall_labels_m_are_detected():
    survey = read_survey(SCANS / "unknown/2024-09-02_tank-1,2,3,4,5,6,7,8.txt")
    assert survey.wall_labelled_as_marks
