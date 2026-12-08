import shutil

import numpy as np
import pytest

from tank_calibration import params as tp
from tank_calibration.gost import calibration_table
from tank_calibration.gost.bottom import read_bottom
from tank_calibration.gost.uncertainty import capacity_uncertainty
from tank_calibration.report import (
    Calculation, all_documents, write_docx, write_pdf, write_viewer_json, write_xlsx,
)
from tank_calibration.report.doc import C, Table, _all_rows, _grid
from tests.test_bottom import write_bottom
from tests.test_capacity import setup


@pytest.fixture(scope="module")
def calc(tmp_path_factory):
    g, p = setup(tilt_deg=0.1)
    p.tank.id = "12"
    p.tank.date = "2025-03-12"
    p.tank.nominal_capacity_m3 = 5000
    p.liquid.stored_density_kg_m3 = 850
    p.base_height_measurements_mm = [12010, 12011]
    p.touch_point_height_mm = None
    f = tmp_path_factory.mktemp("b") / "b.txt"
    write_bottom(f)
    p.dead_cavity = tp.DeadCavity(source="bottom_survey", bottom_survey=str(f))
    p.internal_details = [tp.InternalDetail(name="опоры", volume_m3=0.15, h_from_mm=0, h_to_mm=120)]
    p.calibration.base_height_previous_mm = 12000
    p.calibration.owner = "АО «Владелец»"
    b = read_bottom(f)
    t = calibration_table(g, p, bottom=b)
    return Calculation(p, g, t, capacity_uncertainty(t, g, p, bottom=b), b)


def test_grid_spans():
    placed, ncol = _grid([[C("a", rowspan=2), C("b", colspan=2)], ["c", "d"]])
    assert ncol == 3
    pos = {cell.value: (r, c) for r, c, cell in placed}
    assert pos == {"a": (0, 0), "b": (0, 1), "c": (1, 1), "d": (1, 2)}
    t = Table("x", [[C("a", rowspan=2), C("b", colspan=2)], ["c", "d"]], [[1, 2, 3]])
    _, ncol, nhead, nrows = _all_rows(t)
    assert (ncol, nhead, nrows) == (3, 3, 4)       # header, numbering, body


def test_number_text():
    assert C(-0.2, 0).text() == "0"
    assert C(1234.5678, 3).text() == "1234,568"
    assert C(-5.0, 1).text() == "−5,0"


def test_documents_content(calc):
    docs = all_documents(calc)
    assert set(docs) == {"протокол", "градуировочная_таблица", "журнал", "акт_базовой_высоты"}
    caps = [b.caption for b in docs["протокол"].blocks if isinstance(b, Table)]
    for want in ("Б.1", "Б.2", "Б.3", "Б.8", "Б.9", "Б.10", "Б.11", "Б.12", "Б.13", "Б.14", "Б.15"):
        assert any(want in c for c in caps), want
    assert not any("Б.16" in c for c in caps)          # no floating cover
    gt = [b for b in docs["градуировочная_таблица"].blocks if isinstance(b, Table)]
    g1 = next(b for b in gt if "Г.1" in b.caption)
    n = len(calc.table.levels_mm)
    assert len(g1.rows) == (n + 1) // 2
    assert g1.rows[0][0].value == pytest.approx(calc.table.levels_mm[0] / 10)
    assert sum("Г.2" in b.caption for b in gt) == len(calc.table.belts)
    assert any("Г.3" in b.caption for b in gt)
    act = docs["акт_базовой_высоты"]
    text = " ".join(b.text for b in act.blocks if hasattr(b, "text"))
    assert "+0,088 %" in text and "не требуется" in text


def test_write_files(calc, tmp_path):
    from docx import Document as Docx
    from openpyxl import load_workbook
    docs = list(all_documents(calc).values())
    write_xlsx(docs, tmp_path / "d.xlsx")
    write_docx(docs, tmp_path / "d.docx")
    wb = load_workbook(tmp_path / "d.xlsx")
    assert wb.sheetnames == ["Протокол", "Градуировочная таблица", "Журнал", "Акт Нб"]
    d = Docx(tmp_path / "d.docx")
    assert any("Таблица Г.1" in p.text for p in d.paragraphs)
    write_viewer_json(calc, tmp_path / "v.json")
    import json
    v = json.loads((tmp_path / "v.json").read_text(encoding="utf-8"))
    assert len(v["table"]["levels_mm"]) == len(v["table"]["u_m3"])


@pytest.mark.skipif(not (shutil.which("soffice") or shutil.which("libreoffice")), reason="no LibreOffice")
def test_pdf(calc, tmp_path):
    doc = all_documents(calc)["журнал"]
    assert write_pdf([doc], tmp_path / "j.pdf")
    assert (tmp_path / "j.pdf").read_bytes()[:4] == b"%PDF"


def test_documents_8570(calc, tmp_path):
    from tank_calibration.report import documents_8570
    from tank_calibration.report.gost8570 import deviations_nsv
    docs = documents_8570(calc)
    assert set(docs) == {"протокол", "градуировочная_таблица", "журнал", "акт_базовой_высоты"}
    caps = [b.caption for b in docs["протокол"].blocks if isinstance(b, Table)]
    for want in ("Б.1", "Б.2", "Б.3", "Б.4", "Б.5", "Б.6", "Б.8", "Б.9", "Б.10", "Б.11", "Б.13", "Б.14"):
        assert any(c.startswith(f"Таблица {want} ") for c in caps), want
    nsv = deviations_nsv(calc.geometry)
    assert any(any(k.endswith("с") for k in row) for row in nsv.values())
    jt = [b for b in docs["журнал"].blocks if isinstance(b, Table)]
    d4 = next(b for b in jt if b.caption == "Таблица Д.4")
    assert len(d4.rows) == len(calc.table.levels_mm)
    act = docs["акт_базовой_высоты"]
    text = " ".join(b.text for b in act.blocks if hasattr(b, "text"))
    assert "корректировка градуировочной таблицы не требуется" in text
    write_docx(list(docs.values()), tmp_path / "d.docx")
    write_xlsx(list(docs.values()), tmp_path / "d.xlsx")


def test_dispatch_by_standard(calc):
    from tank_calibration.report import all_documents as docs
    calc.params.tank.standard = "8.570"
    try:
        caps = [b.caption for b in docs(calc)["журнал"].blocks if isinstance(b, Table)]
        assert "Таблица Д.1" in caps
    finally:
        calc.params.tank.standard = "8.996"


def test_tilt_table_numbers_each_generatrix_once(calc):
    from tank_calibration.report.gost8996 import _tilt_table
    t = _tilt_table(calc.geometry)
    nums = [r[k].value for r in t.rows for k in (0, 2) if not isinstance(r[k], str)]
    N = calc.geometry.n_generatrices
    assert sorted(nums) == list(range(N))
    assert len(t.rows) == (N + 1) // 2
