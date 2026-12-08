"""Writing calibration tables: level-capacity file for level gauge software."""

import csv
from pathlib import Path

import numpy as np

from .capacity import CalibrationTable


def _rows(table: CalibrationTable):
    """Level-capacity rows from the touch point: the dead cavity table, then the main one."""
    lv, vv = list(table.levels_mm), list(table.volumes_m3)
    mp_l, mp_v = table.dead_cavity_levels_mm, table.dead_cavity_volumes_m3
    if len(mp_l):
        keep = np.asarray(mp_l) < lv[0]
        lv = list(np.asarray(mp_l)[keep]) + lv
        vv = list(np.asarray(mp_v)[keep]) + vv
    return [(round(float(h)), round(float(v), 3)) for h, v in zip(lv, vv)]


def write_level_volume_xlsx(table: CalibrationTable, path) -> None:
    """
    Only the characteristic: level (mm) and capacity (m3), one sheet. When
    the dead cavity was measured (bottom survey, volumetric method) its
    table comes first, so the characteristic starts at the touch point.
    """
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "ГХ"
    ws.append(["Уровень, мм", "Вместимость, м³"])
    for h, v in _rows(table):
        ws.append([h, v])
    ws.column_dimensions["A"].width = 14
    ws.column_dimensions["B"].width = 18
    for row in ws.iter_rows(min_row=2, min_col=2, max_col=2):
        row[0].number_format = "0.000"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def write_level_volume_csv(table: CalibrationTable, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["level_mm", "volume_m3"])
        for h, v in _rows(table):
            w.writerow([h, f"{v:.3f}"])


def summary(table: CalibrationTable) -> str:
    t = table
    lines = [
        f"Длина окружности 1-го пояса: {t.outer_circumference_mm:.0f} мм ({'рулетка' if t.circumference_source == 'tape' else 'скан'})",
        f"Степень наклона: {t.eta:.5f}",
        f"Точка касания над низом стенки: {t.touch_point_mm:.0f} мм",
        f"Мёртвая полость: {t.dead_cavity_height_mm:.0f} мм, {t.dead_cavity_volume_m3:.3f} м³"
        + {"bottom_survey": " (съёмка днища)", "volumetric": " (объёмный метод)",
           "previous_table": " (предыдущая ГТ)"}.get(t.dead_cavity_source, ""),
    ]
    if t.unevenness_height_mm is not None:
        lines.append(f"Высота неровностей днища: {t.unevenness_height_mm:.0f} мм")
    if t.float_level_mm is not None:
        lines.append(f"Уровень всплытия покрытия: {t.float_level_mm:.0f} мм")
    lines.append("Пояс  h, мм  ΔR, мм  δ, мм   Lвн, мм   Δrг, мм   D, мм    м³/мм")
    for b in t.belts:
        lines.append(
            f"{b.number:>4} {b.height_mm:6.0f} {b.radius_dev_mm:7.1f} {b.thickness_mm:6.2f} "
            f"{b.inner_circumference_mm:9.0f} {b.hydro_dr_mm:8.2f} {b.diameter_mm:8.0f} "
            f"{b.coefficient_m3_per_mm:8.5f}"
        )
    lines.append(
        f"Вместимость при {t.levels_mm[-1]:.0f} мм: {t.volumes_m3[-1]:.3f} м³ "
        f"(приведена к {t.reference_temperature_c} °С)"
    )
    return "\n".join(lines)
