"""
Documents of a verification by GOST 8.570-2000: protocol of the
geometric method (appendix B), processing journal (appendix D),
calibration table with title page (appendix K) and act of annual base
height measurements (appendix L).

The calculation core is the same as for GOST R 8.996 (the formulas of
appendix G of GOST 8.570 coincide with appendix D of GOST R 8.996 for
the quantities used here); only the forms differ. Values that come from
the scan instead of plumb-line or rail readings are marked in the notes.

Author: tank-calibration project
"""

from typing import Dict, Optional

import numpy as np

from ..gost.belts import TankGeometry, local_radius
from ..gost.capacity import hydro_correction
from .doc import C, Document, PageBreak, Para, Signature, Table
from .gost8996 import (
    DASH, KIND, MONTHS, Calculation, _cm, _date, _num, _signature, tank_designation,
)

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII",
         "XIII", "XIV", "XV", "XVI"]


def _roman(k: int) -> str:
    return ROMAN[k - 1] if k <= len(ROMAN) else str(k)


def deviations_nsv(g: TankGeometry) -> Dict[int, Dict[str, float]]:
    """
    Radial deviations from belt 1 at each generatrix in the lower (н),
    middle (с) and upper (в) points of each belt, mm (table B.4). Lower and
    upper are the GOST R 8.996 sections; the middle is added at mid-belt.
    """
    dev = g.radius_deviation
    ref = {s.generatrix: (s.azimuth, s.radius) for s in g.sections if s.section == "circ"}
    seams = g.levels.seams
    out: Dict[int, Dict[str, float]] = {}
    for gen, d in dev.items():
        row = {}
        for key, v in d.items():
            k, sec = key.split()
            row[f"{k} {'н' if sec == 'lower' else 'в'}"] = v
        az, r0 = ref.get(gen, (None, None))
        if r0 is not None:
            for k in range(2, len(seams)):
                lo, hi = seams[k - 1], seams[k]
                r, _ = local_radius(g.wall, az, (lo + hi) / 2, h_range=(lo, hi))
                if r is not None:
                    row[f"{k} с"] = (r - r0) * 1000.0
        out[gen] = row
    return out


# =========================
# Protocol, appendix B
# =========================

def protocol(c: Calculation) -> Document:
    p, g, t, u = c.params, c.geometry, c.table, c.uncertainty
    ci = p.calibration
    d, m, y = _date(p)
    doc = Document("Протокол", landscape=True)
    doc.add(Para("ПРОТОКОЛ", bold=True, align="center", size=13),
            Para("поверки резервуара геометрическим методом", align="center"))
    doc.add(Table(
        "Таблица Б.1 — Общие данные",
        [[C("Код документа", rowspan=2), C("Регистрационный номер", rowspan=2), C("Дата", colspan=3),
          C("Основание для проведения поверки", rowspan=2), C("Место проведения поверки", rowspan=2),
          C("Средства измерений", rowspan=2), C("Резервуар", colspan=5)],
         ["число", "месяц", "год", "Тип", "Номер", "Назначение", "Наличие угла наклона",
          "Погрешность определения вместимости резервуара, %"]],
        [[ci.document_code, ci.registration_number, d, m, y, KIND.get(ci.kind, ci.kind), ci.place,
          "; ".join(ci.instruments), tank_designation(p), ci.tank_number or p.tank.id, "",
          "+" if t.eta > 0 else "−", C(float(u.rel_pct[-1]), 3)]],
        notes=["Графа 12: «+» при наличии угла наклона, «−» при его отсутствии."],
    ))
    doc.add(Table(
        "Таблица Б.2 — Условия проведения измерений",
        [["Температура воздуха, °С", "Скорость ветра, м/с", "Загазованность, мг/м³"]],
        [[_num(ci.air_temperature_c), _num(ci.wind_m_s), _num(ci.gas_mg_m3)]], numbering=False,
    ))

    tc = p.circumference_tape
    rows = [[C(i + 1), _num(tc.measurements_mm[i] if i < len(tc.measurements_mm) else None, 0),
             C(sum(tc.detour_corrections_mm), 0) if tc.measurements_mm else DASH] for i in range(2)]
    notes = [] if tc.measurements_mm else [
        f"Рулеткой не измерялась; длина окружности по скану {t.outer_circumference_mm:.0f} мм."]
    doc.add(Table("Таблица Б.3 — Длина окружности первого пояса",
                  [["Номер измерения", "Длина окружности", "Поправка на обход накладок"]],
                  rows, unit="В миллиметрах", numbering=False, notes=notes))

    nsv = deviations_nsv(g)
    gens = sorted(nsv)
    n = len(g.levels.heights)
    rows = []
    rows.append([C("I"), "3/4h₁"] + ["0" for _ in gens])
    for k in range(2, n + 1):
        pts = ["н", "с", "в"] if k < n else ["н", "с"]
        for j, s in enumerate(pts):
            head = [C(_roman(k) if k < n else f"{_roman(k)} (верхний)", rowspan=len(pts))] if j == 0 else []
            vals = [nsv[gg].get(f"{k} {s}") for gg in gens]
            rows.append(head + [s.upper()] + [C(v, 1) if v is not None else DASH for v in vals])
    doc.add(Table(
        "Таблица Б.4 — Радиальные отклонения образующих резервуара от вертикали",
        [[C("Номер пояса", rowspan=2), C("Точка измерения", rowspan=2),
          C("Показание линейки a, мм", colspan=len(gens))], [str(gg + 1) for gg in gens]],
        rows, numbering=False,
        notes=["Вместо показаний линейки — отклонения радиуса стенки от радиуса 1-го пояса на той же "
               "образующей по точкам скана, мм (положительные — наружу); «—» — нет точек скана."],
    ))

    lq = p.liquid
    doc.add(Table(
        "Таблица Б.5 — Параметры поверочной и хранимой жидкостей",
        [["Плотность жидкости при поверке ρ_ж.г, кг/м³", "Уровень жидкости при поверке H_г, мм",
          "Плотность хранимой жидкости ρ_ж.х, кг/м³"]],
        [[_num(lq.density_kg_m3, 1), _num(lq.level_mm, 0), _num(lq.stored_density_kg_m3, 1)]],
    ))
    heights = [bc.height_mm for bc in t.belts]
    doc.add(Table(
        "Таблица Б.6 — Параметры поясов резервуара",
        [["Номер пояса", "Высота пояса h_нi, мм", "Толщина пояса δ_i, мм", "Толщина слоя краски δ_с.к, мм",
          "Высота нахлёста h_нх, мм", "Схема нахлёста (+; −; 0)", "Толщина слоя антикоррозионного покрытия δ_с.п, мм"]],
        [[_roman(b.number), C(heights[i], 0), _num(b.thickness, 1), C(b.paint_mm, 1), C(b.overlap_mm, 0),
          ("+" if b.overlap_sign > 0 else "−") if b.overlap_mm else "0", C(b.coating_mm, 1)]
         for i, b in enumerate(p.belts)],
        notes=["Высоты поясов по точкам швов скана с учётом нахлёста (Г.12)."],
    ))
    if p.internal_details:
        doc.add(Table(
            "Таблица Б.8 — Внутренние детали прочей формы",
            [[C("Объём, м³", rowspan=2), C("Высота от днища, мм", colspan=2),
              C("Расстояние от стенки первого пояса l_д, мм", rowspan=2), C("Число разбиваний", colspan=2),
              C("Угол φ₁, …°", rowspan=2)],
             ["Нижняя граница h_д", "Верхняя граница h_д", "N₀", "n₀"]],
            [[C(dd.volume_m3, 3), C(dd.h_from_mm, 0), C(dd.h_to_mm, 0), DASH, DASH, DASH, DASH]
             for dd in p.internal_details],
        ))
    dc = p.dead_cavity
    hmp = t.dead_cavity_height_mm
    doc.add(Table(
        "Таблица Б.9 — Параметры «мёртвой» полости с приёмо-раздаточным патрубком (ПРП)",
        [[C("Высота h_м.п, мм, ПРП под номером", colspan=4), C("Угол φ₂, …°, ПРП под номером", colspan=4),
          C("Вместимость V_м.п, м³", rowspan=2)], ["1", "2", "3", "4", "1", "2", "3", "4"]],
        [[C(hmp, 0), "", "", "", _num(dc.pipe_angle_deg, 1), "", "", "",
          C(t.dead_cavity_volume_m3, 3) if dc.source in ("volumetric", "previous_table") else ""]],
        notes=["Графу 9 заполняют только при определении вместимости «мёртвой» полости объёмным методом "
               "и при принятии её по 5.3.1.5."],
    ))
    if c.bottom is not None:
        b = c.bottom
        npt = len(b.radii[0])
        rows = []
        for mm, _ in enumerate(b.radii):
            z = b.z(mm)                          # from the centre outwards
            reads = [-v for v in z]              # conventional reading: touch point = 0
            cells = [DASH] + [C(v, 0) for v in reads][-8:]
            cells += [""] * (9 - len(cells))
            rows.append([C(mm + 1), C(1)] + cells[:9])
        doc.add(Table(
            "Таблица Б.10 — Неровности днища",
            [[C("Номер радиуса", rowspan=2), C("Номер измерения", rowspan=2),
              C("Отсчёт по рейке при установлении её в точках концентрической окружности", colspan=9)],
             ["0"] + ROMAN[:8]],
            rows, unit="В миллиметрах",
            notes=["Условные отсчёты по съёмке днища тахеометром: отсчёт в точке касания днища грузом "
                   "рулетки принят 0, больший отсчёт — ниже. Окружность VIII — у стенки; точка 0 (центр) "
                   f"не измерялась. На радиусе {npt} точек."],
        ))
        doc.add(Table(
            "Таблица Б.11 — Высота превышения точки касания днища грузом рулетки и диаметр центральной трубы",
            [[C("Отсчёт по рейке в точке касания днища грузом рулетки", colspan=2),
              C("Диаметр центральной трубы", rowspan=2)], ["1-е измерение", "2-е измерение"]],
            [[C(b.touch_mm[0][2] - b.touch_z, 0),
              C(b.touch_mm[1][2] - b.touch_z, 0) if len(b.touch_mm) > 1 else DASH, DASH]],
            unit="В миллиметрах", numbering=False,
        ))
    bh = p.base_height_measurements_mm
    doc.add(Table(
        "Таблица Б.13 — Базовая высота резервуара",
        [[C("Точка измерения базовой высоты H_б", rowspan=2), C("Номер измерения", colspan=2)], ["1", "2"]],
        [[C(ci.base_height_point, align="left")] + [_num(bh[i] if i < len(bh) else None, 0) for i in range(2)]],
        unit="В миллиметрах", numbering=False,
    ))
    lm = np.asarray(g.tilt.chime_heights) * 1000.0
    lm = lm.max() - lm                           # reading: larger = lower
    N = len(lm)
    half = N // 2
    rows = [[C(i + 1), C(lm[i], 1), C(half + i + 1) if half + i < N else "",
             C(lm[half + i], 1) if half + i < N else ""] for i in range(half)]
    doc.add(Table(
        "Таблица Б.14 — Степень наклона и угол приближённого направления наклона резервуара",
        [["Номер точки разбивки k от 1 до m/2", "Отсчёт по рейке l_k, мм",
          "Номер точки разбивки k от (m/2 + 1) до m", "Отсчёт по рейке l_k, мм"]],
        rows,
        notes=[f"Отсчёты вычислены по оси резервуара (η = {t.eta:.5f}, φ = {g.tilt.phi:.1f}°), "
               "а не измерены рейкой на уторе."],
    ))
    fc = p.floating_cover
    if fc is not None and p.tank.type in ("pontoon", "floating_roof"):
        holes = (list(fc.hole_diameters_mm) + [None] * 3)[:3]
        doc.add(Table(
            "Таблица Б.15 — Плавающее покрытие",
            [[C("Масса m_п, кг", rowspan=2), C("Диаметр D_п, мм", rowspan=2),
              C("Расстояние от днища резервуара при крайнем положении, мм", colspan=2),
              C("Диаметр отверстия, мм", colspan=3), C("Параметры опоры", colspan=3),
              C("Уровень жидкости в момент всплытия H_всп, мм", rowspan=2),
              C("Объём жидкости в момент всплытия V_всп, м³", rowspan=2)],
             ["нижнем h_п", "верхнем h_п", "D1", "D2", "D3", "Диаметр, мм", "Число, шт.", "Высота, мм"]],
            [[_num(fc.mass_kg, 0), _num(fc.diameter_mm, 0), _num(fc.lower_position_mm, 0), DASH]
             + [_num(h, 0) for h in holes] + [DASH, DASH, DASH, DASH, DASH]],
            notes=["Графы 11 и 12 заполняют только при применении объёмного метода."],
        ))
        gs = fc.gas_space_measurements_mm
        if gs and p.tank.type == "floating_roof":
            doc.add(Table(
                "Таблица Б.16 — Высота газового пространства в плавающей крыше",
                [[C("Точка измерения высоты газового пространства h_г", rowspan=2),
                  C("Номер измерения", colspan=2)], ["1", "2"]],
                [[C("Риска измерительного люка", align="left")]
                 + [_num(gs[i] if i < len(gs) else None, 0) for i in range(2)]],
                unit="В миллиметрах", numbering=False,
            ))
    doc.add(Signature(labels=("должности", "подписи и оттиски поверительного клейма, печатей (штампов)",
                              "инициалы, фамилии"),
                      values=(ci.specialist_position, "", ci.specialist)))
    return doc


# =========================
# Journal, appendix D
# =========================

def journal(c: Calculation) -> Document:
    p, g, t = c.params, c.geometry, c.table
    doc = Document("Журнал", landscape=True)
    doc.add(Para("ЖУРНАЛ", bold=True, align="center", size=13),
            Para("обработки результатов измерений при поверке геометрическим методом", align="center"),
            Para(f"Д.1 Длина наружной окружности первого пояса L_н = {t.outer_circumference_mm:.0f} мм "
                 f"({'рулетка' if t.circumference_source == 'tape' else 'скан'})."),
            Para(f"Д.2 Длина внутренней окружности первого пояса L_вн = {t.belts[0].inner_circumference_mm:.0f} мм; "
                 f"L_вн.ц = {t.belts[0].inner_circumference_mm - 2 * np.pi * t.belts[0].hydro_dr_mm:.0f} мм."),
            Para("Д.3 Вычисление длин внутренних окружностей вышестоящих поясов"))
    nsv = deviations_nsv(g)
    gens = sorted(nsv)
    s = np.sqrt(1 + t.eta ** 2)
    n = len(t.belts)
    rows = []
    for i, bc in enumerate(t.belts):
        k = bc.number
        pts = ["3/4h₁"] if k == 1 else (["н", "с", "в"] if k < n else ["н", "с"])
        Vc = np.pi * bc.diameter_mm ** 2 * bc.height_mm * s / 4e9
        Lc = bc.inner_circumference_mm - 2 * np.pi * bc.hydro_dr_mm
        for j, pt in enumerate(pts):
            vals = ["0" for _ in gens] if k == 1 else [
                C(nsv[gg].get(f"{k} {pt}"), 1) if nsv[gg].get(f"{k} {pt}") is not None else DASH for gg in gens]
            head = [C(k if k < n else f"{k} (верхний)", rowspan=len(pts))] if j == 0 else []
            tail = ([C(bc.radius_dev_mm, 1, rowspan=len(pts)), C(bc.radius_dev_mm, 1, rowspan=len(pts)),
                     C(bc.inner_circumference_mm, 0, rowspan=len(pts)), C(Lc, 0, rowspan=len(pts)),
                     C(bc.height_mm, 0, rowspan=len(pts)), C(Vc, 3, rowspan=len(pts))] if j == 0 else [])
            rows.append(head + [pt] + vals + tail)
    doc.add(Table(
        "Таблица Д.1",
        [[C("Номер пояса", rowspan=2), C("Точка измерения", rowspan=2),
          C("Номер образующей резервуара", colspan=len(gens)), C("a_срi", rowspan=2), C("ΔR_срi", rowspan=2),
          C("L_вн i", rowspan=2), C("L_вн.ц i", rowspan=2), C("h_i", rowspan=2), C("V_цi", rowspan=2)],
         [str(gg + 1) for gg in gens]],
        rows, numbering=False,
        notes=["Отклонения на образующих — по точкам скана, мм; a_ср и ΔR_ср — отклонение радиуса пояса "
               "от 1-го по окружности, подобранной по всем точкам пояса; длины и высоты в мм, V_ц в м³."],
    ))
    doc.add(
        Para(f"Д.4 Степень наклона резервуара η = {t.eta:.5f}."),
        Para(f"Д.5 Угол направления наклона резервуара φ = {g.tilt.phi:.1f}°."),
        Para(f"Д.6 Базовая высота H_б = {p.base_height_mm:.0f} мм." if p.base_height_mm else "Д.6 Базовая высота H_б: не измерена."),
        Para(f"Д.7 Исходный уровень H_и = {t.dead_cavity_height_mm:.0f} мм."),
        Para(f"Д.8 Вместимость «мёртвой» полости: H_м.п = {t.dead_cavity_height_mm:.0f} мм; "
             f"V_м.п = {t.dead_cavity_volume_m3:.3f} м³"
             + (f"; высота неровностей днища {t.unevenness_height_mm:.0f} мм" if t.unevenness_height_mm is not None else "")
             + "."),
    )
    fc = p.floating_cover
    rho = p.liquid.stored_density_kg_m3
    if t.float_level_mm is not None and fc and rho:
        Vp = fc.mass_kg / rho
        doc.add(Para(f"Д.9 Масса плавающего покрытия m_п = {fc.mass_kg:.0f} кг; V_п = {Vp:.3f} м³; "
                     f"V_всп = {t.volume_at(t.float_level_mm) - t.dead_cavity_volume_m3:.3f} м³."))
    tops = [bc.bottom_mm + bc.height_mm for bc in t.belts]
    dv = hydro_correction(np.array(tops), tops, [bc.height_mm for bc in t.belts],
                          [bc.thickness_mm for bc in t.belts], t.belts[0].diameter_mm, t.eta, rho)
    doc.add(Para("Д.10 Вычисление поправки к вместимости пояса резервуара за счёт гидростатического давления жидкости"))
    doc.add(Table(
        "Таблица Д.3",
        [["Номер пояса", "Высота участка, мм", "Уровень наполнения, мм", "ΔV_гi, м³"]],
        [[C(bc.number), C(bc.height_mm, 0),
          C(tops[i] - t.touch_point_mm, 0) if tops[i] - t.touch_point_mm >= 3000 else DASH,
          C(dv[i], 3) if tops[i] - t.touch_point_mm >= 3000 and rho else DASH]
         for i, bc in enumerate(t.belts)],
        notes=["Участки — пояса целиком; внутри поясов поправка интерполируется линейно."
               + ("" if rho else " Плотность хранимой жидкости не задана, поправка не вычислялась.")],
    ))
    lv, V = t.levels_mm, t.volumes_m3
    coef = np.append(np.diff(V) / np.maximum(np.diff(lv), 1e-9), np.nan)
    doc.add(Para("Д.11 Составление градуировочной таблицы"))
    doc.add(Table(
        "Таблица Д.4",
        [["Уровень заполнения, см", "Вместимость, м³", "Коэффициент вместимости, м³/мм"]],
        [[_cm(lv[i]), C(V[i], 3), C(coef[i], 3) if np.isfinite(coef[i]) else ""] for i in range(len(lv))],
        numbering=False,
    ))
    doc.add(_signature(p, "Вычисления провёл"), Para("«__» ________ 20__ г."))
    return doc


# =========================
# Calibration table, appendix K
# =========================

def calibration_table_doc(c: Calculation) -> Document:
    p, t, u = c.params, c.table, c.uncertainty
    ci = p.calibration
    doc = Document("Градуировочная таблица")
    doc.add(
        Para("УТВЕРЖДАЮ", align="right", bold=True),
        Para(ci.approver or "____________________", align="right"),
        Para("ГРАДУИРОВОЧНАЯ ТАБЛИЦА", bold=True, align="center", size=13),
        Para("на стальной вертикальный цилиндрический резервуар", align="center"),
        Para(f"{tank_designation(p)} № {ci.tank_number or p.tank.id}", align="center", bold=True),
        Para(f"Организация: {ci.owner or '________'}"),
        Para(f"Погрешность определения вместимости: ±{u.rel_pct[-1]:.2f} %".replace(".", ",")),
    )
    if t.float_level_mm is not None:
        doc.add(Para(f"Участок ниже H_п.м = {t.float_level_mm:.0f} мм для государственных учётных и торговых "
                     "операций с нефтью и нефтепродуктами, взаимных расчётов между поставщиком и потребителем "
                     "не используется"))
    doc.add(
        Para(f"Срок очередной поверки: {ci.next_calibration or '________'}"),
        Signature(lead="Поверители", labels=("подпись", "должность, инициалы, фамилия"),
                  values=("", f"{ci.specialist_position} {ci.specialist}".strip())),
        PageBreak(),
        Para(f"Организация: {ci.owner or '________'}"),
        Para(f"Резервуар № {ci.tank_number or p.tank.id}"),
    )
    lv, V = t.levels_mm, t.volumes_m3
    n = len(lv)
    half = (n + 1) // 2
    rows = []
    for i in range(half):
        j = half + i
        rows.append([_cm(lv[i]), C(V[i], 3)] + ([_cm(lv[j]), C(V[j], 3)] if j < n else ["", ""]))
    doc.add(Table("Таблица К.1 — Посантиметровая вместимость пояса резервуара",
                  [["Уровень наполнения, см", "Вместимость, м³"] * 2], rows, numbering=False))
    for bc in t.belts:
        k = bc.coefficient_m3_per_mm
        lo = max(bc.bottom_mm - t.touch_point_mm, t.dead_cavity_height_mm)
        hi = bc.bottom_mm + bc.height_mm - t.touch_point_mm
        rows = [[x for cc in range(3) for x in (C(r + 1 + 3 * cc), C(k * (r + 1 + 3 * cc), 3))] for r in range(3)]
        doc.add(Table(
            f"Таблица К.2 — Средняя вместимость пояса резервуара в пределах вместимости, приходящейся на 1 см "
            f"высоты наполнения. Пояс {bc.number} (уровни {lo / 10:.0f}–{hi / 10:.0f} см)",
            [["Уровень наполнения, мм", "Вместимость, м³"] * 3], rows, numbering=False,
        ))
    return doc


# =========================
# Act, appendix L
# =========================

def base_height_act(c: Calculation) -> Optional[Document]:
    p = c.params
    ci = p.calibration
    if ci.base_height_previous_mm is None or not p.base_height_measurements_mm:
        return None
    mean, prev = p.base_height_mm, ci.base_height_previous_mm
    delta = (mean - prev) / prev * 100
    d, m, y = _date(p)
    date = f"«{d}» {MONTHS[m - 1]} {y} г." if d else "«__» ________ 20__ г."
    cap = p.tank.nominal_capacity_m3
    return Document("Акт Нб").add(
        Para("УТВЕРЖДАЮ", align="right", bold=True),
        Para(ci.approver or "Руководитель предприятия — владельца резервуара (директор, гл. инженер)", align="right"),
        Para("АКТ", bold=True, align="center", size=13),
        Para("измерений базовой высоты резервуара", align="center"),
        Para(f"от {date}", align="center"),
        Para(f"Составлен в том, что комиссия, назначенная приказом по {ci.owner or '________'}, провела по "
             f"ГОСТ 8.570 контрольные измерения базовой высоты резервуара {tank_designation(p)}"
             + (f", номинальная вместимость {cap:.0f} м³" if cap else "")
             + f", № {ci.tank_number or p.tank.id}"
             + (f", при температуре окружающего воздуха {ci.air_temperature_c:g} °С." if ci.air_temperature_c is not None else ".")),
        Para("Результаты измерений представлены в таблице 1."),
        Table("Таблица 1",
              [[C("Базовая высота резервуара", colspan=2), C("Уровень жидкости в резервуаре", rowspan=2)],
               ["Среднее арифметическое значение результатов двух измерений (H_б)_k",
                "Значение базовой высоты, установленное при поверке резервуара (H_б)_п"]],
              [[C(mean, 0), C(prev, 0), _num(ci.liquid_level_at_act_mm, 0)]], unit="В миллиметрах"),
        Para("Относительное изменение базовой высоты резервуара δ_б = ((H_б)_k − (H_б)_п) / (H_б)_п · 100 = "
             + f"{delta:+.3f} %.".replace(".", ",", 1)),
        Para("Вывод — " + ("требуется корректировка градуировочной таблицы (изменение больше 0,1 %, И.15)."
                           if abs(delta) > 0.1 else "корректировка градуировочной таблицы не требуется.")),
        Signature(lead="Председатель комиссии", labels=("подпись", "инициалы, фамилия"), values=("", "")),
        Signature(lead="Члены комиссии:", labels=("подпись", "инициалы, фамилия"), values=("", "")),
    )


def all_documents(c: Calculation) -> Dict[str, Document]:
    out = {"протокол": protocol(c), "градуировочная_таблица": calibration_table_doc(c), "журнал": journal(c)}
    act = base_height_act(c)
    if act is not None:
        out["акт_базовой_высоты"] = act
    return out
