"""
Documents of a calibration by GOST R 8.996-2020 (external method with a
total station, section 13): measurement protocol (appendix B), act of
base height measurements (appendix V), title page and calibration table
(appendix G) and processing journal (appendix L).

Tables that do not apply to the tank are left out, as the footnote to
appendix B says. Values that come from the scan rather than from
readings at generatrices are marked in the notes.

Author: tank-calibration project
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from ..gost.belts import TankGeometry
from ..gost.bottom import BottomSurvey
from ..gost.capacity import CalibrationTable
from ..gost.uncertainty import Uncertainty
from ..params import TankParams
from .doc import C, Cell, Document, PageBreak, Para, Signature, Table

KIND = {"primary": "первичная", "periodic": "периодическая", "extraordinary": "внеочередная"}
MONTHS = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа",
          "сентября", "октября", "ноября", "декабря"]
DASH = "—"


@dataclass
class Calculation:
    params: TankParams
    geometry: TankGeometry
    table: CalibrationTable
    uncertainty: Uncertainty
    bottom: Optional[BottomSurvey] = None


def tank_designation(p: TankParams) -> str:
    t = {"fixed_roof": "РВС", "pontoon": "РВСП", "floating_roof": "РВСПК"}.get(p.tank.type, "РВС")
    cap = p.tank.nominal_capacity_m3
    return f"{t}-{cap:.0f}" if cap else t


def _date(p: TankParams):
    try:
        y, m, d = p.tank.date.split("-")
        return int(d), int(m), int(y)
    except ValueError:
        return None, None, None


def _num(v, d=1):
    return C(v, d) if v is not None else C(DASH)


def _signature(p: TankParams, lead: str = "") -> Signature:
    ci = p.calibration
    return Signature(lead=lead, values=(ci.specialist_position, "", ci.specialist))


# =========================
# Protocol, appendix B
# =========================

def protocol(c: Calculation) -> Document:
    p, g, t, u = c.params, c.geometry, c.table, c.uncertainty
    ci = p.calibration
    d, m, y = _date(p)
    doc = Document("Протокол", landscape=g.n_generatrices > 12)
    doc.add(Para("ПРОТОКОЛ", bold=True, align="center", size=13),
            Para("измерений параметров резервуара", align="center"))

    doc.add(Table(
        "Таблица Б.1 — Общие данные",
        [[C("Код документа", rowspan=2), C("Регистрационный номер", rowspan=2),
          C("Дата", colspan=3), C("Основание для проведения калибровки", rowspan=2)],
         ["число", "месяц", "год"]],
        [[ci.document_code, ci.registration_number, d, m, y, KIND.get(ci.kind, ci.kind)]],
    ))
    doc.add(Table(
        "Продолжение таблицы Б.1",
        [["Место проведения", "Рабочие эталоны и вспомогательные средства"]],
        [[ci.place, "; ".join(ci.instruments)]], widths=[1, 2],
    ))
    doc.add(Table(
        "Окончание таблицы Б.1",
        [[C("Резервуар", colspan=3)], ["Тип", "Номер", "Погрешность определения вместимости резервуара, %"]],
        [[tank_designation(p), ci.tank_number or p.tank.id, C(float(u.rel_pct[-1]), 3)]],
    ))

    doc.add(Table(
        "Таблица Б.2 — Условия проведения измерений",
        [[C("Температура, °С", colspan=4), C("Загазованность, мг/м³", rowspan=3),
          C("Высота превышения призмы th, мм", rowspan=3)],
         [C("воздуха", rowspan=2), C("стенки резервуара", colspan=3)],
         ["t_ст", "t_ст max", "t_ст min"]],
        [[_num(ci.air_temperature_c), _num(p.wall_temperature_c), _num(ci.wall_temperature_max_c),
          _num(ci.wall_temperature_min_c), _num(ci.gas_mg_m3), _num(ci.prism_height_mm, 0)]],
    ))
    doc.add(Table(
        "Окончание таблицы Б.2",
        [["Скорость ветра, м/с", "Влажность воздуха, %", "Материал стенки резервуара"]],
        [[_num(ci.wind_m_s), _num(ci.humidity_pct, 0), ci.wall_material]], numbering=False,
    ))

    bh = p.base_height_measurements_mm
    doc.add(Table(
        "Таблица Б.3 — Базовая высота резервуара",
        [[C("Точка измерения базовой высоты H_б", rowspan=2), C("Номер измерения", colspan=2)], ["1", "2"]],
        [[C(ci.base_height_point, align="left")] + [_num(bh[i] if i < len(bh) else None, 0) for i in range(2)]],
        unit="В миллиметрах", numbering=False,
    ))

    if c.bottom is not None:
        doc.add(*_bottom_tables(c.bottom))
    if p.internal_details:
        doc.add(Table(
            "Таблица Б.10 — Параметры внутренних деталей",
            [[C("Диаметр, мм", rowspan=2), C("Объём, м³", rowspan=2),
              C("Высота границы детали от днища, мм", colspan=2), C("f_вд, мм", rowspan=2)],
             ["Нижняя h_вд", "Верхняя h_вд"]],
            [[DASH, C(dd.volume_m3, 3), C(dd.h_from_mm, 0), C(dd.h_to_mm, 0), DASH]
             for dd in p.internal_details],
            notes=[f"Детали: {', '.join(dd.name for dd in p.internal_details if dd.name)}"]
            if any(dd.name for dd in p.internal_details) else [],
        ))

    tc = p.circumference_tape
    if tc.measurements_mm:
        S = max(1, int(np.ceil(np.mean(tc.measurements_mm) / (p.accuracy.tape_length_m * 1000))))
        rows = [[C(i + 1), C(v, 0)] + ([C(sum(tc.detour_corrections_mm), 0, rowspan=len(tc.measurements_mm)),
                                         C(S, rowspan=len(tc.measurements_mm))] if i == 0 else [])
                for i, v in enumerate(tc.measurements_mm)]
        doc.add(Table(
            "Таблица Б.11 — Длина наружной окружности первого пояса",
            [["Номер измерения", "Длина наружной окружности L_н, мм",
              "Поправка на обход накладок ΣΔl_обх, мм", "Число укладок ленты n_1, шт"]],
            rows,
        ))

    doc.add(_radial_table(g))
    doc.add(_tilt_table(g))

    rows = []
    seams = g.levels.seams * 1000
    for i, b in enumerate(p.belts):
        rows.append([C(b.number), C(seams[i], 0), DASH, C(b.overlap_mm, 0), _num(b.thickness, 1),
                     C(b.paint_mm, 1), C(b.coating_mm, 1), "+" if b.overlap_sign > 0 else "−"])
    doc.add(Table(
        "Таблица Б.14 — Параметры поясов резервуара",
        [[C("Номер пояса", rowspan=3), C("Высота", colspan=3), C("Толщина", colspan=3),
          C("Индекс нахлёста (+; −0)", rowspan=3)],
         [C("превышения th_k на образующей", colspan=2), C("нахлёста h_нх", rowspan=2),
          C("пояса δ_k", rowspan=2), C("слоя краски δ_с.к", rowspan=2), C("покрытия δ_с.п", rowspan=2)],
         ["0", "N/2"]],
        rows, unit="В миллиметрах",
        notes=["Высоты нижних швов поясов определены по точкам швов при сканировании стенки, "
               "в системе оси резервуара; поэтому графа 3 не заполняется."],
    ))

    lq = p.liquid
    doc.add(Table(
        "Таблица Б.15 — Параметры жидкости",
        [[C("Уровень жидкости при калибровке H_г, мм", rowspan=2), C("Плотность, кг/м³", colspan=2)],
         ["жидкости при калибровке ρ_ж.г", "хранимой жидкости ρ_ж.х"]],
        [[_num(lq.level_mm, 0), _num(lq.density_kg_m3, 1), _num(lq.stored_density_kg_m3, 1)]],
    ))

    fc = p.floating_cover
    if fc is not None and p.tank.type in ("pontoon", "floating_roof"):
        holes = (list(fc.hole_diameters_mm) + [None, None, None])[:3]
        doc.add(Table(
            "Таблица Б.16 — Параметры плавающего покрытия",
            [[C("Масса m_п, кг", rowspan=2), C("Диаметр D_п, мм", rowspan=2),
              C("Расстояние от днища при крайнем положении, мм", colspan=2),
              C("Диаметр отверстия, мм", colspan=3), C("Объём опор, м³", rowspan=2)],
             ["нижнем h_п", "верхнем h_п", "D1", "D2", "D3"]],
            [[_num(fc.mass_kg, 0), _num(fc.diameter_mm, 0), _num(fc.lower_position_mm, 0), DASH]
             + [_num(h, 0) for h in holes] + [C(fc.supports_volume_m3, 3)]],
            notes=["Опоры приварены к днищу и отнесены к внутренним деталям."] if fc.supports_on_bottom else [],
        ))
        gs = fc.gas_space_measurements_mm
        if gs and p.tank.type == "floating_roof":
            doc.add(Table(
                "Таблица Б.18 — Высота незаполненного пространства в плавающей крыше",
                [[C("Точка измерения высоты газового пространства, мм", rowspan=2),
                  C("Номер измерения", colspan=2)], ["1", "2"]],
                [[C("Риска измерительного люка", align="left")]
                 + [_num(gs[i] if i < len(gs) else None, 0) for i in range(2)]],
                numbering=False,
            ))

    doc.add(_signature(p))
    return doc


def _bottom_tables(b: BottomSurvey) -> List[Table]:
    n = len(b.radii[0])
    rows = []
    for m, pts in enumerate(b.radii):
        outward = pts[::-1]                     # from the wall to the centre, as measured
        z = b.z(m)[::-1]
        l = np.hypot(outward[:, 0], outward[:, 1])
        rows.append([C(m, rowspan=3), "l, мм"] + [C(v, 0) for v in l])
        rows.append(["h, мм"] + [C(v, 0) for v in z])
        rows.append(["φ, °"] + [C(b.azimuths_deg[m], 1)] + [""] * (n - 1))
    tp, pp = b.touch_mm, b.pipe_mm
    rows9 = []
    for i in range(max(len(tp), len(pp), 2)):
        t_ = tp[i] if i < len(tp) else None
        p_ = pp[i] if i < len(pp) else None
        rows9.append([
            C(i + 1),
            C(t_[2] - b.touch_z, 0) if t_ is not None else DASH,
            C(np.degrees(np.arctan2(t_[1], t_[0])) % 360, 1) if t_ is not None else DASH,
            C(np.hypot(t_[0], t_[1]), 0) if t_ is not None else DASH,
            C(p_[2] - b.touch_z, 0) if p_ is not None else DASH,
            C(np.degrees(np.arctan2(p_[1], p_[0])) % 360, 1) if p_ is not None else DASH,
        ])
    return [
        Table(
            "Таблица Б.8 — Измерение неровностей днища",
            [[C("Номер радиуса", colspan=2, rowspan=2), C("Параметры измерений в точке P_i,m", colspan=n)],
             [str(i + 1) for i in range(n)]],
            rows, unit="В миллиметрах", numbering=False,
            notes=["l — расстояние от оси резервуара, h — высота над точкой касания днища грузом рулетки, "
                   "φ — направление радиуса; точки от стенки к центру. Система координат съёмки днища "
                   "приведена к оси резервуара по точкам у стенки."],
        ),
        Table(
            "Таблица Б.9 — Параметры «мёртвой» полости",
            [[C("Номер измерения", rowspan=2), C("Точка касания днища грузом рулетки", colspan=3),
              C("ПРП (ПРУ)", colspan=2)],
             ["Высота превышения b_п, мм", "Угол φ_п, °", "Горизонтальное проложение l_п, мм",
              "Высота превышения th_мп, мм", "Угол φ_мп, °"]],
            rows9,
            notes=["Высоты — относительно среднего из измерений точки касания; углы и расстояния — от оси резервуара."],
        ),
    ]


def _radial_table(g: TankGeometry) -> Table:
    dev = g.radius_deviation
    gens = sorted(dev)
    n_belts = len(g.levels.heights)
    rows = []
    for k in range(1, n_belts + 1):
        secs = ["upper"] if k == 1 else ["lower", "upper"]
        for j, s in enumerate(secs):
            key = f"{k} {s}"
            vals = [dev[gg].get(key) for gg in gens]
            head = [C(k, rowspan=len(secs))] if j == 0 else []
            rows.append(head + ["н" if s == "lower" else "в"]
                        + [C(v, 1) if v is not None else DASH for v in vals])
    return Table(
        "Таблица Б.12 — Радиальные отклонения образующих резервуара от вертикали",
        [[C("Номер пояса", colspan=2, rowspan=2),
          C("Радиальное отклонение a_k,m н/в, мм, образующей резервуара от вертикали под номером", colspan=len(gens))],
         [str(gg) for gg in gens]],
        rows, numbering=False,
        notes=["Отклонения радиуса стенки в сечении от радиуса 1-го пояса на той же образующей, "
               "по точкам скана в пределах допуска ГОСТ; «—» — в сечении нет точек скана."],
    )


def _tilt_table(g: TankGeometry) -> Table:
    lm = np.asarray(g.tilt.chime_heights) * 1000.0
    N = len(lm)
    half = (N + 1) // 2
    rows = []
    for i in range(half):
        j = half + i
        rows.append([C(i), C(lm[i], 1)] + ([C(j), C(lm[j], 1)] if j < N else ["", ""]))
    return Table(
        "Таблица Б.13 — Степень наклона резервуара",
        [["Номер точки разбивки k от 1 до m/2", "Значение l_m, мм",
          "Номер точки разбивки k от (m/2 + 1) до m", "Значение l_m, мм"]],
        rows,
        notes=["Номера — номера образующих 0 … N−1, как в форме Б.13 (от 0). "
               "l_m — превышения утора на образующих, вычисленные по оси резервуара (наклон по скану, "
               f"η = {g.tilt.eta:.5f}), а не измеренные на уторе."],
    )


# =========================
# Act of base height, appendix V
# =========================

def base_height_act(c: Calculation) -> Optional[Document]:
    p = c.params
    ci = p.calibration
    if ci.base_height_previous_mm is None or not p.base_height_measurements_mm:
        return None
    mean = p.base_height_mm
    prev = ci.base_height_previous_mm
    delta = (mean - prev) / prev * 100
    d, m, y = _date(p)
    date = f"«{d}» {MONTHS[m - 1]} {y} г." if d else "«__» ________ 20__ г."
    doc = Document("Акт Нб")
    doc.add(
        Para("УТВЕРЖДАЮ", align="right", bold=True),
        Para(ci.approver or "Руководитель предприятия — владельца резервуара", align="right"),
        Para("АКТ", bold=True, align="center", size=13),
        Para("измерений базовой высоты резервуара", align="center"),
        Para(f"от {date}", align="center"),
        Para(f"Составлен в том, что комиссия, назначенная приказом по {ci.owner or '________'}, "
             f"провела контрольные измерения базовой высоты резервуара стального вертикального "
             f"цилиндрического ({tank_designation(p)}) № {ci.tank_number or p.tank.id}"
             + (f" при температуре окружающего воздуха {ci.air_temperature_c:g} °С." if ci.air_temperature_c is not None else ".")),
        Para("Результаты измерений представлены в таблице В.1."),
        Table(
            "Таблица В.1",
            [[C("Базовая высота резервуара", colspan=2), C("Уровень жидкости в резервуаре", rowspan=2)],
             ["Среднее арифметическое значение результатов двух измерений (H_б)_к",
              "Значение базовой высоты, установленное при калибровке резервуара (H_б)_п"]],
            [[C(mean, 0), C(prev, 0), _num(ci.liquid_level_at_act_mm, 0)]],
            unit="В миллиметрах",
        ),
        Para("Относительное изменение базовой высоты резервуара δ_б = ((H_б)_к − (H_б)_п) / (H_б)_п · 100 = "
             + f"{delta:+.3f} %.".replace(".", ",", 1)),
        Para("Вывод — " + ("требуется внеочередная калибровка резервуара (изменение больше 0,1 %)."
                           if abs(delta) > 0.1 else "внеочередная калибровка резервуара не требуется.")),
        Signature(lead="Председатель комиссии", labels=("личная подпись", "инициалы, фамилия"), values=("", "")),
        Signature(lead="Члены комиссии:", labels=("личная подпись", "инициалы, фамилия"), values=("", "")),
    )
    return doc


# =========================
# Calibration table, appendix G
# =========================

def _cm(level_mm: float):
    v = level_mm / 10.0
    return C(round(v), 0) if abs(v - round(v)) < 1e-6 else C(v, 1)


def calibration_table_doc(c: Calculation) -> Document:
    p, t, u = c.params, c.table, c.uncertainty
    ci = p.calibration
    doc = Document("Градуировочная таблица")
    doc.add(
        Para(f"Приложение к сертификату калибровки № {ci.certificate_number or '________'}"),
        Para("УТВЕРЖДАЮ", align="right", bold=True),
        Para(ci.approver or "____________________", align="right"),
        Para("«__» ________ 20__ г.", align="right"),
        Para("ГРАДУИРОВОЧНАЯ ТАБЛИЦА", bold=True, align="center", size=13),
        Para("на стальной вертикальный цилиндрический резервуар", align="center"),
        Para(f"{tank_designation(p)} № {ci.tank_number or p.tank.id}", align="center", bold=True),
        Para(f"Организация: {ci.owner or '________'}"),
        Para(f"Данные соответствуют стандартной температуре {t.reference_temperature_c} °С"),
        Para("Неопределённость вместимости указана в градуировочной таблице"),
        Para(f"Срок очередной калибровки: {ci.next_calibration or '________'}"),
        Signature(lead="Специалист по калибровке", labels=("личная подпись", "должность, инициалы, фамилия"),
                  values=("", f"{ci.specialist_position} {ci.specialist}".strip())),
        Para("М.П."),
        PageBreak(),
        Para(f"Организация: {ci.owner or '________'}"),
        Para(f"Резервуар № {ci.tank_number or p.tank.id}"),
        Para(f"Место расположения: {ci.place or '________'}"),
    )

    # G.1: level cm, capacity, standard uncertainty %, two halves side by side
    lv, V = t.levels_mm, t.volumes_m3
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(V > 0, u.u_m3 / V * 100, 0.0)
    n = len(lv)
    half = (n + 1) // 2
    rows = []
    for i in range(half):
        row = [_cm(lv[i]), C(V[i], 3), C(rel[i], 3)]
        j = half + i
        row += [_cm(lv[j]), C(V[j], 3), C(rel[j], 3)] if j < n else ["", "", ""]
        rows.append(row)
    doc.add(Table(
        "Таблица Г.1 — Посантиметровая вместимость пояса резервуара",
        [["Уровень наполнения, см", "Вместимость, м³", "Стандартная неопределённость, %"] * 2],
        rows, numbering=False,
    ))

    # G.2: capacity per 1..9 mm in each belt
    for bc in t.belts:
        k = bc.coefficient_m3_per_mm
        lo = max(bc.bottom_mm - t.touch_point_mm, t.dead_cavity_height_mm)
        hi = bc.bottom_mm + bc.height_mm - t.touch_point_mm
        rows = []
        for r in range(3):
            row = []
            for cc in range(3):
                mm = r + 1 + 3 * cc
                row += [C(mm), C(k * mm, 3)]
            rows.append(row)
        doc.add(Table(
            f"Таблица Г.2 — Средняя вместимость в пределах вместимости пояса, приходящаяся на 1 мм "
            f"высоты наполнения. Пояс {bc.number} (уровни {lo / 10:.0f}–{hi / 10:.0f} см)",
            [["Уровень наполнения, мм", "Вместимость, м³"] * 3], rows, numbering=False,
        ))

    # G.3: dead cavity (by agreement with the customer)
    ml, mv = t.dead_cavity_levels_mm, t.dead_cavity_volumes_m3
    if len(ml):
        half = (len(ml) + 1) // 2
        rows = []
        for i in range(half):
            row = [_cm(ml[i]), C(mv[i], 3)]
            j = half + i
            row += [_cm(ml[j]), C(mv[j], 3)] if j < len(ml) else ["", ""]
            rows.append(row)
        doc.add(Table(
            "Таблица Г.3 — Вместимость в пределах «мёртвой» полости резервуара",
            [["Уровень наполнения, см", "Вместимость, м³"] * 2], rows, numbering=False,
        ))

    doc.add(_signature(p, "Специалист по калибровке"))
    return doc


# =========================
# Journal, appendix L
# =========================

def journal(c: Calculation) -> Document:
    p, g, t = c.params, c.geometry, c.table
    doc = Document("Журнал")
    doc.add(Para("ЖУРНАЛ", bold=True, align="center", size=13),
            Para("обработки результатов измерений", align="center"),
            Para("Л.1 Вычисление внутренних диаметров и высот поясов", bold=True))

    by: Dict = {}
    for s in g.sections:
        if s.radius is not None and s.section in ("lower", "upper", "circ"):
            by.setdefault((s.belt, s.section), []).append((s.h, s.radius))
    rows = []
    order = {"circ": 0, "lower": 1, "upper": 2}
    for i, bc in enumerate(t.belts):
        secs = sorted({sec for (bb, sec) in by if bb == bc.number}, key=order.get)
        if not secs:
            secs = [None]
        for j, sec in enumerate(secs):
            vals = by.get((bc.number, sec), [])
            h = np.mean([v[0] for v in vals]) * 1000 if vals else None
            dn = 2 * np.mean([v[1] for v in vals]) * 1000 if vals else None
            head = [C(bc.number, rowspan=len(secs))] if j == 0 else []
            tail = ([C(bc.diameter_mm, 0, rowspan=len(secs)), C(bc.height_mm, 0, rowspan=len(secs)),
                     C(bc.thickness_mm, 1, rowspan=len(secs))] if j == 0 else [])
            rows.append(head + [_num(h, 0), DASH, _num(dn, 0)] + tail)
    doc.add(Table(
        "Таблица Л.1 — Вычисление внутренних диаметров и длин поясов",
        [[C("№ пояса", rowspan=2), C("Координата отсчёта", rowspan=2), C("Диаметры поясов", colspan=2),
          C("Внутренний диаметр пояса D_j", rowspan=2), C("Высота пояса H_j", rowspan=2),
          C("Толщина пояса δ_j", rowspan=2)],
         ["внутренние D_i^k", "наружные (D^k)_н"]],
        rows, unit="В миллиметрах",
        notes=["Графа 2 — высота сечения над днищем; графа 4 — удвоенный средний радиус стенки "
               "в сечении по образующим; графа 5 — внутренний диаметр, недеформированный (Д.16, Д.22)."],
    ))

    doc.add(Para("Л.2 Вычисление параметров резервуара", bold=True))
    rows = [
        ["Степень наклона η", C(t.eta, 5), "Д.31"],
        ["Угол направления наклона резервуара φ, град", C(g.tilt.phi, 1), "Д.34"],
        ["Базовая высота H_б, мм", _num(p.base_height_mm, 0), "—"],
        ["Высота исходного уровня H_и, мм", C(t.dead_cavity_height_mm, 0), "Д.36"],
    ]
    if c.bottom is not None and t.unevenness_height_mm is not None:
        rows.append(["Объём неровностей днища ΔV_нд, м³",
                     C(float(c.bottom.volume(t.unevenness_height_mm)), 3), "Д.43"])
        rows.append(["Высота неровностей днища h_нд, мм", C(t.unevenness_height_mm, 0), "Д.37"])
    rows += [
        ["Высота «мёртвой» полости h_мп, мм", C(t.dead_cavity_height_mm, 0), "Д.36"],
        ["Вместимость «мёртвой» полости V_мп, м³", C(t.dead_cavity_volume_m3, 3), "Д.43"],
    ]
    if t.float_level_mm is not None:
        rows.append(["Объём жидкости от исходного уровня, соответствующего всплытию плавающего покрытия V_всп, м³",
                     C(t.volume_at(t.float_level_mm) - t.dead_cavity_volume_m3, 3), "Д.48"])
        fc = p.floating_cover
        rows.append(["Уровень жидкости, соответствующий расстоянию от днища резервуара до нижней части "
                     "плавающего покрытия H_п, мм", C(fc.lower_position_mm - t.touch_point_mm, 0), "Д.46"])
    doc.add(Table(
        "Таблица Л.2 — Вычисление параметров резервуара",
        [["Наименование параметра", "Вычисление (значение) параметра", "№ формулы"]],
        [[C(r[0], align="left")] + r[1:] for r in rows], numbering=False,
    ))
    doc.add(_signature(p, "Вычисление провёл"), Para("«__» ________ 20__ г."))
    return doc


def all_documents(c: Calculation) -> Dict[str, Document]:
    out = {
        "протокол": protocol(c),
        "градуировочная_таблица": calibration_table_doc(c),
        "журнал": journal(c),
    }
    act = base_height_act(c)
    if act is not None:
        out["акт_базовой_высоты"] = act
    return out
