"""
Tank parameters that are entered by hand: what a scan cannot give.

One JSON file per tank and calibration. Lengths are in millimetres,
volumes in cubic metres, mass in kilograms, density in kg/m3,
temperature in degrees Celsius (units of the GOST protocols).

``check`` applies the rules of GOST R 8.996-2020 and GOST 8.570-2000 to
the values: repeated measurements within tolerance, fields required by
the tank type, defaults the standards allow. The structure is described
in docs/params.md.

Author: tank-calibration project
"""

from dataclasses import asdict, dataclass, field, fields, is_dataclass
import json
from pathlib import Path
from typing import List, Optional, Union, get_args, get_origin, get_type_hints

# =========================
# Vocabularies
# =========================

TANK_TYPES = ("fixed_roof", "pontoon", "floating_roof")
STANDARDS = ("8.996", "8.570")
THICKNESS_SOURCES = ("passport", "previous_table", "measured")
DEAD_CAVITY_SOURCES = ("previous_table", "bottom_survey", "volumetric")

DEFAULT_PAINT_MM = 0.3      # GOST R 8.996 13.6.7.2
DEFAULT_COATING_MM = 0.3    # GOST R 8.996 13.6.7.2


# =========================
# Structure
# =========================

@dataclass
class TankInfo:
    id: str = ""
    site: str = ""
    type: str = "fixed_roof"            # fixed_roof | pontoon | floating_roof
    nominal_capacity_m3: Optional[float] = None
    standard: str = "8.996"             # 8.996 (calibration) | 8.570 (verification)
    reference_temperature_c: int = 20   # 15 or 20, agreed with the customer
    survey: str = ""                    # survey file the scan values come from
    date: str = ""


@dataclass
class TapeCircumference:
    """Belt 1 circumference by tape (optional, the scan gives it too)."""
    measurements_mm: List[float] = field(default_factory=list)
    detour_corrections_mm: List[float] = field(default_factory=list)
    height_mm: Optional[float] = None


@dataclass
class Belt:
    """
    One belt from the bottom. Thickness sources: passport, previous_table
    or measured (then ``thickness_measurements_mm`` holds the readings).
    overlap_sign is S_i of GOST 8.570 (G.12): +1 or -1 by the overlap scheme.
    """
    number: int = 1
    thickness_mm: Optional[float] = None
    thickness_source: str = "passport"
    thickness_measurements_mm: List[float] = field(default_factory=list)
    paint_mm: float = DEFAULT_PAINT_MM
    coating_mm: float = DEFAULT_COATING_MM
    overlap_mm: float = 0.0
    overlap_sign: int = 1
    stiffening_ring: bool = False
    height_scan_mm: Optional[float] = None   # filled from the scan, for reference

    @property
    def thickness(self) -> Optional[float]:
        """Wall thickness to use: mean of readings when measured."""
        m = self.thickness_measurements_mm
        if self.thickness_source == "measured" and m:
            return sum(m) / len(m)
        return self.thickness_mm


@dataclass
class Dose:
    """One dose of the volumetric method (GOST 8.570 9.2)."""
    level_mm: float = 0.0
    volume_m3: float = 0.0
    temperature_c: Optional[float] = None


@dataclass
class DeadCavity:
    source: str = "previous_table"      # previous_table | bottom_survey | volumetric
    height_mm: Optional[float] = None
    height_measurements_mm: List[float] = field(default_factory=list)
    volume_m3: Optional[float] = None
    pipe_angle_deg: Optional[float] = None
    bottom_survey: str = ""             # file of the bottom levelling
    doses: List[Dose] = field(default_factory=list)

    @property
    def height(self) -> Optional[float]:
        m = self.height_measurements_mm
        return sum(m) / len(m) if m else self.height_mm


@dataclass
class InternalDetail:
    name: str = ""
    volume_m3: float = 0.0
    h_from_mm: float = 0.0
    h_to_mm: float = 0.0


@dataclass
class FloatingCover:
    """Pontoon or floating roof (GOST R 8.996 15.3, 15.4; GOST 8.570 9.1.11)."""
    mass_kg: Optional[float] = None
    diameter_mm: Optional[float] = None
    hole_diameters_mm: List[float] = field(default_factory=list)
    lower_position_mm: Optional[float] = None
    supports_volume_m3: float = 0.0
    supports_on_bottom: bool = False
    gas_space_measurements_mm: List[float] = field(default_factory=list)


@dataclass
class Liquid:
    """Liquid in the tank during calibration, and the stored product."""
    level_mm: Optional[float] = None
    density_kg_m3: Optional[float] = None
    temperature_c: Optional[float] = None
    stored_density_kg_m3: Optional[float] = None


@dataclass
class CalibrationInfo:
    """Data for the documents (GOST R 8.996 appendices B, V, G, L)."""
    document_code: str = ""
    registration_number: str = ""
    kind: str = "periodic"              # primary | periodic | extraordinary
    organization: str = ""              # who calibrates
    owner: str = ""                     # tank owner
    place: str = ""
    instruments: List[str] = field(default_factory=list)   # working standards and aids
    tank_number: str = ""               # owner's tank number, if not tank.id
    air_temperature_c: Optional[float] = None
    wall_temperature_max_c: Optional[float] = None
    wall_temperature_min_c: Optional[float] = None
    gas_mg_m3: Optional[float] = None
    prism_height_mm: Optional[float] = None
    wind_m_s: Optional[float] = None
    humidity_pct: Optional[float] = None
    wall_material: str = "сталь"
    base_height_point: str = "Риска измерительного люка"
    base_height_previous_mm: Optional[float] = None   # H_b set at the previous calibration (act B)
    liquid_level_at_act_mm: Optional[float] = None
    certificate_number: str = ""
    next_calibration: str = ""
    approver: str = ""                  # "УТВЕРЖДАЮ": position and name
    specialist: str = ""                # position, initials, surname
    specialist_position: str = ""


@dataclass
class Accuracy:
    """
    Accuracy of instruments and inputs (GOST R 8.996 table I.1). The
    defaults are the values the standard prescribes or typical ones for a
    3" total station; check the distance and angle figures against the
    type description of the instrument actually used.
    """
    distance_U_mm: float = 2.0          # U(l), constant part
    distance_U_ppm: float = 2.0         # U(l), part proportional to distance
    angle_U_arcsec: float = 3.0         # U(theta)
    vertical_axis_arcsec: float = 2.0   # e(theta_0)
    sight_distance_m: float = 30.0      # typical distance from station to wall
    display_mm: float = 1.0             # e2, reading the display
    tape_class: int = 2                 # tape accuracy class, GOST 7502
    tape_length_m: float = 50.0         # for the number of layings S
    tape_division_mm: float = 1.0       # e
    thickness_U_mm: float = 0.2         # U(delta) of the wall
    paint_U_mm: float = 0.1             # U(delta) of paint and of coating each
    density_U_kg_m3: float = 1.0        # U(rho)
    wall_temperature_e_c: float = 5.0   # e(t)
    wall_temperature_spread_c: float = 0.0  # t_max - t_min over the wall at calibration
    alpha_e: float = 2e-6               # e(alpha)
    modulus_e_pa: float = 5e9           # e(E); printed as 5*10^-9 N/m2, see docs/uncertainty.md
    detail_U_m3: float = 0.025          # per internal detail
    coverage_k: float = 2.0


@dataclass
class TankParams:
    tank: TankInfo = field(default_factory=TankInfo)
    base_height_measurements_mm: List[float] = field(default_factory=list)
    # b_л: height of the point where the dip weight touches the bottom,
    # above the lowest point of the wall (table levels count from it)
    touch_point_height_mm: Optional[float] = None
    circumference_tape: TapeCircumference = field(default_factory=TapeCircumference)
    belts: List[Belt] = field(default_factory=list)
    wall_temperature_c: Optional[float] = None
    liquid: Liquid = field(default_factory=Liquid)
    dead_cavity: DeadCavity = field(default_factory=DeadCavity)
    internal_details: List[InternalDetail] = field(default_factory=list)
    floating_cover: Optional[FloatingCover] = None
    accuracy: Accuracy = field(default_factory=Accuracy)
    calibration: CalibrationInfo = field(default_factory=CalibrationInfo)
    notes: str = ""

    # ---- derived values ----

    @property
    def base_height_mm(self) -> Optional[float]:
        m = self.base_height_measurements_mm
        return sum(m) / len(m) if m else None

    @property
    def tape_circumference_mm(self) -> Optional[float]:
        """Mean tape reading minus detour corrections (GOST 8.570 G.1)."""
        c = self.circumference_tape
        if not c.measurements_mm:
            return None
        mean = sum(c.measurements_mm) / len(c.measurements_mm)
        return mean - sum(c.detour_corrections_mm)


# =========================
# JSON
# =========================

def _build(cls, data):
    """Create a dataclass (nested) from plain JSON data."""
    if data is None:
        return None
    hints = get_type_hints(cls)
    kwargs = {}
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"{cls.__name__}: неизвестные поля {sorted(unknown)}")
    for name, value in data.items():
        tp = hints[name]
        if get_origin(tp) is Union:  # Optional[X]
            tp = next(a for a in get_args(tp) if a is not type(None))
        if is_dataclass(tp):
            value = _build(tp, value)
        elif get_origin(tp) in (list, List) and value is not None:
            (item,) = get_args(tp)
            if is_dataclass(item):
                value = [_build(item, v) for v in value]
        kwargs[name] = value
    return cls(**kwargs)


def load(path: Union[str, Path]) -> TankParams:
    with open(path, encoding="utf-8") as f:
        return _build(TankParams, json.load(f))


def dumps(params: TankParams) -> str:
    return json.dumps(asdict(params), ensure_ascii=False, indent=2)


def save(params: TankParams, path: Union[str, Path]) -> None:
    Path(path).write_text(dumps(params) + "\n", encoding="utf-8")


# =========================
# Checks
# =========================

@dataclass
class CheckResult:
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _spread(values) -> float:
    return max(values) - min(values) if values else 0.0


def check(p: TankParams) -> CheckResult:
    """Check the values against GOST R 8.996-2020 / GOST 8.570-2000."""
    r = CheckResult()
    e, w = r.errors.append, r.warnings.append
    t = p.tank

    if t.type not in TANK_TYPES:
        e(f"tank.type: '{t.type}', допустимо {', '.join(TANK_TYPES)}")
    if t.standard not in STANDARDS:
        e(f"tank.standard: '{t.standard}', допустимо {', '.join(STANDARDS)}")
    if t.reference_temperature_c not in (15, 20):
        e("tank.reference_temperature_c: таблица приводится к 15 или 20 °С (ГОСТ Р 8.996, 16.2.2)")
    if not t.nominal_capacity_m3:
        w("tank.nominal_capacity_m3 не задана: число образующих будет взято по оценке объёма из скана")

    # base height: twice, within 2 mm (8.996 11.2 / 13.2; 8.570 9.1.10.1)
    bh = p.base_height_measurements_mm
    if not bh:
        w("базовая высота не измерена: для отладки будет принята высота резервуара, "
          "результат не соответствует ГОСТ")
    elif len(bh) < 2:
        e("базовую высоту измеряют не менее двух раз")
    elif _spread(bh) > 2.0:
        e(f"базовая высота: расхождение {_spread(bh):.1f} мм больше 2 мм")

    if p.touch_point_height_mm is None and p.dead_cavity.source != "bottom_survey":
        w("не задана высота точки касания днища грузом рулетки (b_л): уровни таблицы "
          "будут отсчитываться от низа стенки")

    # tape circumference: twice, within 0.01 % (8.996 13.3.13)
    c = p.circumference_tape
    if c.measurements_mm:
        if len(c.measurements_mm) < 2:
            e("длину окружности рулеткой измеряют не менее двух раз")
        else:
            m = c.measurements_mm
            rel = _spread(m) / (sum(m) / len(m)) * 100
            if rel > 0.01:
                e(f"длина окружности: расхождение {rel:.4f} % больше 0,01 %")
    elif c.detour_corrections_mm:
        w("поправки на обход заданы без длины окружности рулеткой: они не применяются")

    # belts
    if not p.belts:
        e("не заданы пояса")
    for i, b in enumerate(p.belts, 1):
        tag = f"пояс {b.number}"
        if b.number != i:
            e(f"{tag}: пояса нумеруются снизу подряд, ожидался {i}")
        if b.thickness_source not in THICKNESS_SOURCES:
            e(f"{tag}: источник толщины '{b.thickness_source}', допустимо {', '.join(THICKNESS_SOURCES)}")
        if b.thickness_source == "measured":
            m = b.thickness_measurements_mm
            if len(m) < 2:
                e(f"{tag}: толщину измеряют не менее двух раз (ГОСТ Р 8.996, 13.6.7.1)")
            elif _spread(m) > 0.2:
                e(f"{tag}: расхождение толщин {_spread(m):.2f} мм больше 0,2 мм")
        if b.thickness is None:
            e(f"{tag}: не задана толщина стенки")
        elif not 2.0 <= b.thickness <= 40.0:
            w(f"{tag}: толщина {b.thickness} мм выглядит неправдоподобно")
        if b.overlap_sign not in (1, -1):
            e(f"{tag}: overlap_sign должен быть +1 или -1")

    # liquid during calibration (hydrostatic correction from 3000 mm, 8.570 G.1.3)
    lq = p.liquid
    if lq.level_mm and lq.level_mm >= 3000 and not lq.density_kg_m3:
        e("уровень жидкости при калибровке от 3000 мм: нужна её плотность для поправки на гидростатику")
    if not lq.stored_density_kg_m3:
        w("не задана плотность хранимой жидкости: поправка на гидростатику в таблице будет без неё невозможна")
    if p.wall_temperature_c is None:
        w("не задана температура стенки: приведение к стандартной температуре будет без неё невозможно")

    # dead cavity
    d = p.dead_cavity
    if d.source not in DEAD_CAVITY_SOURCES:
        e(f"мёртвая полость: источник '{d.source}', допустимо {', '.join(DEAD_CAVITY_SOURCES)}")
    if len(d.height_measurements_mm) >= 2 and _spread(d.height_measurements_mm) > 1.0:
        e("высота мёртвой полости: расхождение двух измерений больше 1 мм (ГОСТ Р 8.996, 11.5.2)")
    if d.source == "previous_table" and (d.height is None or d.volume_m3 is None):
        e("мёртвая полость из предыдущей ГТ: нужны её высота и вместимость")
    if d.source == "bottom_survey" and not d.bottom_survey:
        e("мёртвая полость по съёмке днища: не указан файл съёмки")
    elif d.source == "bottom_survey" and not Path(d.bottom_survey).exists():
        w(f"файл съёмки днища {d.bottom_survey} не найден (путь от корня репозитория)")
    if d.source == "volumetric":
        if len(d.doses) < 2:
            e("мёртвая полость объёмным методом: нужна таблица доз (уровень, объём)")
        lv = [x.level_mm for x in d.doses]
        if any(b <= a for a, b in zip(lv, lv[1:])):
            e("таблица доз: уровни должны возрастать")
        if lv and lv[0] > 0:
            w(f"таблица доз начинается с {lv[0]:.0f} мм: ниже первой дозы таблица не строится")

    # floating cover by tank type
    fc = p.floating_cover
    if t.type in ("pontoon", "floating_roof"):
        if fc is None:
            e(f"тип '{t.type}': нужны параметры плавающего покрытия (floating_cover)")
        else:
            for name in ("mass_kg", "diameter_mm", "lower_position_mm"):
                if getattr(fc, name) is None:
                    e(f"плавающее покрытие: не задано {name}")
            g = fc.gas_space_measurements_mm
            if len(g) < 2:
                e("высоту газового пространства измеряют не менее двух раз (ГОСТ 8.570, 9.1.13)")
            elif len(g) >= 2 and _spread(g) > 1.0:
                e("высота газового пространства: расхождение больше 1 мм")
    elif fc is not None:
        w("у резервуара со стационарной крышей заданы параметры плавающего покрытия: они не используются")

    for det in p.internal_details:
        if det.h_to_mm < det.h_from_mm:
            e(f"деталь '{det.name}': верх ниже низа")

    return r


# =========================
# Template from the scan
# =========================

def template(geometry=None, tank_id: str = "", survey: str = "") -> TankParams:
    """
    A parameter file to fill in. With a ``TankGeometry`` the belts are
    created from the scan (count and heights for reference).
    """
    p = TankParams(tank=TankInfo(id=tank_id, survey=survey))
    if geometry is not None:
        heights = list(geometry.levels.heights)
        p.belts = [
            Belt(number=i, height_scan_mm=round(h * 1000.0))
            for i, h in enumerate(heights, 1)
        ]
    return p
