"""
Математическая модель ВЫВЕДЕНИЯ «Зонда-5» (KSP-аналог).
Реализует уравнения из «Физико-математическая_модель2_исправленная.docx», раздел 5.3:

    dvx/dt = [ T·cosα − F_сопр·vx/|v| ] / m(t)  − μ·x / r³
    dvy/dt = [ T·sinα − F_сопр·vy/|v| ] / m(t)  − μ·y / r³
    dx/dt  = vx,   dy/dt = vy

    T        = I_уд(h) · ṁ · g0                 (тяга)
    F_сопр   = ½ · ρ(h) · |v| ² · (Cd·S)        (сопротивление)
    I_уд(h)  = I_вак + (I_у.м. − I_вак) · p(h)/p_ref
    p(h)     = P0_FIT · exp(−h/H),   ρ(h) = RHO0 · exp(−h/H)
    α        = ψ − θ,   θ = atan2(x, y)          (угол тяги от оси Ox)

Система координат: центр планеты в (0; 0), старт в точке (0; R + h0), ось Ox направлена на восток.

Все числа в блоке ПАРАМЕТРЫ получены из телеметрии KSP (Zond5_data) или из kRPC-скрипта
Zond5.py; у каждого указано, откуда оно взято.
"""
import math
import numpy as np
import pandas as pd

# =====================================================================
# ПАРАМЕТРЫ
# =====================================================================
R = 600_000.0                 # радиус Кербина, м (стандарт KSP)
MU = 3.5316e12                # гравитационный параметр Кербина, м³/с²
                              # (проверено по телеметрии: vis-viva на орбите даёт 3.53159e12)
G0 = 9.80665                  # g0 для перевода Isp в расход (по телеметрии T/(Isp·ṁ) = 9.805–9.806)
OMEGA = 2 * math.pi / 21549.425   # угловая скорость вращения Кербина, рад/с (период из Zond5.py)
H0 = 86.44                    # высота площадки старта над уровнем моря, м (первая строка телеметрии)

# --- атмосфера (по телеметрии, фаза выведения) ---
H_SCALE = 5502.0              # масштаб высоты, м (подгонка ln p от h на 0–45 км)
P0_FIT = 104_595.0            # давление, подставляемое в экспоненту при h=0, Па (та же подгонка)
P_REF = 101_325.0             # давление на уровне моря, относительно которого заданы I_у.м. и I_вак
RHO0 = 1.379                  # плотность при h=0 в экспоненте, кг/м³ (подгонка на 0–30 км)
CDS = 41.3                   # Cd·S, м²: эффективное значение, сохраняющее ИМПУЛЬС силы сопротивления KSP за 0–200 с
                              # (∫drag dt / ∫q dt). Поточечно Cd·S в KSP меняется: ≈19–21 м² при M<1 и M>2, ≈55 м² при M≈1,4

# --- участки работы двигателей (из телеметрии) ---
# t_on/t_off – время включения/выключения, с;  mdot – расход топлива, кг/с;
# isp_vac / isp_sl – удельный импульс в вакууме / у земли, с;  mode – как задаётся направление тяги:
#   "program"  – по программе тангажа ψ(h) из Zond5.py,  "prograde" – по вектору скорости (SAS prograde)
PHASES = [
    dict(name="1 (старт)",      t_on=0.22,   t_off=42.7,  mdot=1942.32, isp_vac=315.2, isp_sl=295.2, mode="program"),
    dict(name="2",              t_on=44.9,   t_off=122.5, mdot=411.07,  isp_vac=320.0, isp_sl=249.3, mode="program"),
    dict(name="3",              t_on=124.86, t_off=139.2, mdot=493.4,   isp_vac=310.0, isp_sl=310.0, mode="program"),
    dict(name="4 (дожиг)",      t_on=277.63, t_off=1e9,   mdot=43.78,   isp_vac=310.0, isp_sl=310.0, mode="prograde"),
]
M0 = 214_836.0                # масса в момент включения двигателей, кг
# мгновенные сбросы массы (разделения), кг: (время, масса)
MASS_EVENTS = [(42.86, 485.0), (43.54, 41_110.0), (123.74, 14_086.0), (128.20, 602.0)]

T_RELEASE = 1.12              # момент схода со стартовых опор, с (первая строка телеметрии со статусом не «pre_launch»).
                              # Время в PHASES и MASS_EVENTS отсчитано от ПЕРВОЙ строки телеметрии: двигатели включились на 0,22 с,
                              # но ракету до 1,12 с держали стартовые фермы. Графики и телеметрия отсчитываются от схода с опор.

PERIAPSIS_GOAL = 85_000.0     # цель выведения из Zond5.py: перицентр ≥ 85 км


# =====================================================================
# ФУНКЦИИ МОДЕЛИ
# =====================================================================
def mass(t):
    """m(t) = M0 − Σ ṁ·(время работы) − Σ сброшенные массы (раздел 4.1 модели)."""
    m = M0
    for ph in PHASES:
        burn = max(0.0, min(t, ph["t_off"]) - ph["t_on"])
        m -= ph["mdot"] * burn
    for te, dm in MASS_EVENTS:
        if t >= te:
            m -= dm
    return m

def active_phase(t):
    for ph in PHASES:
        if ph["t_on"] <= t < ph["t_off"]:
            return ph
    return None

def pressure(h):
    return P0_FIT * math.exp(-h / H_SCALE)

def density(h):
    return RHO0 * math.exp(-h / H_SCALE)

def isp(ph, h):
    """I_уд(h) = I_вак + (I_у.м. − I_вак) · p/p_ref  (раздел 4.2)."""
    return ph["isp_vac"] + (ph["isp_sl"] - ph["isp_vac"]) * pressure(h) / P_REF

def pitch_program(h):
    """Тангаж ψ(h), градусы – ровно как в Zond5.py."""
    if h <= 2000.0:
        return 90.0
    if h < 48_000.0:
        return max(5.0, 90.0 - 85.0 * ((h - 2000.0) / 46_000.0) ** 0.75)
    return 0.0

def rhs(t, s, rotation):
    """Правая часть системы ДУ: s = [x, y, vx, vy]."""
    x, y, vx, vy = s
    r = math.hypot(x, y)
    h = r - R
    m = mass(t)

    # скорость относительно воздуха (при вращении планеты воздух движется вместе с ней)
    if rotation:
        wx, wy = vx - OMEGA * y, vy + OMEGA * x      # воздух: (ω·y, −ω·x), вращение «по часовой» (на восток)
    else:
        wx, wy = vx, vy
    w = math.hypot(wx, wy)

    # сопротивление: F = ½ ρ |w|² Cd·S, направлено против скорости относительно воздуха
    drag = 0.5 * density(h) * w * CDS
    ax = -drag * wx / m
    ay = -drag * wy / m

    # тяга
    ph = active_phase(t)
    if ph is not None:
        T = isp(ph, h) * ph["mdot"] * G0
        if ph["mode"] == "program":
            theta = math.atan2(x, y)                 # полярный угол от оси Oy
            alpha = math.radians(pitch_program(h)) - theta   # α = ψ − θ
            ax += T * math.cos(alpha) / m
            ay += T * math.sin(alpha) / m
        else:                                        # по вектору (инерциальной) скорости
            v = math.hypot(vx, vy)
            ax += T * vx / v / m
            ay += T * vy / v / m

    # гравитация: −μ·r⃗/r³
    ax += -MU * x / r**3
    ay += -MU * y / r**3
    return np.array([vx, vy, ax, ay])

def periapsis_altitude(x, y, vx, vy):
    """Высота перицентра по (r, v): энергия и момент импульса (задача двух тел)."""
    r = math.hypot(x, y)
    v2 = vx * vx + vy * vy
    inv_a = 2.0 / r - v2 / MU
    if inv_a <= 0:
        return float("inf")                          # не эллипс
    a = 1.0 / inv_a
    hmom = x * vy - y * vx
    e = math.sqrt(max(0.0, 1.0 - hmom * hmom / (MU * a)))
    return a * (1.0 - e) - R

def simulate(rotation=False, t_end=420.0, dt=0.05):
    """Интегрирование методом Рунге–Кутты 4-го порядка с шагом dt до выполнения цели
    (перицентр ≥ 85 км) или до t_end (с от схода с опор). Возвращает таблицу результатов; столбец t – время от схода с опор,
    как в телеметрии (ascent_part). Внутри расчёта часы t идут как в PHASES (от первой строки телеметрии)."""
    r0 = R + H0
    v0 = OMEGA * r0 if rotation else 0.0             # скорость вращения площадки (на восток, +x)
    s = np.array([0.0, r0, v0, 0.0])
    t = T_RELEASE                                    # до схода с опор ракета неподвижна, расчёт начинается с T_RELEASE
    rows = []
    while t - T_RELEASE <= t_end:
        tau = t - T_RELEASE                          # время от схода с опор
        x, y, vx, vy = s
        h = math.hypot(x, y) - R
        w = math.hypot(vx - OMEGA * y, vy + OMEGA * x) if rotation else math.hypot(vx, vy)
        theta = math.atan2(x, y)
        rows.append((tau, x, y, vx, vy, h, math.hypot(vx, vy), w, mass(t),
                     (theta - (OMEGA * tau if rotation else 0.0)) * R))   # дальность вдоль поверхности
        if periapsis_altitude(x, y, vx, vy) >= PERIAPSIS_GOAL and tau > 300:
            break
        k1 = rhs(t, s, rotation)
        k2 = rhs(t + dt / 2, s + dt / 2 * k1, rotation)
        k3 = rhs(t + dt / 2, s + dt / 2 * k2, rotation)
        k4 = rhs(t + dt, s + dt * k3, rotation)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += dt
    return pd.DataFrame(rows, columns=["t", "x", "y", "vx", "vy", "h", "v_inertial", "v_air", "mass", "downrange"])

if __name__ == "__main__":
    for rot in (False, True):
        d = simulate(rotation=rot)
        e = d.iloc[-1]
        print(f"вращение планеты: {'да' if rot else 'нет'} | t={e.t:.1f} с, h={e.h/1e3:.1f} км, "
              f"v={e.v_inertial:.0f} м/с, m={e.mass:.0f} кг, "
              f"перицентр={periapsis_altitude(e.x, e.y, e.vx, e.vy)/1e3:.1f} км")
