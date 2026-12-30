# Copied from the SignedTools service by dev/sync_core.py: do not edit here.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Science and engineering formulas in exact decimal arithmetic: Ohm's law and power, resistor
colour codes, resistor/capacitor networks, voltage dividers, RC time constants, LED resistors,
AWG wire sizes, kinematics, the ideal gas law, wavelength/frequency/photon energy, heat, and
chemistry (molar mass from a formula, dilution, pH). Constants are the exact SI 2019 values
where they exist; atomic weights are IUPAC 2021 standard (abridged) values."""

from __future__ import annotations

import re
from decimal import Decimal, localcontext
from typing import Annotated, Literal

from pydantic import Field

from signedtools._core.errors import ToolError
from signedtools._core.registry import tool
from signedtools._core.tools._finance import _ctx, _finite, _s

Opt = Annotated[Decimal | None, Field(description="Leave out the one to solve for")]

C_LIGHT = Decimal(299792458)                 # m/s, exact
H_PLANCK = Decimal("6.62607015E-34")         # J s, exact
E_CHARGE = Decimal("1.602176634E-19")        # C, exact
K_BOLTZ = Decimal("1.380649E-23")            # J/K, exact
N_A = Decimal("6.02214076E23")               # 1/mol, exact
R_GAS = K_BOLTZ * N_A                        # J/(mol K), exact product
G0 = Decimal("9.80665")                      # standard gravity, exact


def _solve_one(given: dict[str, Decimal | None]) -> str:
    missing = [k for k, v in given.items() if v is None]
    if len(missing) != 1:
        raise ToolError("invalid_input", "give all values but exactly one (the unknown); "
                        f"missing now: {missing or 'none'}")
    _finite(*(v for v in given.values() if v is not None))
    return missing[0]


@tool("science.ohms_law")
def ohms_law(
    voltage: Annotated[Decimal | None, Field(description="Volts")] = None,
    current: Annotated[Decimal | None, Field(description="Amperes")] = None,
    resistance: Annotated[Decimal | None, Field(description="Ohms")] = None,
    power: Annotated[Decimal | None, Field(description="Watts")] = None,
) -> dict:
    """Ohm's law and electrical power: give any two of voltage, current, resistance and power
    and get the other two (V = IR, P = VI = I²R = V²/R)."""
    vals = {"voltage": voltage, "current": current, "resistance": resistance, "power": power}
    known = {k: v for k, v in vals.items() if v is not None}
    if len(known) != 2:
        raise ToolError("invalid_input", "give exactly two of voltage, current, resistance, "
                        "power")
    _finite(*known.values())
    v, i, r, p = voltage, current, resistance, power
    with localcontext(_ctx()):
        try:
            if v is not None and i is not None:
                r, p = (v / i if i else None), v * i
            elif v is not None and r is not None:
                i = v / r
                p = v * i
            elif v is not None and p is not None:
                i = p / v
                r = v / i if i else None
            elif i is not None and r is not None:
                v, p = i * r, i * i * r
            elif i is not None and p is not None:
                v = p / i
                r = v / i
            else:
                if p / r < 0:
                    raise ToolError("no_solution", "power and resistance must share a sign")
                i = (p / r).sqrt()
                v = i * r
        except ZeroDivisionError:
            raise ToolError("invalid_input", "a zero value makes this undefined") from None
    out = {"voltage": v, "current": i, "resistance": r, "power": p}
    return {k: None if x is None else _s(x) for k, x in out.items()}


_BANDS = ["black", "brown", "red", "orange", "yellow", "green", "blue", "violet", "grey",
          "white"]
_MULT = {**{c: Decimal(10) ** i for i, c in enumerate(_BANDS)},
         "gold": Decimal("0.1"), "silver": Decimal("0.01")}
_TOL = {"brown": "±1%", "red": "±2%", "green": "±0.5%", "blue": "±0.25%", "violet": "±0.1%",
        "grey": "±0.05%", "gold": "±5%", "silver": "±10%", "none": "±20%"}
_TEMPCO = {"black": "250 ppm/K", "brown": "100 ppm/K", "red": "50 ppm/K",
           "orange": "15 ppm/K", "yellow": "25 ppm/K", "green": "20 ppm/K",
           "blue": "10 ppm/K", "violet": "5 ppm/K", "grey": "1 ppm/K"}


def _ohms_text(r: Decimal) -> str:
    for unit, f in (("GΩ", Decimal(10) ** 9), ("MΩ", Decimal(10) ** 6), ("kΩ", Decimal(1000))):
        if r >= f:
            return f"{(r / f).normalize():f} {unit}"
    return f"{r.normalize():f} Ω"


@tool("science.resistor_color_code")
def resistor_color_code(
    bands: Annotated[list[str] | None, Field(min_length=3, max_length=6, description="Band "
                                             "colours in order, e.g. ['yellow','violet','red',"
                                             "'gold']")] = None,
    ohms: Annotated[Decimal | None, Field(description="Or: a resistance to encode")] = None,
    tolerance: Annotated[Literal["±1%", "±2%", "±5%", "±10%"], Field()] = "±5%",
) -> dict:
    """Decode resistor colour bands (3, 4, 5 or 6 bands, IEC 60062) to ohms and tolerance, or
    encode a resistance as 4-band and 5-band colours."""
    if (bands is None) == (ohms is None):
        raise ToolError("invalid_input", "give bands or ohms")
    if bands is not None:
        b = [x.strip().lower().replace("gray", "grey") for x in bands]
        n = len(b)
        digits_n = 2 if n in (3, 4) else 3
        try:
            digits = [_BANDS.index(c) for c in b[:digits_n]]
            mult = _MULT[b[digits_n]]
        except (ValueError, KeyError):
            raise ToolError("invalid_input", f"unknown or misplaced colour in {bands}") from None
        tol = "±20%" if n == 3 else _TOL.get(b[digits_n + 1])
        if tol is None:
            raise ToolError("invalid_input", f"{b[digits_n + 1]!r} is not a tolerance colour")
        value = Decimal(int("".join(map(str, digits)))) * mult
        out = {"ohms": f"{value.normalize():f}", "text": _ohms_text(value), "tolerance": tol}
        if n == 6:
            out["temperature_coefficient"] = _TEMPCO.get(b[5])
        return out
    _finite(ohms)
    if ohms <= 0:
        raise ToolError("invalid_input", "ohms must be positive")
    tol_colour = {v: k for k, v in _TOL.items()}[tolerance]
    res = {}
    for digits_n, key in ((2, "four_band"), (3, "five_band")):
        exp = ohms.adjusted() - (digits_n - 1)
        sig = ohms.scaleb(-exp)
        if sig != sig.to_integral_value() or Decimal(10) ** exp not in _MULT.values():
            res[key] = None
            continue
        ds = str(int(sig)).zfill(digits_n)
        mult_colour = next(c for c, m in _MULT.items() if m == Decimal(10) ** exp)
        res[key] = [_BANDS[int(d)] for d in ds] + [mult_colour, tol_colour]
    if res["four_band"] is None and res["five_band"] is None:
        raise ToolError("no_solution", "needs at most 3 significant digits and a multiplier "
                        "from 0.01 to 1e9")
    return {"text": _ohms_text(ohms), **res}


@tool("science.combine_components")
def combine_components(
    values: Annotated[list[Decimal], Field(min_length=1, max_length=1000)],
    component: Annotated[Literal["resistor", "capacitor", "inductor"], Field()] = "resistor",
    arrangement: Annotated[Literal["series", "parallel"], Field()] = "series",
) -> dict:
    """Equivalent value of resistors, capacitors or inductors in series or parallel (capacitors
    add in parallel and combine reciprocally in series)."""
    _finite(*values)
    if any(v <= 0 for v in values):
        raise ToolError("invalid_input", "values must be positive")
    additive = (arrangement == "series") != (component == "capacitor")
    with localcontext(_ctx()):
        total = sum(values, Decimal(0)) if additive else 1 / sum((1 / v for v in values),
                                                                 Decimal(0))
    return {"equivalent": _s(total), "rule": "sum" if additive else "reciprocal of sum of "
            "reciprocals"}


@tool("science.voltage_divider")
def voltage_divider(
    v_in: Annotated[Decimal, Field(description="Input voltage")],
    r1: Annotated[Decimal | None, Field(description="Top resistor (ohms)")] = None,
    r2: Annotated[Decimal | None, Field(description="Bottom resistor (ohms)")] = None,
    v_out: Annotated[Decimal | None, Field(description="Output voltage across r2")] = None,
) -> dict:
    """Unloaded voltage divider Vout = Vin·R2/(R1+R2): give v_in and two of r1, r2, v_out."""
    unknown = _solve_one({"r1": r1, "r2": r2, "v_out": v_out})
    _finite(v_in)
    with localcontext(_ctx()):
        if unknown == "v_out":
            v_out = v_in * r2 / (r1 + r2)
        elif unknown == "r2":
            if v_in == v_out:
                raise ToolError("no_solution", "v_out equal to v_in needs an infinite r2")
            r2 = r1 * v_out / (v_in - v_out)
        else:
            if v_out == 0:
                raise ToolError("no_solution", "v_out of zero needs an infinite r1")
            r1 = r2 * (v_in - v_out) / v_out
        current = v_in / (r1 + r2)
    return {"r1": _s(r1), "r2": _s(r2), "v_out": _s(v_out), "current": _s(current),
            "ratio": _s(v_out / v_in) if v_in else None}


@tool("science.rc_time_constant")
def rc_time_constant(
    resistance: Annotated[Decimal, Field(description="Ohms")],
    capacitance: Annotated[Decimal, Field(description="Farads (e.g. '100e-6' for 100 µF)")],
) -> dict:
    """RC time constant τ = RC, the charge levels after 1-5τ, and the -3 dB cutoff frequency
    of the RC low-pass filter (1/(2πRC))."""
    _finite(resistance, capacitance)
    if resistance <= 0 or capacitance <= 0:
        raise ToolError("invalid_input", "values must be positive")
    with localcontext(_ctx()):
        tau = resistance * capacitance
        pi = Decimal("3.14159265358979323846264338327950288419716939937510")
        fc = 1 / (2 * pi * tau)
        levels = {f"{n}tau": _s((1 - (-Decimal(n)).exp()) * 100) for n in range(1, 6)}
    return {"tau_seconds": _s(tau), "cutoff_hz": _s(fc), "charge_percent": levels}


@tool("science.led_resistor")
def led_resistor(
    supply_voltage: Decimal,
    led_forward_voltage: Annotated[Decimal, Field(description="e.g. '2.0' red, '3.2' white")],
    led_current_ma: Annotated[Decimal, Field(description="e.g. '20'")],
    leds_in_series: Annotated[int, Field(ge=1, le=100)] = 1,
) -> dict:
    """Series resistor for LEDs: R = (Vs − n·Vf)/I, the next standard E12 and E24 values up,
    and the power the resistor dissipates."""
    _finite(supply_voltage, led_forward_voltage, led_current_ma)
    with localcontext(_ctx()):
        drop = supply_voltage - leds_in_series * led_forward_voltage
        if drop <= 0 or led_current_ma <= 0:
            raise ToolError("no_solution", "supply must exceed the LEDs' total forward voltage")
        i = led_current_ma / 1000
        r = drop / i

        def nxt(series: list[int]) -> Decimal:
            for decade in range(-1, 8):
                for m in series:
                    cand = Decimal(m).scaleb(decade - 1)
                    if cand >= r:
                        return cand
            raise ToolError("out_of_range", "resistance too large")

        e12 = [10, 12, 15, 18, 22, 27, 33, 39, 47, 56, 68, 82]
        e24 = [10, 11, 12, 13, 15, 16, 18, 20, 22, 24, 27, 30, 33, 36, 39, 43, 47, 51, 56, 62,
               68, 75, 82, 91]
        r12, r24 = nxt(e12), nxt(e24)
    return {"resistance_ohms": _s(r), "e12": f"{r12.normalize():f}", "e24": f"{r24.normalize():f}",
            "power_watts": _s(drop * i), "actual_current_ma_e12": _s(drop / r12 * 1000)}


@tool("science.wire_gauge")
def wire_gauge(
    awg: Annotated[int, Field(ge=-3, le=56, description="AWG number; 0/0 is -1, 000 is -2, "
                              "0000 is -3")],
) -> dict:
    """American Wire Gauge to diameter and cross-section, from the defining formula
    d = 0.005 in × 92^((36−n)/39), plus resistance per km of annealed copper at 20 °C
    (resistivity 1.7241e-8 Ω·m, IEC 60028)."""
    with localcontext(_ctx()):
        d_in = Decimal("0.005") * (Decimal(92) ** (Decimal(36 - awg) / 39))
        d_mm = d_in * Decimal("25.4")
        pi = Decimal("3.14159265358979323846264338327950288419716939937510")
        area = pi * (d_mm / 2) ** 2
        ohm_km = Decimal("1.7241E-8") / (area / Decimal(10) ** 6) * 1000
    return {"diameter_mm": _s(d_mm), "diameter_inch": _s(d_in), "area_mm2": _s(area),
            "copper_ohms_per_km": _s(ohm_km),
            "name": {-1: "00 (2/0)", -2: "000 (3/0)", -3: "0000 (4/0)"}.get(awg, str(awg))}


@tool("science.kinematics")
def kinematics(
    initial_velocity: Annotated[Decimal | None, Field(description="u, m/s")] = None,
    final_velocity: Annotated[Decimal | None, Field(description="v, m/s")] = None,
    acceleration: Annotated[Decimal | None, Field(description="a, m/s²")] = None,
    time: Annotated[Decimal | None, Field(description="t, s")] = None,
    displacement: Annotated[Decimal | None, Field(description="s, m")] = None,
) -> dict:
    """Constant-acceleration motion (the SUVAT equations), such as a falling object or a braking
    distance: give any three of u, v, a, t, s and
    get the other two. Where a square root has two signs, the non-negative time is used."""
    u, v, a, t, s = initial_velocity, final_velocity, acceleration, time, displacement
    known = {k for k, x in {"u": u, "v": v, "a": a, "t": t, "s": s}.items() if x is not None}
    if len(known) != 3:
        raise ToolError("invalid_input", "give exactly three of the five quantities")
    _finite(*(x for x in (u, v, a, t, s) if x is not None))
    with localcontext(_ctx()):
        try:
            if {"u", "a", "t"} <= known:
                v, s = u + a * t, u * t + a * t * t / 2
            elif {"v", "a", "t"} <= known:
                u = v - a * t
                s = u * t + a * t * t / 2
            elif {"u", "v", "t"} <= known:
                a, s = (v - u) / t, (u + v) / 2 * t
            elif {"u", "v", "a"} <= known:
                t = (v - u) / a
                s = (v * v - u * u) / (2 * a)
            elif {"u", "v", "s"} <= known:
                t = 2 * s / (u + v)
                a = (v - u) / t
            elif {"u", "t", "s"} <= known:
                a = 2 * (s - u * t) / (t * t)
                v = u + a * t
            elif {"v", "t", "s"} <= known:
                u = 2 * s / t - v
                a = (v - u) / t
            else:  # s and a with u or v
                if u is not None:
                    v2 = u * u + 2 * a * s
                    if v2 < 0:
                        raise ToolError("no_solution", "the object never covers that distance")
                    v = v2.sqrt() if s * a >= 0 or u >= 0 else -v2.sqrt()
                else:
                    u2 = v * v - 2 * a * s
                    if u2 < 0:
                        raise ToolError("no_solution", "no real initial velocity")
                    u = u2.sqrt()
                t = (v - u) / a if a else s / u
        except (ZeroDivisionError, ArithmeticError):
            raise ToolError("no_solution", "these values leave the motion undefined") from None
    return {k: _s(x) for k, x in {"initial_velocity": u, "final_velocity": v,
                                   "acceleration": a, "time": t, "displacement": s}.items()}


@tool("science.ideal_gas")
def ideal_gas(
    pressure_pa: Opt = None,
    volume_m3: Opt = None,
    moles: Opt = None,
    temperature_k: Opt = None,
) -> dict:
    """Ideal gas law PV = nRT in SI units: give three of pressure (Pa), volume (m³), amount
    (mol) and temperature (K) and get the fourth. R = N_A·k exactly (SI 2019)."""
    unknown = _solve_one({"pressure_pa": pressure_pa, "volume_m3": volume_m3, "moles": moles,
                          "temperature_k": temperature_k})
    with localcontext(_ctx()):
        p, v, n, t = pressure_pa, volume_m3, moles, temperature_k
        try:
            if unknown == "pressure_pa":
                p = n * R_GAS * t / v
            elif unknown == "volume_m3":
                v = n * R_GAS * t / p
            elif unknown == "moles":
                n = p * v / (R_GAS * t)
            else:
                t = p * v / (n * R_GAS)
        except ZeroDivisionError:
            raise ToolError("invalid_input", "a zero value makes this undefined") from None
    return {"pressure_pa": _s(p), "volume_m3": _s(v), "moles": _s(n), "temperature_k": _s(t),
            "r": _s(R_GAS)}


@tool("science.wave")
def wave(
    wavelength_m: Opt = None,
    frequency_hz: Opt = None,
    energy_j: Opt = None,
    energy_ev: Opt = None,
) -> dict:
    """Light and photons: convert between wavelength, frequency and photon energy (J and eV)
    with exact SI constants (c = 299792458 m/s, h = 6.62607015e-34 J·s, e = 1.602176634e-19 C).
    Give exactly one."""
    given = {"wavelength_m": wavelength_m, "frequency_hz": frequency_hz, "energy_j": energy_j,
             "energy_ev": energy_ev}
    known = [k for k, v in given.items() if v is not None]
    if len(known) != 1:
        raise ToolError("invalid_input", "give exactly one value")
    x = given[known[0]]
    _finite(x)
    if x <= 0:
        raise ToolError("invalid_input", "value must be positive")
    with localcontext(_ctx()):
        f = {"wavelength_m": lambda: C_LIGHT / x, "frequency_hz": lambda: x,
             "energy_j": lambda: x / H_PLANCK,
             "energy_ev": lambda: x * E_CHARGE / H_PLANCK}[known[0]]()
        e = H_PLANCK * f
    return {"wavelength_m": _s(C_LIGHT / f), "wavelength_nm": _s(C_LIGHT / f * Decimal(10) ** 9),
            "frequency_hz": _s(f), "energy_j": _s(e), "energy_ev": _s(e / E_CHARGE)}


@tool("science.heat")
def heat(
    mass_kg: Opt = None,
    specific_heat: Annotated[Decimal | None, Field(description="J/(kg·K); water 4184")] = None,
    delta_t: Annotated[Decimal | None, Field(description="Temperature change, K or °C")] = None,
    energy_j: Opt = None,
) -> dict:
    """Sensible heat Q = m·c·ΔT: give three and get the fourth (also in kWh and kcal)."""
    unknown = _solve_one({"mass_kg": mass_kg, "specific_heat": specific_heat,
                          "delta_t": delta_t, "energy_j": energy_j})
    m, c, dtk, q = mass_kg, specific_heat, delta_t, energy_j
    with localcontext(_ctx()):
        try:
            if unknown == "energy_j":
                q = m * c * dtk
            elif unknown == "mass_kg":
                m = q / (c * dtk)
            elif unknown == "specific_heat":
                c = q / (m * dtk)
            else:
                dtk = q / (m * c)
        except ZeroDivisionError:
            raise ToolError("invalid_input", "a zero value makes this undefined") from None
    return {"mass_kg": _s(m), "specific_heat": _s(c), "delta_t": _s(dtk), "energy_j": _s(q),
            "energy_kwh": _s(q / 3_600_000), "energy_kcal": _s(q / Decimal(4184))}


# IUPAC 2021 standard atomic weights, abridged to five significant figures (conventional
# values for elements with intervals); mass numbers of the most stable isotope in brackets
# for elements with no standard weight.
_ELEMENTS = """H 1.0080 He 4.0026 Li 6.94 Be 9.0122 B 10.81 C 12.011 N 14.007 O 15.999 F 18.998
Ne 20.180 Na 22.990 Mg 24.305 Al 26.982 Si 28.085 P 30.974 S 32.06 Cl 35.45 Ar 39.95 K 39.098
Ca 40.078 Sc 44.956 Ti 47.867 V 50.942 Cr 51.996 Mn 54.938 Fe 55.845 Co 58.933 Ni 58.693
Cu 63.546 Zn 65.38 Ga 69.723 Ge 72.630 As 74.922 Se 78.971 Br 79.904 Kr 83.798 Rb 85.468
Sr 87.62 Y 88.906 Zr 91.224 Nb 92.906 Mo 95.95 Tc [97] Ru 101.07 Rh 102.91 Pd 106.42
Ag 107.87 Cd 112.41 In 114.82 Sn 118.71 Sb 121.76 Te 127.60 I 126.90 Xe 131.29 Cs 132.91
Ba 137.33 La 138.91 Ce 140.12 Pr 140.91 Nd 144.24 Pm [145] Sm 150.36 Eu 151.96 Gd 157.25
Tb 158.93 Dy 162.50 Ho 164.93 Er 167.26 Tm 168.93 Yb 173.05 Lu 174.97 Hf 178.49 Ta 180.95
W 183.84 Re 186.21 Os 190.23 Ir 192.22 Pt 195.08 Au 196.97 Hg 200.59 Tl 204.38 Pb 207.2
Bi 208.98 Po [209] At [210] Rn [222] Fr [223] Ra [226] Ac [227] Th 232.04 Pa 231.04 U 238.03
Np [237] Pu [244] Am [243] Cm [247] Bk [247] Cf [251] Es [252] Fm [257] Md [258] No [259]
Lr [262] Rf [267] Db [270] Sg [269] Bh [270] Hs [270] Mt [278] Ds [281] Rg [281] Cn [285]
Nh [286] Fl [289] Mc [290] Lv [293] Ts [294] Og [294]""".split()
ATOMIC: dict[str, tuple[int, Decimal, bool]] = {
    sym: (i + 1, Decimal(w.strip("[]")), w.startswith("["))
    for i, (sym, w) in enumerate(zip(_ELEMENTS[::2], _ELEMENTS[1::2], strict=True))
}


def _parse_formula(formula: str) -> dict[str, int]:
    text = formula.replace(" ", "")
    hydrate = re.split(r"[·•*.](?=\d*[A-Z(])", text)
    total: dict[str, int] = {}
    for part in hydrate:
        m = re.match(r"^(\d+)(?=[A-Z(])", part)
        mult = int(m.group(1)) if m else 1
        part = part[m.end():] if m else part
        stack: list[dict[str, int]] = [{}]
        i = 0
        while i < len(part):
            ch = part[i]
            if ch in "([":
                stack.append({})
                i += 1
            elif ch in ")]":
                if len(stack) == 1:
                    raise ToolError("invalid_input", "unbalanced brackets")
                j = i + 1
                while j < len(part) and part[j].isdigit():
                    j += 1
                n = int(part[i + 1:j] or 1)
                inner = stack.pop()
                for k, v in inner.items():
                    stack[-1][k] = stack[-1].get(k, 0) + v * n
                i = j
            else:
                m = re.match(r"([A-Z][a-z]?)(\d*)", part[i:])
                if not m or m.group(1) not in ATOMIC:
                    raise ToolError("invalid_input", f"unknown element at {part[i:]!r}")
                stack[-1][m.group(1)] = stack[-1].get(m.group(1), 0) + int(m.group(2) or 1)
                i += m.end()
        if len(stack) != 1:
            raise ToolError("invalid_input", "unbalanced brackets")
        for k, v in stack[0].items():
            total[k] = total.get(k, 0) + v * mult
    if not total:
        raise ToolError("invalid_input", "empty formula")
    return total


@tool("science.molar_mass")
def molar_mass(
    formula: Annotated[str, Field(max_length=200, description="Chemical formula, e.g. 'H2O', "
                                  "'Ca(OH)2', 'CuSO4·5H2O', 'C6H12O6'")],
) -> dict:
    """Molar mass (molecular weight) of a compound's chemical formula, such as H2SO4
    (brackets and hydrates supported) from IUPAC 2021
    standard atomic weights, with the element count and mass percent composition."""
    counts = _parse_formula(formula)
    with localcontext(_ctx()):
        parts = {el: ATOMIC[el][1] * n for el, n in counts.items()}
        total = sum(parts.values(), Decimal(0))
        comp = {el: {"count": counts[el], "mass": _s(m), "percent": _s(m / total * 100)}
                for el, m in parts.items()}
    unstable = [el for el in counts if ATOMIC[el][2]]
    return {"molar_mass_g_per_mol": _s(total), "composition": comp,
            "note": (f"{', '.join(unstable)} has no standard atomic weight; the mass number of "
                     "its longest-lived isotope is used") if unstable else None}


@tool("science.element")
def element(query: Annotated[str, Field(max_length=20, description="Symbol ('Fe') or atomic "
                                        "number ('26')")]) -> dict:
    """Look up an element by symbol or atomic number: number, symbol and standard atomic
    weight (IUPAC 2021, abridged)."""
    q = query.strip()
    if q.isdigit():
        z = int(q)
        sym = next((s for s, v in ATOMIC.items() if v[0] == z), None)
    else:
        sym = q[:1].upper() + q[1:].lower()
    if sym not in ATOMIC:
        raise ToolError("invalid_input", f"no element {query!r}")
    z, w, unstable = ATOMIC[sym]
    return {"symbol": sym, "atomic_number": z, "atomic_weight": f"{w}",
            "weight_is_mass_number": unstable,
            "period": next(p for p, hi in enumerate((2, 10, 18, 36, 54, 86, 118), 1) if z <= hi)}


@tool("science.dilution")
def dilution(
    c1: Opt = None, v1: Opt = None, c2: Opt = None, v2: Opt = None,
) -> dict:
    """Dilution C1·V1 = C2·V2 (any consistent units): give three and get the fourth, plus the
    solvent to add."""
    unknown = _solve_one({"c1": c1, "v1": v1, "c2": c2, "v2": v2})
    with localcontext(_ctx()):
        try:
            if unknown == "c1":
                c1 = c2 * v2 / v1
            elif unknown == "v1":
                v1 = c2 * v2 / c1
            elif unknown == "c2":
                c2 = c1 * v1 / v2
            else:
                v2 = c1 * v1 / c2
        except ZeroDivisionError:
            raise ToolError("invalid_input", "a zero value makes this undefined") from None
    return {"c1": _s(c1), "v1": _s(v1), "c2": _s(c2), "v2": _s(v2),
            "solvent_to_add": _s(v2 - v1)}


@tool("science.ph")
def ph(
    value: Annotated[Decimal, Field(description="The known quantity")],
    given: Annotated[Literal["ph", "poh", "h_concentration", "oh_concentration"],
                     Field(description="What value is (concentrations in mol/L)")],
) -> dict:
    """pH of a solution from its hydrogen ion concentration, and back: convert between pH, pOH,
    [H+] and [OH-] at 25 °C (pKw = 14)."""
    _finite(value)
    with localcontext(_ctx()):
        if given in ("h_concentration", "oh_concentration"):
            if value <= 0:
                raise ToolError("invalid_input", "concentration must be positive")
            p = -value.log10()
            p_h = p if given == "h_concentration" else 14 - p
        else:
            p_h = value if given == "ph" else 14 - value
        h = Decimal(10) ** (-p_h)
        oh = Decimal(10) ** (p_h - 14)
    nature = "acidic" if p_h < 7 else "basic" if p_h > 7 else "neutral"
    return {"ph": _s(p_h), "poh": _s(14 - p_h), "h_concentration": _s(h),
            "oh_concentration": _s(oh), "nature": nature}
