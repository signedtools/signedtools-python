# Copied from the SignedTools service by dev/sync_core.py: do not edit here.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Physics equation reference and solver ("what is the physics equation for work?"), and
rope tension in standard setups. The catalogue holds the standard introductory equations
(kinematics, forces, energy, rotation, gravity, waves, heat, electricity, fluids, optics,
modern physics); each can be solved for any one of its variables from the others, by a
deterministic numeric root search. SI units."""

from __future__ import annotations

import ast
import math
import re
from typing import Annotated, Literal

from pydantic import Field

from signedtools._core.errors import ToolError
from signedtools._core.registry import tool
from signedtools._core.tools.physics import G0, _r

_CONST = {"pi": math.pi, "G": 6.67430e-11, "c": 299792458.0, "h": 6.62607015e-34,
          "k_e": 8.9875517862e9, "sigma": 5.670374419e-8, "R": 8.314462618,
          "k_B": 1.380649e-23}
_FUNCS = {"sqrt": math.sqrt, "sind": lambda d: math.sin(math.radians(d)),
          "cosd": lambda d: math.cos(math.radians(d)), "tand": lambda d: math.tan(math.radians(d)),
          "log": math.log, "exp": math.exp, "abs": abs}

# (id, title, keywords, equation, {symbol: (meaning, unit)}, defaults)
_EQ = [
    # kinematics
    ("speed", "Average speed", "speed distance time how fast rate", "v = d / t",
     {"v": ("speed", "m/s"), "d": ("distance", "m"), "t": ("time", "s")}, {}),
    ("velocity", "Average velocity", "velocity displacement time", "v = dx / t",
     {"v": ("velocity", "m/s"), "dx": ("displacement", "m"), "t": ("time", "s")}, {}),
    ("acceleration", "Acceleration", "acceleration change in velocity time", "a = (v - u) / t",
     {"a": ("acceleration", "m/s²"), "v": ("final velocity", "m/s"),
      "u": ("initial velocity", "m/s"), "t": ("time", "s")}, {}),
    ("suvat_v", "Final velocity, constant acceleration", "final velocity kinematics suvat",
     "v = u + a * t", {"v": ("final velocity", "m/s"), "u": ("initial velocity", "m/s"),
                       "a": ("acceleration", "m/s²"), "t": ("time", "s")}, {}),
    ("suvat_s", "Displacement, constant acceleration", "displacement distance kinematics suvat",
     "s = u * t + 0.5 * a * t**2", {"s": ("displacement", "m"), "u": ("initial velocity", "m/s"),
                                    "a": ("acceleration", "m/s²"), "t": ("time", "s")}, {}),
    ("suvat_v2", "Velocity squared, constant acceleration", "velocity displacement suvat timeless",
     "v**2 = u**2 + 2 * a * s", {"v": ("final velocity", "m/s"), "u": ("initial velocity", "m/s"),
                                 "a": ("acceleration", "m/s²"), "s": ("displacement", "m")}, {}),
    ("free_fall", "Free fall from rest", "free fall drop height time gravity falling",
     "h = 0.5 * g * t**2", {"h": ("height fallen", "m"), "g": ("gravitational acceleration", "m/s²"),
                            "t": ("time", "s")}, {"g": G0}),
    # forces
    ("force", "Newton's second law", "force mass acceleration newton second law net force",
     "F = m * a", {"F": ("net force", "N"), "m": ("mass", "kg"), "a": ("acceleration", "m/s²")}, {}),
    ("weight", "Weight", "weight mass gravity force of gravity", "W = m * g",
     {"W": ("weight", "N"), "m": ("mass", "kg"), "g": ("gravitational acceleration", "m/s²")},
     {"g": G0}),
    ("friction", "Friction force", "friction coefficient normal force kinetic static",
     "f = mu * N", {"f": ("friction force", "N"), "mu": ("coefficient of friction", "1"),
                    "N": ("normal force", "N")}, {}),
    ("tension_hanging", "Tension holding a mass that accelerates vertically",
     "tension rope string cable elevator hanging", "T = m * (g + a)",
     {"T": ("tension", "N"), "m": ("mass", "kg"), "g": ("gravitational acceleration", "m/s²"),
      "a": ("upward acceleration", "m/s²")}, {"g": G0, "a": 0}),
    ("hooke", "Hooke's law (spring force)", "spring force constant extension hooke",
     "F = k * x", {"F": ("spring force", "N"), "k": ("spring constant", "N/m"),
                   "x": ("extension", "m")}, {}),
    ("centripetal_force", "Centripetal force", "centripetal force circular motion",
     "F = m * v**2 / r", {"F": ("centripetal force", "N"), "m": ("mass", "kg"),
                          "v": ("speed", "m/s"), "r": ("radius", "m")}, {}),
    ("centripetal_acceleration", "Centripetal acceleration", "centripetal acceleration circular",
     "a = v**2 / r", {"a": ("centripetal acceleration", "m/s²"), "v": ("speed", "m/s"),
                      "r": ("radius", "m")}, {}),
    ("momentum", "Momentum", "momentum mass velocity linear", "p = m * v",
     {"p": ("momentum", "kg m/s"), "m": ("mass", "kg"), "v": ("velocity", "m/s")}, {}),
    ("impulse", "Impulse", "impulse force time change in momentum", "J = F * t",
     {"J": ("impulse", "N s"), "F": ("average force", "N"), "t": ("time", "s")}, {}),
    ("pressure", "Pressure", "pressure force area", "P = F / A",
     {"P": ("pressure", "Pa"), "F": ("force", "N"), "A": ("area", "m²")}, {}),
    ("density", "Density", "density mass volume", "rho = m / V",
     {"rho": ("density", "kg/m³"), "m": ("mass", "kg"), "V": ("volume", "m³")}, {}),
    ("torque", "Torque", "torque moment lever arm force", "tau = r * F * sind(theta)",
     {"tau": ("torque", "N m"), "r": ("lever arm", "m"), "F": ("force", "N"),
      "theta": ("angle between r and F", "deg")}, {"theta": 90}),
    # energy and power
    ("work", "Work", "work force distance energy", "W = F * d * cosd(theta)",
     {"W": ("work", "J"), "F": ("force", "N"), "d": ("distance", "m"),
      "theta": ("angle between force and motion", "deg")}, {"theta": 0}),
    ("kinetic_energy", "Kinetic energy", "kinetic energy mass speed", "KE = 0.5 * m * v**2",
     {"KE": ("kinetic energy", "J"), "m": ("mass", "kg"), "v": ("speed", "m/s")}, {}),
    ("potential_energy", "Gravitational potential energy", "potential energy height gravity",
     "PE = m * g * h", {"PE": ("potential energy", "J"), "m": ("mass", "kg"),
                        "g": ("gravitational acceleration", "m/s²"), "h": ("height", "m")},
     {"g": G0}),
    ("elastic_energy", "Elastic potential energy", "spring elastic potential energy",
     "E = 0.5 * k * x**2", {"E": ("stored energy", "J"), "k": ("spring constant", "N/m"),
                            "x": ("extension", "m")}, {}),
    ("power", "Power", "power work energy time rate watts", "P = W / t",
     {"P": ("power", "W"), "W": ("work or energy", "J"), "t": ("time", "s")}, {}),
    ("power_force_velocity", "Power from force and velocity", "power force velocity",
     "P = F * v", {"P": ("power", "W"), "F": ("force", "N"), "v": ("velocity", "m/s")}, {}),
    ("efficiency", "Efficiency", "efficiency useful output input percent",
     "eta = E_out / E_in", {"eta": ("efficiency (fraction)", "1"), "E_out": ("useful output", "J"),
                            "E_in": ("input", "J")}, {}),
    ("mass_energy", "Mass-energy equivalence", "mass energy einstein emc2", "E = m * c**2",
     {"E": ("energy", "J"), "m": ("mass", "kg")}, {}),
    # rotation
    ("angular_velocity", "Angular velocity", "angular velocity angle time", "omega = theta / t",
     {"omega": ("angular velocity", "rad/s"), "theta": ("angle turned", "rad"), "t": ("time", "s")}, {}),
    ("tangential_speed", "Tangential speed", "tangential linear speed angular radius",
     "v = omega * r", {"v": ("speed", "m/s"), "omega": ("angular velocity", "rad/s"),
                       "r": ("radius", "m")}, {}),
    ("torque_inertia", "Newton's second law for rotation", "torque moment of inertia angular acceleration",
     "tau = I * alpha", {"tau": ("torque", "N m"), "I": ("moment of inertia", "kg m²"),
                         "alpha": ("angular acceleration", "rad/s²")}, {}),
    ("angular_momentum", "Angular momentum", "angular momentum inertia", "L = I * omega",
     {"L": ("angular momentum", "kg m²/s"), "I": ("moment of inertia", "kg m²"),
      "omega": ("angular velocity", "rad/s")}, {}),
    ("rotational_ke", "Rotational kinetic energy", "rotational kinetic energy spinning",
     "KE = 0.5 * I * omega**2", {"KE": ("rotational kinetic energy", "J"),
                                 "I": ("moment of inertia", "kg m²"),
                                 "omega": ("angular velocity", "rad/s")}, {}),
    # gravity
    ("gravitation", "Newton's law of universal gravitation", "gravitational force gravity two masses",
     "F = G * m1 * m2 / r**2", {"F": ("force", "N"), "m1": ("mass 1", "kg"), "m2": ("mass 2", "kg"),
                                "r": ("distance between centers", "m")}, {}),
    ("surface_gravity", "Gravitational field strength", "gravitational field strength surface gravity planet",
     "g = G * M / r**2", {"g": ("field strength", "m/s²"), "M": ("planet mass", "kg"),
                          "r": ("distance from center", "m")}, {}),
    ("escape_velocity", "Escape velocity", "escape velocity speed planet", "v = sqrt(2 * G * M / r)",
     {"v": ("escape speed", "m/s"), "M": ("planet mass", "kg"), "r": ("distance from center", "m")}, {}),
    ("orbital_speed", "Circular orbital speed", "orbital speed velocity satellite orbit",
     "v = sqrt(G * M / r)", {"v": ("orbital speed", "m/s"), "M": ("central mass", "kg"),
                             "r": ("orbit radius", "m")}, {}),
    # waves and oscillations
    ("wave_speed", "Wave equation", "wave speed frequency wavelength", "v = f * lam",
     {"v": ("wave speed", "m/s"), "f": ("frequency", "Hz"), "lam": ("wavelength", "m")}, {}),
    ("period_frequency", "Period and frequency", "period frequency", "T = 1 / f",
     {"T": ("period", "s"), "f": ("frequency", "Hz")}, {}),
    ("pendulum_period", "Simple pendulum period", "pendulum period length", "T = 2 * pi * sqrt(L / g)",
     {"T": ("period", "s"), "L": ("length", "m"), "g": ("gravitational acceleration", "m/s²")},
     {"g": G0}),
    ("spring_period", "Mass-spring period", "spring mass period oscillation", "T = 2 * pi * sqrt(m / k)",
     {"T": ("period", "s"), "m": ("mass", "kg"), "k": ("spring constant", "N/m")}, {}),
    ("string_wave_speed", "Wave speed on a string", "string wave speed tension linear density",
     "v = sqrt(T / mu)", {"v": ("wave speed", "m/s"), "T": ("tension", "N"),
                          "mu": ("linear density", "kg/m")}, {}),
    # heat
    ("specific_heat", "Heat and temperature change", "heat specific heat capacity temperature change",
     "Q = m * c_p * dT", {"Q": ("heat", "J"), "m": ("mass", "kg"), "c_p": ("specific heat", "J/(kg K)"),
                          "dT": ("temperature change", "K")}, {}),
    ("latent_heat", "Latent heat", "latent heat melting boiling phase change", "Q = m * L",
     {"Q": ("heat", "J"), "m": ("mass", "kg"), "L": ("specific latent heat", "J/kg")}, {}),
    ("ideal_gas", "Ideal gas law", "ideal gas law pressure volume temperature moles pv nrt",
     "P * V = n * R * T", {"P": ("pressure", "Pa"), "V": ("volume", "m³"), "n": ("amount", "mol"),
                           "T": ("temperature", "K")}, {}),
    ("conduction", "Heat conduction (Fourier's law)", "heat conduction thermal conductivity rate",
     "P = k * A * dT / d", {"P": ("heat flow", "W"), "k": ("thermal conductivity", "W/(m K)"),
                            "A": ("area", "m²"), "dT": ("temperature difference", "K"),
                            "d": ("thickness", "m")}, {}),
    ("radiation", "Stefan-Boltzmann law", "thermal radiation power emissivity stefan boltzmann",
     "P = e * sigma * A * T**4", {"P": ("radiated power", "W"), "e": ("emissivity", "1"),
                                  "A": ("area", "m²"), "T": ("temperature", "K")}, {"e": 1}),
    ("thermal_expansion_eq", "Linear thermal expansion", "thermal expansion length change",
     "dL = alpha * L * dT", {"dL": ("length change", "m"), "alpha": ("expansion coefficient", "1/K"),
                             "L": ("original length", "m"), "dT": ("temperature change", "K")}, {}),
    # electricity and magnetism
    ("ohms_law", "Ohm's law", "ohms law voltage current resistance", "V = I * Rr",
     {"V": ("voltage", "V"), "I": ("current", "A"), "Rr": ("resistance", "Ω")}, {}),
    ("electric_power", "Electrical power", "electric power voltage current watts", "P = V * I",
     {"P": ("power", "W"), "V": ("voltage", "V"), "I": ("current", "A")}, {}),
    ("power_resistance", "Power dissipated in a resistor", "power current resistance joule heating",
     "P = I**2 * Rr", {"P": ("power", "W"), "I": ("current", "A"), "Rr": ("resistance", "Ω")}, {}),
    ("charge_current", "Charge and current", "charge current time", "Q = I * t",
     {"Q": ("charge", "C"), "I": ("current", "A"), "t": ("time", "s")}, {}),
    ("capacitance", "Capacitance", "capacitance charge voltage capacitor", "C = Q / V",
     {"C": ("capacitance", "F"), "Q": ("charge", "C"), "V": ("voltage", "V")}, {}),
    ("capacitor_energy", "Energy in a capacitor", "capacitor energy stored", "E = 0.5 * C * V**2",
     {"E": ("energy", "J"), "C": ("capacitance", "F"), "V": ("voltage", "V")}, {}),
    ("coulomb", "Coulomb's law", "coulomb electric force charges", "F = k_e * q1 * q2 / r**2",
     {"F": ("force (+ repulsive)", "N"), "q1": ("charge 1", "C"), "q2": ("charge 2", "C"),
      "r": ("distance", "m")}, {}),
    ("electric_field", "Electric field of a point charge", "electric field strength point charge",
     "E = k_e * q / r**2", {"E": ("field", "N/C"), "q": ("charge", "C"), "r": ("distance", "m")}, {}),
    ("resistance_resistivity", "Resistance from resistivity", "resistivity resistance wire length area",
     "Rr = rho * L / A", {"Rr": ("resistance", "Ω"), "rho": ("resistivity", "Ω m"),
                         "L": ("length", "m"), "A": ("cross-section area", "m²")}, {}),
    ("magnetic_force_charge", "Magnetic force on a moving charge", "magnetic force lorentz charge",
     "F = q * v * B * sind(theta)", {"F": ("force", "N"), "q": ("charge", "C"), "v": ("speed", "m/s"),
                                     "B": ("magnetic field", "T"),
                                     "theta": ("angle between v and B", "deg")}, {"theta": 90}),
    ("magnetic_force_wire", "Magnetic force on a current", "magnetic force wire current",
     "F = B * I * L * sind(theta)", {"F": ("force", "N"), "B": ("magnetic field", "T"),
                                     "I": ("current", "A"), "L": ("length", "m"),
                                     "theta": ("angle between wire and B", "deg")}, {"theta": 90}),
    # fluids
    ("hydrostatic", "Hydrostatic pressure", "pressure depth fluid hydrostatic", "P = rho * g * h",
     {"P": ("gauge pressure", "Pa"), "rho": ("density", "kg/m³"),
      "g": ("gravitational acceleration", "m/s²"), "h": ("depth", "m")}, {"g": G0}),
    ("buoyant_force", "Buoyant force (Archimedes)", "buoyancy buoyant force displaced",
     "F = rho * g * V", {"F": ("buoyant force", "N"), "rho": ("fluid density", "kg/m³"),
                         "g": ("gravitational acceleration", "m/s²"), "V": ("displaced volume", "m³")},
     {"g": G0}),
    ("flow_rate", "Volumetric flow rate", "flow rate area velocity continuity", "Q = A * v",
     {"Q": ("flow rate", "m³/s"), "A": ("area", "m²"), "v": ("velocity", "m/s")}, {}),
    # optics
    ("refractive_index", "Refractive index", "refractive index speed of light medium", "n = c / v",
     {"n": ("refractive index", "1"), "v": ("speed in the medium", "m/s")}, {}),
    ("snell", "Snell's law", "snell refraction angle", "n1 * sind(theta1) = n2 * sind(theta2)",
     {"n1": ("index 1", "1"), "theta1": ("incidence angle", "deg"), "n2": ("index 2", "1"),
      "theta2": ("refraction angle", "deg")}, {}),
    ("thin_lens_eq", "Thin lens equation", "lens focal length image object distance",
     "1 / f = 1 / d_o + 1 / d_i", {"f": ("focal length", "m"), "d_o": ("object distance", "m"),
                                    "d_i": ("image distance", "m")}, {}),
    ("magnification", "Magnification", "magnification image height lens mirror",
     "M = -d_i / d_o", {"M": ("magnification", "1"), "d_i": ("image distance", "m"),
                        "d_o": ("object distance", "m")}, {}),
    # modern
    ("photon_energy", "Photon energy", "photon energy frequency planck", "E = h * f",
     {"E": ("energy", "J"), "f": ("frequency", "Hz")}, {}),
    ("photon_wavelength", "Photon energy from wavelength", "photon energy wavelength",
     "E = h * c / lam", {"E": ("energy", "J"), "lam": ("wavelength", "m")}, {}),
    ("de_broglie_eq", "de Broglie wavelength", "de broglie wavelength momentum matter wave",
     "lam = h / p", {"lam": ("wavelength", "m"), "p": ("momentum", "kg m/s")}, {}),
    ("half_life_eq", "Radioactive decay", "half life decay remaining radioactive",
     "N = N0 * 0.5**(t / t_half)", {"N": ("amount left", "any"), "N0": ("initial amount", "any"),
                                   "t": ("time", "any"), "t_half": ("half-life", "same as t")}, {}),
]
_BY_ID = {e[0]: e for e in _EQ}
_ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name, ast.Load, ast.Call,
            ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd)
_COMPILED: dict = {}


def _compile(eq_id: str):
    if eq_id not in _COMPILED:
        lhs, rhs = _BY_ID[eq_id][3].split("=")
        expr = f"({lhs}) - ({rhs})"
        tree = ast.parse(expr, mode="eval")
        for node in ast.walk(tree):
            if not isinstance(node, _ALLOWED):
                raise RuntimeError(f"bad node in {eq_id}")
        _COMPILED[eq_id] = compile(tree, eq_id, "eval")
    return _COMPILED[eq_id]


def _resid(code, env: dict) -> float | None:
    try:
        v = eval(code, {"__builtins__": {}}, env)  # noqa: S307  (trusted catalogue, checked AST)
    except (ZeroDivisionError, ValueError, OverflowError, TypeError):
        return None
    if isinstance(v, complex) or not math.isfinite(v):
        return None
    return float(v)


def _solve(eq_id: str, known: dict, unknown: str, angle: bool = False) -> list[float]:
    code = _compile(eq_id)
    base = {**_CONST, **_FUNCS, **known}

    def f(x):
        return _resid(code, {**base, unknown: x})

    if angle:       # degrees: principal range only (the functions are periodic)
        grid = [k / 8 for k in range(-1440, 1441)]
    else:
        grid = sorted({0.0} | {s * 10 ** (e / 20) for e in range(-800, 801) for s in (1, -1)})
    pts = [(x, f(x)) for x in grid]
    roots = []
    for (x0, f0), (x1, f1) in zip(pts, pts[1:]):
        if f0 is None or f1 is None:
            continue
        if f0 == 0:
            roots.append(x0)
            continue
        if f0 * f1 < 0:
            a, b, fa = x0, x1, f0
            for _ in range(200):
                m = (a + b) / 2
                fm = f(m)
                if fm is None:
                    break
                if fm == 0 or (b - a) <= 1e-15 * max(abs(a), abs(b), 1e-300):
                    a = b = m
                    break
                if fa * fm < 0:
                    b = m
                else:
                    a, fa = m, fm
            x = (a + b) / 2
            fx = f(x)
            # reject sign changes across a pole: the residual must actually vanish
            if fx is not None and abs(fx) <= 1e-6 * max(abs(f0), abs(f1)):
                roots.append(x)
    if pts[-1][1] == 0:
        roots.append(pts[-1][0])
    out: list[float] = []
    for r in sorted(roots):
        if not out or abs(r - out[-1]) > 1e-9 * max(abs(r), 1e-300):
            out.append(r)
    return out


def _match(find: str) -> list[tuple[float, tuple]]:
    words = [w for w in re.findall(r"[a-z0-9]+", find.lower()) if w not in
             {"the", "for", "of", "a", "an", "equation", "formula", "physics", "how", "to",
              "calculate", "find", "what", "is", "in", "and", "with"}]
    if not words:
        return []
    scored = []
    for e in _EQ:
        idw = e[0].replace("_", " ")
        title = e[1].lower()
        keys = set(re.findall(r"[a-z0-9]+", e[2] + " " + idw))
        s = 0.0
        for w in words:
            stem = w.rstrip("s") if len(w) > 3 else w
            if w in keys or stem in keys:
                s += 2 if (w in idw.split() or stem in idw.split()) else 1
            elif any(k.startswith(stem) for k in keys if len(stem) >= 4):
                s += 0.5
            if w in title:
                s += 0.5
        if " ".join(words) == idw or "_".join(words) == e[0]:
            s += 3
        if s:
            scored.append((s, e))
    scored.sort(key=lambda t: (-t[0], _EQ.index(t[1])))
    return scored


def _describe(e) -> dict:
    return {"id": e[0], "name": e[1], "equation": e[3],
            "variables": {k: f"{m} ({u})" for k, (m, u) in e[4].items()},
            **({"defaults": e[5]} if e[5] else {})}


@tool("physics.equation")
def equation(
    find: Annotated[str | None, Field(max_length=200, description="The quantity or topic, "
                                      "e.g. 'work', 'tension', 'kinetic energy', 'ohms law'")] = None,
    equation_id: Annotated[str | None, Field(max_length=60, description="A catalogue id from a "
                                             "previous answer, e.g. 'work' or 'suvat_s'")] = None,
    values: Annotated[dict[str, float], Field(max_length=10, description="Known variables by "
                                              "symbol, SI units (angles in degrees), e.g. "
                                              "{'F': 10, 'd': 5}")] = {},  # noqa: B006
    solve_for: Annotated[str | None, Field(max_length=20, description="Symbol to solve for "
                                           "(default: the one not given)")] = None,
    list_all: Annotated[bool, Field(description="List the whole catalogue")] = False,
) -> dict:
    """Physics equation for any quantity, and solve it: the standard formula for work,
    power, speed, velocity, acceleration, force (F = ma), weight (W = mg), tension,
    momentum, kinetic energy, pressure, density, torque, gravity, waves, heat, Ohm's law,
    electric power, charge, buoyancy, lenses, photons and more, with every variable and its
    SI unit; give the known values and get the unknown, whichever variable it is."""
    if list_all:
        return {"equations": [{"id": e[0], "name": e[1], "equation": e[3]} for e in _EQ],
                "count": len(_EQ)}
    e = None
    alternatives = []
    if equation_id is not None:
        e = _BY_ID.get(equation_id)
        if e is None:
            raise ToolError("invalid_input", f"unknown equation_id {equation_id!r}; call with "
                            "list_all to see the ids")
    elif find:
        scored = _match(find)
        if not scored:
            raise ToolError("invalid_input", f"no equation matches {find!r}; try list_all")
        if values:
            # prefer the best match whose variables cover the given symbols
            fit = [t for t in scored if set(values) <= set(t[1][4]) | set(t[1][5])]
            pick = (fit or scored)[0]
        else:
            pick = scored[0]
        e = pick[1]
        alternatives = [_describe(t[1]) for t in scored if t[1] is not e][:4]
    else:
        raise ToolError("invalid_input", "give find, equation_id or list_all")
    out = _describe(e)
    if alternatives:
        out["related"] = alternatives
    if not values:
        out["how_to_solve"] = ("pass values for all but one variable (or set solve_for) to "
                               "get the missing one")
        return out
    syms = list(e[4])
    bad = [k for k in values if k not in syms]
    if bad:
        raise ToolError("invalid_input", f"unknown symbols {bad} for {e[0]}: use {syms}")
    known = {k: v for k, v in e[5].items() if k not in values}
    known.update(values)
    if solve_for is not None:
        if solve_for not in syms:
            raise ToolError("invalid_input", f"{solve_for!r} is not in {syms}")
        known.pop(solve_for, None)
        unknown = solve_for
    else:
        user_missing = [s for s in syms if s not in values]
        if len(user_missing) == 1:          # solve it even when it has a default
            known.pop(user_missing[0], None)
        missing = [s for s in syms if s not in known]
        if len(missing) != 1:
            if not missing:
                # everything given: check whether the equation holds
                res = _resid(_compile(e[0]), {**_CONST, **_FUNCS, **known})
                size = max([abs(v) for v in known.values()] + [1e-300])
                out["check"] = {"residual": res,
                                "holds": res is not None and abs(res) <= 1e-9 * size}
                return out
            raise ToolError("invalid_input", f"give all but one of {syms} (missing {missing})")
        unknown = missing[0]
    if any(s not in known for s in syms if s != unknown):
        raise ToolError("invalid_input", f"give values for {[s for s in syms if s != unknown and s not in known]}")
    is_angle = e[4][unknown][1] == "deg"
    roots = _solve(e[0], known, unknown, angle=is_angle)
    if is_angle:
        roots = [x for x in roots if 0 <= x <= 180] or roots
    if not roots:
        raise ToolError("infeasible", f"no real value of {unknown} satisfies {e[3]} with these values")
    pos = [r for r in roots if r > 0]
    meaning, unit = e[4][unknown]
    out["solved_for"] = unknown
    pick = pos[0] if pos else (0.0 if 0.0 in roots else roots[0])
    out["result"] = {"value": _r(pick), "unit": unit, "meaning": meaning}
    if len(roots) > 1:
        out["all_solutions"] = [_r(r) for r in roots]
        out["note"] = ("more than one value satisfies the equation; the result is the smallest "
                       "positive one (e.g. the first time, or the principal angle)")
    out["inputs"] = {k: known[k] for k in syms if k in known}
    return out


# ---------------------------------------------------------------------------- tension

@tool("physics.tension")
def tension(
    setup: Annotated[Literal["hanging", "atwood", "table_pulley", "incline_pulley", "two_ropes",
                             "swing_bottom", "vertical_circle_top"], Field(
        description="hanging: one mass on a rope (elevator, crane); atwood: two masses over a "
        "pulley; table_pulley: a block on a table pulled by a hanging mass; incline_pulley: a "
        "block on a slope tied to a hanging mass; two_ropes: a weight held by two angled ropes; "
        "swing_bottom / vertical_circle_top: a mass whirled on a string")],
    mass_1: Annotated[float, Field(gt=0, le=1e12, description="kg (the hanging mass, the block "
                                   "on the table or slope, or the weight held)")],
    mass_2: Annotated[float | None, Field(gt=0, le=1e12, description="kg (the second or "
                                          "hanging mass)")] = None,
    acceleration: Annotated[float, Field(ge=-1e4, le=1e4, description="hanging: upward "
                                         "acceleration of the mass, m/s²")] = 0,
    friction_coefficient: Annotated[float, Field(ge=0, le=10, description="Kinetic friction "
                                                 "on the table or slope")] = 0,
    incline_deg: Annotated[float | None, Field(ge=0, lt=90)] = None,
    angle_1_deg: Annotated[float | None, Field(gt=0, le=90, description="two_ropes: rope 1 "
                                               "angle above horizontal")] = None,
    angle_2_deg: Annotated[float | None, Field(gt=0, le=90)] = None,
    speed: Annotated[float | None, Field(ge=0, le=1e6, description="m/s for circular motion")] = None,
    radius: Annotated[float | None, Field(gt=0, le=1e6, description="String length, m")] = None,
    gravity: Annotated[float, Field(gt=0, le=1e3)] = G0,
) -> dict:
    """Tension in a rope, string or cable for the standard setups: a hanging mass at rest
    or in an accelerating elevator T = m(g + a), an Atwood machine, a block on a table or an
    incline pulled over a pulley by a hanging mass (with friction), a weight held by two
    ropes at angles, and a mass swung in a circle; with the acceleration."""
    g = gravity
    m1 = mass_1
    out: dict = {"setup": setup}
    if setup == "hanging":
        t = m1 * (g + acceleration)
        out.update({"tension_n": _r(t), "weight_n": _r(m1 * g),
                    "apparent_weight_ratio": _r(t / (m1 * g))})
        if t < 0:
            out["note"] = "negative tension: the rope would go slack (falling faster than g)"
        return out
    if setup == "two_ropes":
        if angle_1_deg is None or angle_2_deg is None:
            raise ToolError("invalid_input", "give angle_1_deg and angle_2_deg")
        w = m1 * g
        a1, a2 = math.radians(angle_1_deg), math.radians(angle_2_deg)
        den = math.sin(a1 + a2)
        if den <= 1e-12:
            raise ToolError("infeasible", "both ropes horizontal: they cannot hold a weight")
        t1 = w * math.cos(a2) / den
        t2 = w * math.cos(a1) / den
        out.update({"weight_n": _r(w), "tension_1_n": _r(t1), "tension_2_n": _r(t2)})
        return out
    if setup in ("swing_bottom", "vertical_circle_top"):
        if speed is None or radius is None:
            raise ToolError("invalid_input", "give speed and radius")
        fc = m1 * speed ** 2 / radius
        t = fc + m1 * g if setup == "swing_bottom" else fc - m1 * g
        out.update({"tension_n": _r(t), "centripetal_force_n": _r(fc)})
        if setup == "vertical_circle_top":
            out["minimum_speed_at_top_m_s"] = _r(math.sqrt(g * radius))
            if t < 0:
                out["note"] = "too slow: the string goes slack at the top"
        return out
    if mass_2 is None:
        raise ToolError("invalid_input", "give mass_2")
    m2 = mass_2
    if setup == "atwood":
        a = (m2 - m1) * g / (m1 + m2)
        t = 2 * m1 * m2 * g / (m1 + m2)
        out.update({"acceleration_m_s2": _r(abs(a)),
                    "heavier_side": "mass_2" if m2 > m1 else "mass_1" if m1 > m2 else "balanced",
                    "tension_n": _r(t)})
        return out
    th = math.radians(incline_deg or 0) if setup == "incline_pulley" else 0.0
    if setup == "incline_pulley" and incline_deg is None:
        raise ToolError("invalid_input", "give incline_deg")
    mu = friction_coefficient
    # positive direction: hanging mass moves down, block moves up the slope (or along the table)
    drive = m2 * g - m1 * g * math.sin(th)
    fric = mu * m1 * g * math.cos(th)
    if abs(drive) <= fric:
        out.update({"moves": False, "acceleration_m_s2": 0.0, "tension_n": _r(m2 * g),
                    "note": "friction (if static friction is at least as large) holds the system "
                    "at rest; tension equals the hanging weight"})
        return out
    sign = 1 if drive > 0 else -1
    a = (drive - sign * fric) / (m1 + m2)
    t = m2 * (g - a)
    out.update({"moves": True, "acceleration_m_s2": _r(abs(a)),
                "direction": "hanging mass descends" if a > 0 else "block slides down the slope, "
                "hanging mass rises", "tension_n": _r(t)})
    return out
