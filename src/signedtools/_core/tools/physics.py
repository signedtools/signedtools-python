# Copied from the SignedTools service by dev/sync_core.py: do not edit here.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Physics: projectiles, collisions, energy and work, circular motion, pendulums (exact large
amplitude period), springs, gravitation and orbits, Doppler shifts, refraction, thin lenses
and mirrors, special relativity, RLC circuits, Coulomb's law, buoyancy and hydrostatic
pressure, inclined planes, black-body radiation, Carnot efficiency, radioactive decay and
CODATA physical constants. SI units; results rounded to 10 significant digits."""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import Field

from signedtools._core.errors import ToolError
from signedtools._core.registry import tool

G0 = 9.80665                  # standard gravity, exact
C = 299792458.0               # m/s, exact
G = 6.67430e-11               # CODATA 2018/2022
K_E = 8.9875517862e9          # 1/(4 pi eps0), CODATA 2022
SIGMA = 5.670374419e-8        # Stefan-Boltzmann, exact (derived from exact h, c, k)
WIEN_B = 2.897771955e-3       # m K, exact-derived
H = 6.62607015e-34
K_B = 1.380649e-23
# GM in m^3/s^2 (IAU 2015 / JPL DE440) and equatorial radius in m
BODIES = {"earth": (3.986004418e14, 6.3781e6), "moon": (4.9028001e12, 1.7374e6),
          "sun": (1.32712440018e20, 6.957e8), "mars": (4.282837e13, 3.3962e6),
          "jupiter": (1.26686534e17, 7.1492e7), "venus": (3.24858592e14, 6.0518e6),
          "mercury": (2.2031868e13, 2.4405e6), "saturn": (3.7931206e16, 6.0268e7)}
Pos = Annotated[float, Field(gt=0)]
OptPos = Annotated[float | None, Field(gt=0)]


def _r(x: float, sig: int = 10) -> float:
    if not math.isfinite(x):
        raise ToolError("non_finite", "the result is not a finite number")
    v = float(f"{x:.{sig}g}")
    return 0.0 if v == 0 else v


@tool("physics.projectile")
def projectile(
    speed: Annotated[float, Field(gt=0, description="Launch speed, m/s")],
    angle_deg: Annotated[float, Field(ge=-90, le=90, description="Above the horizontal")],
    height: Annotated[float, Field(ge=0, description="Launch height above the landing "
                                   "level, m")] = 0,
    gravity: Pos = G0,
    at_distance: Annotated[float | None, Field(ge=0, description="Also the height and time "
                                               "at this horizontal distance")] = None,
) -> dict:
    """Projectile motion without air resistance (how far a thrown ball or launched object
    goes): time of flight, range, maximum height, impact speed and angle, from launch speed,
    angle and height; optionally the height at a given distance."""
    t = math.radians(angle_deg)
    vx, vy = speed * math.cos(t), speed * math.sin(t)
    tf = (vy + math.sqrt(vy * vy + 2 * gravity * height)) / gravity
    rng = vx * tf
    apex = height + max(vy, 0) ** 2 / (2 * gravity)
    vyi = vy - gravity * tf
    out = {"time_of_flight_s": _r(tf), "range_m": _r(rng), "max_height_m": _r(apex),
           "time_to_apex_s": _r(max(vy, 0) / gravity), "impact_speed_ms": _r(math.hypot(vx, vyi)),
           "impact_angle_deg": _r(math.degrees(math.atan2(-vyi, vx)))}
    if at_distance is not None:
        if vx <= 0:
            raise ToolError("invalid_input", "a vertical launch has no horizontal distance")
        ta = at_distance / vx
        out["at_distance"] = {"time_s": _r(ta), "height_m": _r(height + vy * ta -
                                                               gravity * ta * ta / 2)}
    return out


@tool("physics.collision")
def collision(
    m1: Pos, v1: float, m2: Pos, v2: float,
    kind: Annotated[Literal["elastic", "perfectly_inelastic", "restitution"], Field()]
    = "elastic",
    restitution: Annotated[float | None, Field(ge=0, le=1, description="Coefficient e for "
                                               "kind 'restitution'")] = None,
) -> dict:
    """One-dimensional collision of two bodies: final velocities for elastic, perfectly
    inelastic (stick together) or partially elastic (coefficient of restitution) collisions,
    with momentum and the kinetic energy lost."""
    e = {"elastic": 1.0, "perfectly_inelastic": 0.0}.get(kind, restitution)
    if e is None:
        raise ToolError("invalid_input", "kind 'restitution' needs restitution")
    p = m1 * v1 + m2 * v2
    u1 = (p + m2 * e * (v2 - v1)) / (m1 + m2)
    u2 = (p + m1 * e * (v1 - v2)) / (m1 + m2)
    ke0 = (m1 * v1 * v1 + m2 * v2 * v2) / 2
    ke1 = (m1 * u1 * u1 + m2 * u2 * u2) / 2
    return {"v1_final": _r(u1), "v2_final": _r(u2), "momentum": _r(p),
            "kinetic_energy_before": _r(ke0), "kinetic_energy_after": _r(ke1),
            "energy_lost": _r(ke0 - ke1)}


@tool("physics.energy")
def energy(
    mass: Pos,
    velocity: Annotated[float, Field(description="m/s")] = 0,
    height: Annotated[float, Field(description="m above the reference")] = 0,
    gravity: Pos = G0,
    spring_k: Annotated[float | None, Field(gt=0, description="N/m")] = None,
    spring_x: Annotated[float | None, Field(description="Compression or stretch, m")] = None,
) -> dict:
    """Kinetic energy of a moving object (mass in kg, speed in m/s) and other mechanical
    energy: kinetic ½mv², gravitational potential mgh, elastic ½kx², the total,
    the speed equivalent of the total, and the momentum."""
    ke = mass * velocity ** 2 / 2
    pe = mass * gravity * height
    se = spring_k * spring_x ** 2 / 2 if spring_k is not None and spring_x is not None else 0
    tot = ke + pe + se
    return {"kinetic_j": _r(ke), "potential_j": _r(pe), "elastic_j": _r(se), "total_j": _r(tot),
            "momentum_kg_ms": _r(mass * velocity),
            "speed_if_all_kinetic_ms": _r(math.sqrt(2 * tot / mass)) if tot >= 0 else None}


@tool("physics.work_power")
def work_power(
    force_n: float, distance_m: float,
    angle_deg: Annotated[float, Field(description="Between force and motion")] = 0,
    time_s: OptPos = None,
) -> dict:
    """Work W = F·d·cos(θ), and the average power W/t when the time is given (also in
    horsepower)."""
    w = force_n * distance_m * math.cos(math.radians(angle_deg))
    out = {"work_j": _r(w)}
    if time_s:
        out["power_w"] = _r(w / time_s)
        out["power_hp"] = _r(w / time_s / 745.69987158227022)
    return out


@tool("physics.circular_motion")
def circular_motion(
    radius_m: OptPos = None, speed_ms: OptPos = None, period_s: OptPos = None,
    mass_kg: OptPos = None,
) -> dict:
    """Uniform circular motion from two of radius, speed and period: angular velocity,
    frequency, rpm, centripetal acceleration (in g too) and, with a mass, centripetal
    force."""
    known = sum(v is not None for v in (radius_m, speed_ms, period_s))
    if known != 2:
        raise ToolError("invalid_input", "give two of radius_m, speed_ms, period_s")
    r, v, T = radius_m, speed_ms, period_s
    if r is None:
        r = v * T / (2 * math.pi)
    elif v is None:
        v = 2 * math.pi * r / T
    else:
        T = 2 * math.pi * r / v
    a = v * v / r
    out = {"radius_m": _r(r), "speed_ms": _r(v), "period_s": _r(T), "frequency_hz": _r(1 / T),
           "rpm": _r(60 / T), "angular_velocity_rad_s": _r(2 * math.pi / T),
           "centripetal_acceleration_ms2": _r(a), "acceleration_g": _r(a / G0)}
    if mass_kg:
        out["centripetal_force_n"] = _r(mass_kg * a)
    return out


@tool("physics.pendulum", rules=("mpmath",))
def pendulum(
    length_m: OptPos = None, period_s: OptPos = None,
    amplitude_deg: Annotated[float, Field(gt=0, lt=180)] = 5,
    gravity: Pos = G0,
) -> dict:
    """Simple pendulum: period from length (or the length for a period), both by the
    small-angle formula 2π√(L/g) and exactly for the given amplitude with the complete
    elliptic integral, T = 4√(L/g)·K(sin²(θ/2))."""
    from mpmath import ellipk

    corr = float(2 / math.pi * ellipk(math.sin(math.radians(amplitude_deg) / 2) ** 2))
    if (length_m is None) == (period_s is None):
        raise ToolError("invalid_input", "give length_m or period_s")
    if length_m is None:
        length_m = gravity * (period_s / (2 * math.pi * corr)) ** 2
    t0 = 2 * math.pi * math.sqrt(length_m / gravity)
    return {"length_m": _r(length_m), "period_small_angle_s": _r(t0),
            "period_exact_s": _r(t0 * corr), "correction_factor": _r(corr),
            "frequency_hz": _r(1 / (t0 * corr)),
            "max_speed_ms": _r(math.sqrt(2 * gravity * length_m *
                                         (1 - math.cos(math.radians(amplitude_deg)))))}


@tool("physics.spring_oscillator")
def spring_oscillator(spring_k: Annotated[float, Field(gt=0, description="N/m")],
                      mass_kg: Pos,
                      amplitude_m: Annotated[float, Field(ge=0)] = 0,
                      damping: Annotated[float, Field(ge=0, description="Damping coefficient "
                                                      "b, kg/s")] = 0) -> dict:
    """Mass on a spring (simple harmonic motion): angular frequency, period, frequency, and
    for an amplitude the maximum speed, acceleration and energy; with damping, the damping
    ratio, regime and damped frequency."""
    w0 = math.sqrt(spring_k / mass_kg)
    out = {"angular_frequency_rad_s": _r(w0), "period_s": _r(2 * math.pi / w0),
           "frequency_hz": _r(w0 / (2 * math.pi)), "max_speed_ms": _r(w0 * amplitude_m),
           "max_acceleration_ms2": _r(w0 * w0 * amplitude_m),
           "energy_j": _r(spring_k * amplitude_m ** 2 / 2)}
    if damping:
        z = damping / (2 * math.sqrt(spring_k * mass_kg))
        out["damping_ratio"] = _r(z)
        out["regime"] = "underdamped" if z < 1 else "critically damped" if z == 1 else \
            "overdamped"
        if z < 1:
            out["damped_frequency_hz"] = _r(w0 * math.sqrt(1 - z * z) / (2 * math.pi))
    return out


@tool("physics.gravitation")
def gravitation(
    mass1_kg: Pos,
    distance_m: Pos,
    mass2_kg: Annotated[float, Field(gt=0, description="Use 1 for the field strength")] = 1,
) -> dict:
    """Newton's law of gravitation F = G m1 m2 / r²: the force between two masses, the field
    strength g of mass 1 at that distance, and the potential energy."""
    f = G * mass1_kg * mass2_kg / distance_m ** 2
    return {"force_n": _r(f), "field_strength_ms2": _r(G * mass1_kg / distance_m ** 2),
            "potential_energy_j": _r(-G * mass1_kg * mass2_kg / distance_m),
            "escape_velocity_ms": _r(math.sqrt(2 * G * mass1_kg / distance_m)), "G": G}


@tool("physics.orbit")
def orbit(
    body: Annotated[Literal[tuple(BODIES)] | None, Field(description="Central body; or give "
                                                         "central_mass_kg")] = "earth",
    central_mass_kg: OptPos = None,
    altitude_m: Annotated[float | None, Field(ge=0, description="Above the surface (needs "
                                              "a named body)")] = None,
    radius_m: OptPos = None,
    period_s: OptPos = None,
) -> dict:
    """Circular orbit by Kepler's third law: from the altitude, orbital radius or period get
    the others, the orbital speed and the escape velocity; e.g. geostationary altitude from a
    sidereal day."""
    if central_mass_kg is not None:
        mu, req = G * central_mass_kg, None
    elif body:
        mu, req = BODIES[body]
    else:
        raise ToolError("invalid_input", "give a body or central_mass_kg")
    given = sum(v is not None for v in (altitude_m, radius_m, period_s))
    if given != 1:
        raise ToolError("invalid_input", "give one of altitude_m, radius_m, period_s")
    if altitude_m is not None:
        if req is None:
            raise ToolError("invalid_input", "altitude needs a named body")
        r = req + altitude_m
    elif radius_m is not None:
        r = radius_m
    else:
        r = (mu * (period_s / (2 * math.pi)) ** 2) ** (1 / 3)
    T = 2 * math.pi * math.sqrt(r ** 3 / mu)
    out = {"radius_m": _r(r), "period_s": _r(T), "period_h": _r(T / 3600),
           "orbital_speed_ms": _r(math.sqrt(mu / r)),
           "escape_velocity_ms": _r(math.sqrt(2 * mu / r)), "mu_m3_s2": mu}
    if req is not None:
        out["altitude_m"] = _r(r - req)
        out["surface_gravity_ms2"] = _r(mu / req ** 2)
    return out


@tool("physics.doppler")
def doppler(
    frequency_hz: Pos,
    source_speed_ms: Annotated[float, Field(ge=0)] = 0,
    observer_speed_ms: Annotated[float, Field(ge=0)] = 0,
    approaching: Annotated[bool, Field(description="Moving toward each other")] = True,
    wave_speed_ms: Annotated[float, Field(gt=0, description="343 m/s for sound in air at "
                                          "20 °C")] = 343,
    light: Annotated[bool, Field(description="Relativistic Doppler for light; "
                                 "source_speed_ms is the relative speed")] = False,
) -> dict:
    """Doppler effect: the pitch (observed frequency) of a sound whose source or listener
    moves, like a passing train horn, or
    the relativistic shift for light (with redshift z)."""
    if light:
        b = source_speed_ms / C
        if b >= 1:
            raise ToolError("out_of_range", "the speed must be below c")
        f = frequency_hz * math.sqrt((1 + b) / (1 - b)) if approaching else \
            frequency_hz * math.sqrt((1 - b) / (1 + b))
        return {"observed_hz": _r(f), "redshift_z": _r(frequency_hz / f - 1),
                "ratio": _r(f / frequency_hz)}
    if source_speed_ms >= wave_speed_ms:
        raise ToolError("out_of_range", "the source is at or above the wave speed (shock wave)")
    s = 1 if approaching else -1
    f = frequency_hz * (wave_speed_ms + s * observer_speed_ms) / (wave_speed_ms -
                                                                  s * source_speed_ms)
    return {"observed_hz": _r(f), "shift_hz": _r(f - frequency_hz),
            "ratio": _r(f / frequency_hz)}


@tool("physics.refraction")
def refraction(
    n1: Annotated[float, Field(ge=1, description="Refractive index of the first medium "
                               "(air 1.000293, water 1.333, glass 1.5)")],
    n2: Annotated[float, Field(ge=1)],
    incidence_deg: Annotated[float, Field(ge=0, lt=90)],
) -> dict:
    """Snell's law of refraction n1 sin θ1 = n2 sin θ2: the refraction angle, total internal reflection and
    the critical angle, Brewster's angle, and the Fresnel reflectance for unpolarized light."""
    t1 = math.radians(incidence_deg)
    s = n1 / n2 * math.sin(t1)
    out = {"critical_angle_deg": _r(math.degrees(math.asin(n2 / n1))) if n1 > n2 else None,
           "brewster_angle_deg": _r(math.degrees(math.atan(n2 / n1)))}
    if s > 1:
        out.update({"total_internal_reflection": True, "refraction_angle_deg": None,
                    "reflectance": 1.0})
        return out
    t2 = math.asin(s)
    c1, c2 = math.cos(t1), math.cos(t2)
    rs = ((n1 * c1 - n2 * c2) / (n1 * c1 + n2 * c2)) ** 2
    rp = ((n1 * c2 - n2 * c1) / (n1 * c2 + n2 * c1)) ** 2
    out.update({"total_internal_reflection": False, "refraction_angle_deg":
                _r(math.degrees(t2)), "reflectance": _r((rs + rp) / 2),
                "transmittance": _r(1 - (rs + rp) / 2)})
    return out


@tool("physics.thin_lens")
def thin_lens(
    focal_length: Annotated[float | None, Field(description="Positive for converging lenses "
                                                "and concave mirrors")] = None,
    object_distance: Annotated[float | None, Field(gt=0)] = None,
    image_distance: Annotated[float | None, Field(description="Positive for a real image")]
    = None,
    object_height: Annotated[float | None, Field(description="For the image height")] = None,
) -> dict:
    """Thin lens / mirror equation 1/f = 1/d_o + 1/d_i: give two of focal length, object
    distance and image distance; get the third, the magnification, and whether the image is
    real or virtual, upright or inverted."""
    vals = [focal_length, object_distance, image_distance]
    if sum(v is not None for v in vals) != 2:
        raise ToolError("invalid_input", "give two of focal_length, object_distance, "
                        "image_distance")
    f, do, di = vals
    try:
        if f is None:
            f = 1 / (1 / do + 1 / di)
        elif di is None:
            di = 1 / (1 / f - 1 / do)
        else:
            do = 1 / (1 / f - 1 / di)
    except ZeroDivisionError:
        return {"focal_length": focal_length, "image_distance": None,
                "note": "the object is at the focal point; the image is at infinity"}
    m = -di / do
    out = {"focal_length": _r(f), "object_distance": _r(do), "image_distance": _r(di),
           "magnification": _r(m), "image": "real" if di > 0 else "virtual",
           "orientation": "inverted" if m < 0 else "upright", "power_diopters":
           _r(1 / f) if f else None}
    if object_height is not None:
        out["image_height"] = _r(m * object_height)
    return out


@tool("physics.relativity")
def relativity(
    speed_ms: Annotated[float | None, Field(ge=0)] = None,
    fraction_of_c: Annotated[float | None, Field(ge=0, lt=1)] = None,
    rest_mass_kg: OptPos = None,
    proper_time_s: OptPos = None,
    proper_length_m: OptPos = None,
) -> dict:
    """Special relativity at a speed: the Lorentz factor γ, time dilation, length contraction,
    and with a rest mass the relativistic momentum, total and kinetic energy."""
    if (speed_ms is None) == (fraction_of_c is None):
        raise ToolError("invalid_input", "give speed_ms or fraction_of_c")
    b = fraction_of_c if fraction_of_c is not None else speed_ms / C
    if b >= 1:
        raise ToolError("out_of_range", "the speed must be below c")
    root = math.sqrt(1 - b * b)
    g = 1 / root
    # gamma - 1 written so it doesn't cancel to noise at everyday speeds
    g1 = b * b / (root * (1 + root))
    out = {"beta": _r(b), "gamma": _r(g, 12), "speed_ms": _r(b * C)}
    if proper_time_s:
        out["dilated_time_s"] = _r(g * proper_time_s)
    if proper_length_m:
        out["contracted_length_m"] = _r(proper_length_m / g)
    if rest_mass_kg:
        e0 = rest_mass_kg * C * C
        out.update({"rest_energy_j": _r(e0), "total_energy_j": _r(g * e0),
                    "kinetic_energy_j": _r(g1 * e0), "momentum_kg_ms":
                    _r(g * rest_mass_kg * b * C)})
    return out


@tool("physics.rlc_circuit")
def rlc_circuit(
    resistance_ohm: Annotated[float, Field(ge=0)],
    inductance_h: Pos,
    capacitance_f: Pos,
    frequency_hz: OptPos = None,
    configuration: Annotated[Literal["series", "parallel"], Field()] = "series",
) -> dict:
    """RLC circuit: resonant frequency 1/(2π√(LC)), quality factor, bandwidth and damping;
    and at a given frequency the reactances, impedance magnitude and phase angle."""
    w0 = 1 / math.sqrt(inductance_h * capacitance_f)
    f0 = w0 / (2 * math.pi)
    R = resistance_ohm
    if configuration == "series":
        q = (1 / R) * math.sqrt(inductance_h / capacitance_f) if R else math.inf
    else:
        q = R * math.sqrt(capacitance_f / inductance_h) if R else 0.0
    out = {"resonant_frequency_hz": _r(f0), "angular_resonance_rad_s": _r(w0),
           "quality_factor": _r(q) if math.isfinite(q) else None,
           "bandwidth_hz": _r(f0 / q) if q and math.isfinite(q) else None,
           "characteristic_impedance_ohm": _r(math.sqrt(inductance_h / capacitance_f))}
    if frequency_hz:
        w = 2 * math.pi * frequency_hz
        xl, xc = w * inductance_h, 1 / (w * capacitance_f)
        if configuration == "series":
            z = complex(R, xl - xc)
        else:
            y = (1 / R if R else 0) + 1j * (w * capacitance_f - 1 / (w * inductance_h))
            z = 1 / y if y else complex(math.inf)
        out.update({"inductive_reactance_ohm": _r(xl), "capacitive_reactance_ohm": _r(xc),
                    "impedance_ohm": _r(abs(z)), "phase_deg": _r(math.degrees(
                        math.atan2(z.imag, z.real)))})
    return out


@tool("physics.coulomb")
def coulomb(charge1_c: float, distance_m: Pos,
            charge2_c: Annotated[float, Field(description="Use 1 for the field")] = 1) -> dict:
    """Coulomb's law F = k q1 q2 / r² (vacuum): the electrostatic force between two point
    charges (attractive or repulsive), the electric field and potential of charge 1 at that distance, and the
    potential energy."""
    f = K_E * charge1_c * charge2_c / distance_m ** 2
    return {"force_n": _r(f), "direction": "repulsive" if f > 0 else "attractive" if f < 0
            else "none", "field_n_per_c": _r(K_E * charge1_c / distance_m ** 2),
            "potential_v": _r(K_E * charge1_c / distance_m),
            "potential_energy_j": _r(K_E * charge1_c * charge2_c / distance_m)}


@tool("physics.buoyancy")
def buoyancy(
    object_volume_m3: Pos,
    fluid_density: Annotated[float, Field(gt=0, description="kg/m³; fresh water 998, sea "
                                          "water 1025")] = 998,
    object_density: OptPos = None,
    gravity: Pos = G0,
    depth_m: Annotated[float | None, Field(ge=0, description="Also the hydrostatic "
                                           "pressure at this depth")] = None,
) -> dict:
    """Archimedes' principle: buoyant force on a submerged volume, whether an object of a
    given density floats and what fraction sits below the surface, its apparent weight, and
    hydrostatic pressure ρgh at a depth."""
    fb = fluid_density * gravity * object_volume_m3
    out = {"buoyant_force_n": _r(fb), "displaced_mass_kg": _r(fluid_density *
                                                                object_volume_m3)}
    if object_density:
        w = object_density * gravity * object_volume_m3
        floats = object_density < fluid_density
        out.update({"weight_n": _r(w), "floats": floats,
                    "fraction_submerged": _r(object_density / fluid_density) if floats else 1.0,
                    "apparent_weight_submerged_n": _r(w - fb)})
    if depth_m is not None:
        out["gauge_pressure_pa"] = _r(fluid_density * gravity * depth_m)
        out["absolute_pressure_pa"] = _r(101325 + fluid_density * gravity * depth_m)
    return out


@tool("physics.inclined_plane")
def inclined_plane(
    mass_kg: Pos,
    angle_deg: Annotated[float, Field(ge=0, lt=90)],
    static_friction: Annotated[float, Field(ge=0)] = 0,
    kinetic_friction: Annotated[float, Field(ge=0)] = 0,
    length_m: Annotated[float | None, Field(gt=0, description="Slope length, for the time "
                                            "and speed at the bottom")] = None,
    gravity: Pos = G0,
) -> dict:
    """Block on an inclined plane: weight components, normal force, whether it slides
    (friction), its acceleration, and from rest the time and speed at the bottom of a slope."""
    t = math.radians(angle_deg)
    w = mass_kg * gravity
    par, perp = w * math.sin(t), w * math.cos(t)
    slides = math.tan(t) > static_friction
    a = gravity * (math.sin(t) - kinetic_friction * math.cos(t)) if slides else 0.0
    a = max(a, 0.0)
    out = {"normal_force_n": _r(perp), "parallel_force_n": _r(par), "slides": slides,
           "acceleration_ms2": _r(a), "friction_force_n": _r(kinetic_friction * perp if slides
                                                            else par),
           "angle_of_repose_deg": _r(math.degrees(math.atan(static_friction)))}
    if length_m and a > 0:
        out["time_to_bottom_s"] = _r(math.sqrt(2 * length_m / a))
        out["speed_at_bottom_ms"] = _r(math.sqrt(2 * a * length_m))
    return out


@tool("physics.blackbody")
def blackbody(
    temperature_k: Pos,
    area_m2: Annotated[float | None, Field(gt=0, description="Radiating area, for total "
                                           "power")] = None,
    emissivity: Annotated[float, Field(gt=0, le=1)] = 1,
    wavelength_nm: Annotated[float | None, Field(gt=0, description="Spectral radiance at "
                                                 "this wavelength")] = None,
) -> dict:
    """Black-body radiation: Wien's peak wavelength, the Stefan-Boltzmann radiant exitance
    εσT⁴ and total power for an area, and Planck's spectral radiance at a wavelength."""
    flux = emissivity * SIGMA * temperature_k ** 4
    out = {"peak_wavelength_nm": _r(WIEN_B / temperature_k * 1e9),
           "radiant_exitance_w_m2": _r(flux)}
    if area_m2:
        out["power_w"] = _r(flux * area_m2)
    if wavelength_nm:
        lam = wavelength_nm * 1e-9
        x = H * C / (lam * K_B * temperature_k)
        b = 2 * H * C * C / lam ** 5 / math.expm1(x) if x < 700 else 0.0
        out["spectral_radiance_w_sr_m3"] = _r(b * emissivity)
    return out


@tool("physics.carnot")
def carnot(hot_k: Pos, cold_k: Pos,
           heat_in_j: Annotated[float | None, Field(gt=0)] = None) -> dict:
    """Carnot limits between two reservoirs: maximum heat-engine efficiency 1 - Tc/Th, and
    the best refrigerator and heat-pump coefficients of performance; with heat input, the
    maximum work."""
    if cold_k >= hot_k:
        raise ToolError("invalid_input", "the hot reservoir must be hotter than the cold one")
    eff = 1 - cold_k / hot_k
    out = {"efficiency": _r(eff), "efficiency_percent": _r(100 * eff),
           "cop_refrigerator": _r(cold_k / (hot_k - cold_k)),
           "cop_heat_pump": _r(hot_k / (hot_k - cold_k))}
    if heat_in_j:
        out["max_work_j"] = _r(eff * heat_in_j)
        out["heat_rejected_j"] = _r((1 - eff) * heat_in_j)
    return out


@tool("physics.radioactive_decay")
def radioactive_decay(
    half_life: Annotated[float, Field(gt=0, description="Any time unit")],
    time: Annotated[float | None, Field(ge=0, description="Same unit as the half-life")]
    = None,
    initial_amount: Annotated[float, Field(gt=0)] = 1,
    remaining_amount: Annotated[float | None, Field(gt=0, description="Or: the time to decay "
                                                    "to this amount")] = None,
) -> dict:
    """Radioactive (or any first-order) decay N = N0 (1/2)^(t / t½): the amount left after a
    time, the time to reach an amount (as in carbon dating), the decay constant and the mean
    lifetime."""
    lam = math.log(2) / half_life
    out = {"decay_constant": _r(lam), "mean_lifetime": _r(1 / lam)}
    if time is not None:
        n = initial_amount * 0.5 ** (time / half_life)
        out.update({"remaining": _r(n), "fraction_remaining": _r(n / initial_amount),
                    "half_lives": _r(time / half_life)})
    if remaining_amount is not None:
        if remaining_amount > initial_amount:
            raise ToolError("invalid_input", "the remaining amount exceeds the initial amount")
        out["time_to_remaining"] = _r(half_life * math.log2(initial_amount / remaining_amount))
    if time is None and remaining_amount is None:
        raise ToolError("invalid_input", "give time or remaining_amount")
    return out


@tool("physics.constant", rules=("stats",))
def constant(name: Annotated[str, Field(min_length=2, max_length=80, description="e.g. "
                                        "'Planck', 'electron mass', 'Avogadro', 'Rydberg'")]
             ) -> dict:
    """Look up a physical constant in CODATA (as shipped with scipy.constants): value, unit
    and standard uncertainty, by full or partial name; several matches are listed."""
    from scipy import constants as sc

    q = " ".join(name.lower().split())
    data = sc.physical_constants
    exact = [k for k in data if k == q]
    hits = exact or sorted((k for k in data if q in k), key=lambda k: (len(k), k))
    if not hits:
        words = q.split()
        hits = sorted((k for k in data if all(w in k for w in words)), key=lambda k: (len(k), k))
    if not hits:
        raise ToolError("not_found", f"no CODATA constant matches {name!r}")
    rows = [{"name": k, "value": data[k][0], "unit": data[k][1], "uncertainty": data[k][2],
             "exact": data[k][2] == 0} for k in hits[:15]]
    return {"best": rows[0], "matches": rows, "count": len(hits)}
