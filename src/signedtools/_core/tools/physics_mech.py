# Copied from the SignedTools service by dev/sync_core.py: do not edit here.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Physics: rotation and moments of inertia, impulse, air drag and terminal velocity, rockets,
elliptical orbits and Hohmann transfers, damped and driven oscillators, Bernoulli and
viscous flow, ideal-gas processes and air-standard cycles, kinetic theory of gases, thermal
expansion and Newton's law of cooling. SI units throughout; results to 10 significant
digits. Standard textbook relations (Halliday-Resnick, Serway, Young-Freedman)."""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import Field

from signedtools._core.errors import ToolError
from signedtools._core.registry import tool
from signedtools._core.tools.physics import BODIES, G, G0, K_B, _r

Pos = Annotated[float, Field(gt=0, le=1e30)]
OptPos = Annotated[float | None, Field(gt=0, le=1e30)]
R_GAS = 8.314462618           # J/(mol K), exact (N_A k)
N_A = 6.02214076e23
AMU = 1.66053906892e-27       # kg, CODATA 2022


def _need(**kw) -> None:
    missing = [k for k, v in kw.items() if v is None]
    if missing:
        raise ToolError("invalid_input", "give " + ", ".join(missing))


# --------------------------------------------------------------------------- rotation

_SHAPES = {
    "point_mass": ("m r²", lambda m, r, r2, a, b: m * r * r),
    "thin_rod_center": ("m L² / 12 (length = a)", lambda m, r, r2, a, b: m * a * a / 12),
    "thin_rod_end": ("m L² / 3 (length = a)", lambda m, r, r2, a, b: m * a * a / 3),
    "solid_cylinder": ("m r² / 2 (disk, about its axis)", lambda m, r, r2, a, b: m * r * r / 2),
    "hoop": ("m r² (thin ring or thin-walled tube, about its axis)",
             lambda m, r, r2, a, b: m * r * r),
    "thick_cylinder": ("m (r² + r2²) / 2 (tube, inner r2)",
                       lambda m, r, r2, a, b: m * (r * r + r2 * r2) / 2),
    "solid_cylinder_diameter": ("m r² / 4 + m L² / 12 (about a diameter through the center, "
                                "length = a)", lambda m, r, r2, a, b: m * r * r / 4 + m * a * a / 12),
    "solid_sphere": ("2 m r² / 5", lambda m, r, r2, a, b: 0.4 * m * r * r),
    "spherical_shell": ("2 m r² / 3 (thin)", lambda m, r, r2, a, b: 2 * m * r * r / 3),
    "thick_spherical_shell": ("2 m (r⁵ - r2⁵) / (5 (r³ - r2³))",
                              lambda m, r, r2, a, b: 0.4 * m * (r ** 5 - r2 ** 5) / (r ** 3 - r2 ** 3)),
    "rectangular_plate": ("m (a² + b²) / 12 (about the perpendicular axis through the center)",
                          lambda m, r, r2, a, b: m * (a * a + b * b) / 12),
    "rectangular_plate_edge_axis": ("m a² / 3 (axis along edge b)",
                                    lambda m, r, r2, a, b: m * a * a / 3),
}


@tool("physics.moment_of_inertia")
def moment_of_inertia(
    shape: Annotated[Literal[tuple(_SHAPES)], Field(  # type: ignore[valid-type]
        description="Body and axis")],
    mass: Annotated[float, Field(gt=0, le=1e30, description="kg")],
    radius: Annotated[float | None, Field(ge=1e-9, le=1e12, description="Outer radius r, m")] = None,
    inner_radius: Annotated[float | None, Field(ge=0, le=1e12, description="Inner radius r2, m "
                                                "(thick cylinder or shell)")] = None,
    length_a: Annotated[float | None, Field(gt=0, le=1e12, description="Length (rod) or side a, m")] = None,
    side_b: Annotated[float | None, Field(gt=0, le=1e12, description="Side b, m")] = None,
    axis_offset: Annotated[float, Field(ge=0, le=1e12, description="Distance from the center "
                                        "of mass to a parallel axis (parallel-axis theorem), m")] = 0,
    angular_velocity: Annotated[float | None, Field(ge=-1e9, le=1e9, description="rad/s, for "
                                                    "rotational kinetic energy and angular "
                                                    "momentum")] = None,
    rpm: Annotated[float | None, Field(ge=-1e9, le=1e9, description="Or the speed in rpm")] = None,
    torque: Annotated[float | None, Field(ge=-1e15, le=1e15, description="N m, for the angular "
                                          "acceleration τ = I α")] = None,
    incline_deg: Annotated[float | None, Field(gt=0, lt=90, description="Rolling without "
                                               "slipping down an incline at this angle")] = None,
    drop_height: Annotated[float | None, Field(gt=0, le=1e6, description="Height the rolling body "
                                               "descends, m")] = None,
) -> dict:
    """Moment of inertia of common shapes (rod, disk, hoop, sphere, shell, plate) with the
    parallel-axis theorem, then rotational dynamics: rotational kinetic energy ½Iω²,
    angular momentum Iω, angular acceleration from a torque (τ = Iα), and rolling without
    slipping down an incline (acceleration, speed at the bottom, friction needed)."""
    formula, fn = _SHAPES[shape]
    needs_r = shape in ("point_mass", "solid_cylinder", "hoop", "thick_cylinder", "solid_sphere",
                        "spherical_shell", "thick_spherical_shell", "solid_cylinder_diameter")
    if needs_r:
        _need(radius=radius)
    if shape in ("thick_cylinder", "thick_spherical_shell"):
        _need(inner_radius=inner_radius)
        if inner_radius >= radius:
            raise ToolError("invalid_input", "inner_radius must be less than radius")
    if shape.startswith(("thin_rod", "rectangular", "solid_cylinder_diameter")):
        _need(length_a=length_a)
    if shape == "rectangular_plate":
        _need(side_b=side_b)
    i_cm = fn(mass, radius or 0, inner_radius or 0, length_a or 0, side_b or 0)
    i = i_cm + mass * axis_offset ** 2
    out = {"shape": shape, "formula": formula, "moment_of_inertia_cm": _r(i_cm),
           "moment_of_inertia": _r(i), "unit": "kg m²"}
    if axis_offset:
        out["parallel_axis"] = f"I = I_cm + m d² with d = {axis_offset:g} m"
    if radius:
        out["radius_of_gyration"] = _r(math.sqrt(i / mass))
        out["i_over_m_r2"] = _r(i / (mass * radius * radius))
    w = angular_velocity if angular_velocity is not None else (
        rpm * 2 * math.pi / 60 if rpm is not None else None)
    if w is not None:
        out["angular_velocity_rad_s"] = _r(w)
        out["rotational_kinetic_energy_j"] = _r(0.5 * i * w * w)
        out["angular_momentum"] = _r(i * w)
    if torque is not None:
        out["angular_acceleration_rad_s2"] = _r(torque / i)
    if incline_deg is not None or drop_height is not None:
        if not radius:
            raise ToolError("invalid_input", "rolling needs the rolling radius")
        k = i_cm / (mass * radius * radius)
        roll = {"inertia_factor_k": _r(k)}
        if incline_deg is not None:
            th = math.radians(incline_deg)
            a = G0 * math.sin(th) / (1 + k)
            roll["acceleration_m_s2"] = _r(a)
            roll["friction_force_needed_n"] = _r(mass * G0 * math.sin(th) * k / (1 + k))
            roll["min_static_friction_coefficient"] = _r(math.tan(th) * k / (1 + k))
        if drop_height is not None:
            v = math.sqrt(2 * G0 * drop_height / (1 + k))
            roll["speed_at_bottom_m_s"] = _r(v)
            roll["sliding_speed_without_friction_m_s"] = _r(math.sqrt(2 * G0 * drop_height))
            roll["translational_share_of_ke"] = _r(1 / (1 + k))
        out["rolling"] = roll
    return out


# ----------------------------------------------------------------------------- impulse

@tool("physics.impulse")
def impulse(
    mass: Annotated[float, Field(gt=0, le=1e30, description="kg")],
    initial_velocity: Annotated[float, Field(ge=-1e9, le=1e9, description="m/s")],
    final_velocity: Annotated[float, Field(ge=-1e9, le=1e9, description="m/s")] = 0,
    contact_time: Annotated[float | None, Field(gt=0, le=1e9, description="s")] = None,
    stopping_distance: Annotated[float | None, Field(gt=0, le=1e9, description="m, for a "
                                                     "constant-force stop")] = None,
) -> dict:
    """Impulse-momentum theorem J = Δp = F_avg Δt: the impulse and change in momentum, the
    average force from the contact time or the stopping distance (crash, catch, airbag),
    the deceleration in g, and the kinetic energy absorbed."""
    dv = final_velocity - initial_velocity
    j = mass * dv
    out = {"impulse_n_s": _r(j), "change_in_momentum": _r(j), "delta_v_m_s": _r(dv),
           "kinetic_energy_change_j": _r(0.5 * mass * (final_velocity ** 2 - initial_velocity ** 2))}
    t = contact_time
    if t is None and stopping_distance is not None:
        vavg = abs(initial_velocity + final_velocity) / 2
        if vavg == 0:
            raise ToolError("invalid_input", "no motion: the stopping distance gives no time")
        t = stopping_distance / vavg
        out["contact_time_s"] = _r(t)
    if t is not None:
        f = j / t
        out["average_force_n"] = _r(f)
        out["average_acceleration_m_s2"] = _r(dv / t)
        out["average_acceleration_g"] = _r(abs(dv / t) / G0)
    return out


# --------------------------------------------------------------------------------- drag

@tool("physics.drag")
def drag(
    speed: Annotated[float | None, Field(ge=0, le=1e6, description="m/s, for the drag "
                                         "force")] = None,
    drag_coefficient: Annotated[float, Field(gt=0, le=10, description="Cd: sphere about 0.47, "
                                             "skydiver belly-down 1.0, car 0.25-0.35")] = 0.47,
    area: Annotated[float, Field(gt=0, le=1e6, description="Frontal area, m²")] = 1.0,
    fluid_density: Annotated[float, Field(gt=0, le=2e4, description="kg/m³ (air at sea level "
                                          "15 °C 1.225, water 998)")] = 1.225,
    mass: Annotated[float | None, Field(gt=0, le=1e12, description="kg, for terminal velocity "
                                        "and the fall")] = None,
    fall_time: Annotated[float | None, Field(gt=0, le=1e6, description="s: speed and distance "
                                             "after falling from rest for this long")] = None,
    fall_distance: Annotated[float | None, Field(gt=0, le=1e7, description="m: speed and time "
                                                 "after falling this far from rest")] = None,
    gravity: Annotated[float, Field(gt=0, le=1e3)] = G0,
) -> dict:
    """Air (fluid) resistance with quadratic drag F = ½ρv²CdA: the drag force at a speed,
    terminal velocity √(2mg/(ρCdA)), and an object falling from rest with drag (speed and
    distance after a time, or the time and speed after a distance, exact tanh solution)
    compared with no air resistance."""
    k = 0.5 * fluid_density * drag_coefficient * area
    out: dict = {"drag_constant_kg_m": _r(k)}
    if speed is not None:
        out["drag_force_n"] = _r(k * speed * speed)
        out["dynamic_pressure_pa"] = _r(0.5 * fluid_density * speed * speed)
    if mass is not None:
        vt = math.sqrt(mass * gravity / k)
        tau = vt / gravity
        out["terminal_velocity_m_s"] = _r(vt)
        out["terminal_velocity_km_h"] = _r(vt * 3.6)
        out["time_to_95_percent_terminal_s"] = _r(tau * math.atanh(0.95))
        if fall_time is not None:
            x = fall_time / tau
            v = vt * math.tanh(x)
            d = vt * tau * (x + math.log1p(math.exp(-2 * x)) - math.log(2)) if x < 300 else \
                vt * tau * (x - math.log(2))
            out["fall"] = {"time_s": _r(fall_time), "speed_m_s": _r(v), "distance_m": _r(d),
                           "speed_without_drag_m_s": _r(gravity * fall_time),
                           "distance_without_drag_m": _r(0.5 * gravity * fall_time ** 2)}
        if fall_distance is not None:
            y = fall_distance / (vt * tau)
            v = vt * math.sqrt(-math.expm1(-2 * y))
            # invert d(t): t = tau * acosh(e^{d/(vt tau)})
            t = tau * (y + math.log1p(math.sqrt(-math.expm1(-2 * y))))
            out["fall_distance"] = {"distance_m": _r(fall_distance), "time_s": _r(t),
                                    "impact_speed_m_s": _r(v),
                                    "impact_speed_without_drag_m_s": _r(math.sqrt(2 * gravity * fall_distance)),
                                    "time_without_drag_s": _r(math.sqrt(2 * fall_distance / gravity))}
    elif fall_time is not None or fall_distance is not None:
        raise ToolError("invalid_input", "the fall needs the mass")
    if speed is None and mass is None:
        raise ToolError("invalid_input", "give speed (drag force) or mass (terminal velocity)")
    out["notes"] = ["Quadratic drag holds at high Reynolds number (about 1e3 to 2e5 for a "
                    "sphere); for tiny particles or very slow motion use Stokes' law "
                    "(physics.viscous_flow)."]
    return out


# ------------------------------------------------------------------------------- rocket

@tool("physics.rocket")
def rocket(
    wet_mass: Annotated[float | None, Field(gt=0, le=1e12, description="Wet (fueled) mass m0, kg")] = None,
    dry_mass: Annotated[float | None, Field(gt=0, le=1e12, description="Dry (burnout) mass "
                                              "mf, kg")] = None,
    exhaust_velocity: Annotated[float | None, Field(gt=0, le=1e8, description="Effective "
                                                    "exhaust velocity ve, m/s")] = None,
    specific_impulse: Annotated[float | None, Field(gt=0, le=1e7, description="Or Isp in "
                                                    "seconds (ve = Isp g0)")] = None,
    delta_v: Annotated[float | None, Field(gt=0, le=1e8, description="Target Δv, m/s, to find "
                                           "the mass ratio or propellant")] = None,
    mass_flow_rate: Annotated[float | None, Field(gt=0, le=1e9, description="kg/s, for thrust "
                                                  "and burn time")] = None,
) -> dict:
    """Tsiolkovsky ideal rocket law Δv = ve ln(m0/mf): delta-v from the wet and dry masses
    and exhaust velocity or specific impulse, or the mass ratio and propellant needed for a
    target delta-v; with a mass flow rate, the thrust, burn time and initial thrust ratio
    (T/W)."""
    ve = exhaust_velocity if exhaust_velocity is not None else (
        specific_impulse * G0 if specific_impulse is not None else None)
    if ve is None:
        raise ToolError("invalid_input", "give exhaust_velocity or specific_impulse")
    out: dict = {"exhaust_velocity_m_s": _r(ve), "specific_impulse_s": _r(ve / G0)}
    m0, mf = wet_mass, dry_mass
    if delta_v is not None and (m0 is None or mf is None):
        ratio = math.exp(delta_v / ve)
        if ratio > 1e12:
            raise ToolError("out_of_range", "that Δv needs a mass ratio over 1e12")
        out["mass_ratio"] = _r(ratio)
        out["propellant_fraction"] = _r(1 - 1 / ratio)
        if m0 is not None:
            mf = m0 / ratio
        elif mf is not None:
            m0 = mf * ratio
        out["delta_v_m_s"] = _r(delta_v)
    elif m0 is not None and mf is not None:
        if mf >= m0:
            raise ToolError("invalid_input", "dry_mass must be less than wet_mass")
        out["mass_ratio"] = _r(m0 / mf)
        out["delta_v_m_s"] = _r(ve * math.log(m0 / mf))
        out["propellant_fraction"] = _r(1 - mf / m0)
    else:
        raise ToolError("invalid_input", "give wet_mass and dry_mass, or delta_v")
    if m0 is not None and mf is not None:
        out["wet_mass_kg"] = _r(m0)
        out["dry_mass_kg"] = _r(mf)
        out["propellant_mass_kg"] = _r(m0 - mf)
        if mass_flow_rate is not None:
            thrust = mass_flow_rate * ve
            out["thrust_n"] = _r(thrust)
            out["burn_time_s"] = _r((m0 - mf) / mass_flow_rate)
            out["initial_thrust_to_weight"] = _r(thrust / (m0 * G0))
    out["notes"] = ["Ideal: no gravity or drag losses (a launch to low Earth orbit needs about "
                    "9.3-10 km/s including losses, versus 7.8 km/s orbital speed)."]
    return out


# ----------------------------------------------------------------------- orbital transfer

def _mu(body: str | None, central_mass: float | None) -> tuple[float, float | None]:
    if central_mass is not None:
        return G * central_mass, None
    gm, r = BODIES[body or "earth"]
    return gm, r


@tool("physics.orbital_transfer")
def orbital_transfer(
    body: Annotated[Literal[tuple(BODIES)], Field(  # type: ignore[valid-type]
        description="Central body")] = "earth",
    central_mass_kg: OptPos = None,
    periapsis_altitude_m: Annotated[float | None, Field(ge=0, le=1e13, description="Ellipse "
                                                        "periapsis (or the first circular orbit), "
                                                        "above the surface")] = None,
    apoapsis_altitude_m: Annotated[float | None, Field(ge=0, le=1e13, description="Ellipse "
                                                       "apoapsis (or the target circular orbit)")] = None,
    radius_1_m: Annotated[float | None, Field(gt=0, le=1e14, description="Or radii from the "
                                              "center, m")] = None,
    radius_2_m: Annotated[float | None, Field(gt=0, le=1e14)] = None,
) -> dict:
    """Elliptical orbits and the Hohmann transfer between two circular orbits: semi-major
    axis, eccentricity, period, speeds at periapsis and apoapsis (vis-viva), specific orbital
    energy, and the two burns' delta-v and transfer time (e.g. LEO to geostationary)."""
    mu, rb = _mu(body, central_mass_kg)
    if radius_1_m is None or radius_2_m is None:
        if periapsis_altitude_m is None or apoapsis_altitude_m is None:
            raise ToolError("invalid_input", "give both altitudes or both radii")
        if rb is None:
            raise ToolError("invalid_input", "with central_mass_kg give radii, not altitudes")
        r1, r2 = rb + periapsis_altitude_m, rb + apoapsis_altitude_m
    else:
        r1, r2 = radius_1_m, radius_2_m
    rp, ra = min(r1, r2), max(r1, r2)
    a = (rp + ra) / 2
    e = (ra - rp) / (ra + rp)
    vp = math.sqrt(mu * (2 / rp - 1 / a))
    va = math.sqrt(mu * (2 / ra - 1 / a))
    v1c, v2c = math.sqrt(mu / r1), math.sqrt(mu / r2)
    t_transfer = math.pi * math.sqrt(a ** 3 / mu)
    vt1 = vp if r1 == rp else va
    vt2 = va if r2 == ra else vp
    dv1, dv2 = abs(vt1 - v1c), abs(v2c - vt2)
    out = {"ellipse": {"periapsis_radius_m": _r(rp), "apoapsis_radius_m": _r(ra),
                       "semi_major_axis_m": _r(a), "eccentricity": _r(e),
                       "period_s": _r(2 * t_transfer), "period_h": _r(2 * t_transfer / 3600),
                       "speed_at_periapsis_m_s": _r(vp), "speed_at_apoapsis_m_s": _r(va),
                       "specific_energy_j_kg": _r(-mu / (2 * a))},
           "hohmann_transfer": {"from_radius_m": _r(r1), "to_radius_m": _r(r2),
                                "circular_speed_1_m_s": _r(v1c), "circular_speed_2_m_s": _r(v2c),
                                "burn_1_m_s": _r(dv1), "burn_2_m_s": _r(dv2),
                                "total_delta_v_m_s": _r(dv1 + dv2),
                                "transfer_time_s": _r(t_transfer),
                                "transfer_time_h": _r(t_transfer / 3600)},
           "escape_speed_at_r1_m_s": _r(math.sqrt(2 * mu / r1))}
    if rb is not None:
        if rp < rb:
            out["warning"] = "the periapsis is below the body's surface"
    return out


# ------------------------------------------------------------------- damped oscillator

@tool("physics.damped_oscillator")
def damped_oscillator(
    mass: Annotated[float, Field(gt=0, le=1e15, description="kg")],
    stiffness: Annotated[float, Field(gt=0, le=1e18, description="Spring constant k, N/m")],
    damping: Annotated[float | None, Field(ge=0, le=1e18, description="Damping coefficient c, "
                                           "N s/m")] = None,
    damping_ratio: Annotated[float | None, Field(ge=0, le=1e6, description="Or ζ = c / (2√(km))")] = None,
    drive_amplitude: Annotated[float | None, Field(gt=0, le=1e15, description="Driving force "
                                                   "amplitude F0, N")] = None,
    drive_frequency_hz: Annotated[float | None, Field(gt=0, le=1e12)] = None,
    initial_displacement: Annotated[float | None, Field(ge=-1e9, le=1e9, description="m, for "
                                                        "the free response")] = None,
    initial_velocity: Annotated[float, Field(ge=-1e9, le=1e9)] = 0,
    at_time: Annotated[float | None, Field(ge=0, le=1e9, description="s: displacement of the "
                                           "free response at this time")] = None,
) -> dict:
    """Damped and driven harmonic oscillator (mass-spring-damper): natural frequency,
    damping ratio and regime (under, critically, over damped), damped frequency, quality
    factor, logarithmic decrement and decay time; the free response at a time; and for a
    sinusoidal drive the steady-state amplitude, phase lag, magnification and resonance."""
    wn = math.sqrt(stiffness / mass)
    cc = 2 * math.sqrt(stiffness * mass)
    if damping is None and damping_ratio is None:
        damping = 0.0
    z = damping_ratio if damping_ratio is not None else damping / cc
    c = z * cc
    regime = ("undamped" if z == 0 else "underdamped" if z < 1 else
              "critically damped" if abs(z - 1) < 1e-12 else "overdamped")
    out: dict = {"natural_frequency_rad_s": _r(wn), "natural_frequency_hz": _r(wn / (2 * math.pi)),
                 "period_s": _r(2 * math.pi / wn), "critical_damping": _r(cc),
                 "damping_coefficient": _r(c), "damping_ratio": _r(z), "regime": regime}
    if 0 < z < 1:
        wd = wn * math.sqrt(1 - z * z)
        out["damped_frequency_rad_s"] = _r(wd)
        out["damped_frequency_hz"] = _r(wd / (2 * math.pi))
        out["logarithmic_decrement"] = _r(2 * math.pi * z / math.sqrt(1 - z * z))
    if z > 0:
        out["quality_factor"] = _r(1 / (2 * z))
        out["decay_time_constant_s"] = _r(1 / (z * wn))
        out["settling_time_2_percent_s"] = _r(4 / (z * wn))
    if initial_displacement is not None and at_time is not None:
        x0, v0, t = initial_displacement, initial_velocity, at_time
        if z < 1:
            wd = wn * math.sqrt(1 - z * z)
            x = math.exp(-z * wn * t) * (x0 * math.cos(wd * t) +
                                         (v0 + z * wn * x0) / wd * math.sin(wd * t))
        elif abs(z - 1) < 1e-12:
            x = (x0 + (v0 + wn * x0) * t) * math.exp(-wn * t)
        else:
            s = wn * math.sqrt(z * z - 1)
            r1, r2 = -z * wn + s, -z * wn - s
            c2 = (v0 - r1 * x0) / (r2 - r1)
            c1 = x0 - c2
            x = c1 * math.exp(r1 * t) + c2 * math.exp(r2 * t)
        out["displacement_at_time_m"] = _r(x)
    if drive_amplitude is not None and drive_frequency_hz is not None:
        w = 2 * math.pi * drive_frequency_hz
        r = w / wn
        den = math.sqrt((1 - r * r) ** 2 + (2 * z * r) ** 2)
        if den == 0:
            raise ToolError("out_of_range", "undamped drive at resonance: the amplitude grows "
                            "without bound")
        x_static = drive_amplitude / stiffness
        out["driven"] = {"frequency_ratio": _r(r), "static_deflection_m": _r(x_static),
                         "magnification": _r(1 / den), "amplitude_m": _r(x_static / den),
                         "phase_lag_deg": _r(math.degrees(math.atan2(2 * z * r, 1 - r * r))),
                         "transmissibility": _r(math.sqrt(1 + (2 * z * r) ** 2) / den)}
        if z < 1 / math.sqrt(2):
            wr = wn * math.sqrt(1 - 2 * z * z)
            out["driven"]["resonant_frequency_hz"] = _r(wr / (2 * math.pi))
            if z > 0:
                out["driven"]["peak_magnification"] = _r(1 / (2 * z * math.sqrt(1 - z * z)))
    return out


# ------------------------------------------------------------------------------ fluids

@tool("physics.bernoulli")
def bernoulli(
    pressure_1: Annotated[float | None, Field(ge=-1e10, le=1e10, description="Pa")] = None,
    velocity_1: Annotated[float | None, Field(ge=0, le=1e5, description="m/s")] = None,
    height_1: Annotated[float, Field(ge=-1e6, le=1e6, description="m")] = 0,
    pressure_2: Annotated[float | None, Field(ge=-1e10, le=1e10)] = None,
    velocity_2: Annotated[float | None, Field(ge=0, le=1e5)] = None,
    height_2: Annotated[float, Field(ge=-1e6, le=1e6)] = 0,
    area_1: Annotated[float | None, Field(gt=0, le=1e6, description="m², with area_2 uses "
                                          "continuity A1 v1 = A2 v2")] = None,
    area_2: Annotated[float | None, Field(gt=0, le=1e6)] = None,
    density: Annotated[float, Field(gt=0, le=2e4, description="kg/m³ (water 998)")] = 998.0,
    gravity: Annotated[float, Field(gt=0, le=1e3)] = G0,
) -> dict:
    """Bernoulli's principle P + ½ρv² + ρgh = constant along a streamline, with
    continuity A1v1 = A2v2: give the known pressures, speeds, heights and areas and
    get the missing pressure or speed (Venturi meter, nozzle, siphon, Torricelli's tank
    drain v = √(2gh)), plus the volumetric flow rate."""
    v1, v2 = velocity_1, velocity_2
    if area_1 and area_2:
        if v1 is not None and v2 is None:
            v2 = v1 * area_1 / area_2
        elif v2 is not None and v1 is None:
            v1 = v2 * area_2 / area_1
    p1, p2 = pressure_1, pressure_2
    hterm = density * gravity * (height_1 - height_2)
    if v1 is not None and v2 is not None:
        if p1 is not None and p2 is None:
            p2 = p1 + 0.5 * density * (v1 * v1 - v2 * v2) + hterm
        elif p2 is not None and p1 is None:
            p1 = p2 - 0.5 * density * (v1 * v1 - v2 * v2) - hterm
        elif p1 is None:
            raise ToolError("invalid_input", "give at least one pressure")
    elif p1 is not None and p2 is not None:
        # one speed unknown: from the other, or from the area ratio
        if v1 is not None:
            s = v1 * v1 + 2 * (p1 - p2 + hterm) / density
            if s < 0:
                raise ToolError("infeasible", "no real speed: the pressure rise is too large")
            v2 = math.sqrt(s)
        elif v2 is not None:
            s = v2 * v2 - 2 * (p1 - p2 + hterm) / density
            if s < 0:
                raise ToolError("infeasible", "no real speed: the pressure rise is too large")
            v1 = math.sqrt(s)
        elif area_1 and area_2:
            ratio = area_2 / area_1      # v1 = v2 * ratio
            if ratio >= 1:
                raise ToolError("invalid_input", "for a Venturi solve the throat (point 2) "
                                "must be smaller than the inlet")
            s = 2 * (p1 - p2 + hterm) / (density * (1 - ratio * ratio))
            if s < 0:
                raise ToolError("infeasible", "pressure at the throat must be lower")
            v2 = math.sqrt(s)
            v1 = v2 * ratio
        else:
            raise ToolError("invalid_input", "give a speed or both areas")
    else:
        raise ToolError("invalid_input", "give two of the pressures and speeds")
    out = {"pressure_1_pa": _r(p1), "pressure_2_pa": _r(p2), "velocity_1_m_s": _r(v1),
           "velocity_2_m_s": _r(v2),
           "total_head_m": _r(p1 / (density * gravity) + v1 * v1 / (2 * gravity) + height_1),
           "dynamic_pressure_1_pa": _r(0.5 * density * v1 * v1),
           "dynamic_pressure_2_pa": _r(0.5 * density * v2 * v2)}
    if area_1:
        out["flow_rate_m3_s"] = _r(area_1 * v1)
    elif area_2:
        out["flow_rate_m3_s"] = _r(area_2 * v2)
    out["notes"] = ["Ideal: steady, incompressible, inviscid flow along one streamline; "
                    "real meters use a discharge coefficient (about 0.98 Venturi, 0.61 "
                    "orifice). Use gauge or absolute pressures consistently."]
    return out


@tool("physics.viscous_flow")
def viscous_flow(
    mode: Annotated[Literal["poiseuille", "stokes_settling"], Field(
        description="poiseuille: laminar flow in a tube; stokes_settling: a small sphere "
        "falling through a fluid")],
    viscosity: Annotated[float, Field(gt=0, le=1e8, description="Dynamic viscosity, Pa s "
                                      "(water 20 °C 0.001002, air 1.81e-5)")] = 1.002e-3,
    radius: Annotated[float, Field(ge=1e-9, le=1e3, description="Tube or sphere radius, m")] = 1e-3,
    length: Annotated[float | None, Field(gt=0, le=1e7, description="Tube length, m")] = None,
    pressure_drop: Annotated[float | None, Field(gt=0, le=1e12, description="Pa")] = None,
    flow_rate: Annotated[float | None, Field(gt=0, le=1e6, description="m³/s (give this or the "
                                             "pressure drop)")] = None,
    fluid_density: Annotated[float, Field(gt=0, le=2e4)] = 998.0,
    particle_density: Annotated[float | None, Field(gt=0, le=1e5, description="kg/m³ for "
                                                    "settling")] = None,
    gravity: Annotated[float, Field(gt=0, le=1e3)] = G0,
) -> dict:
    """Viscous (low Reynolds number) flow: Hagen-Poiseuille laminar flow in a tube
    Q = πr⁴ΔP/(8μL) (flow from pressure drop or the pressure drop for a flow, mean and peak
    velocity, wall shear, Reynolds check) and Stokes' law settling velocity of a small sphere
    v = 2(ρp-ρf)gr²/(9μ) with the drag force and Reynolds number check."""
    if mode == "poiseuille":
        _need(length=length)
        if (pressure_drop is None) == (flow_rate is None):
            raise ToolError("invalid_input", "give exactly one of pressure_drop and flow_rate")
        res = 8 * viscosity * length / (math.pi * radius ** 4)
        q = flow_rate if flow_rate is not None else pressure_drop / res
        dp = pressure_drop if pressure_drop is not None else q * res
        vmean = q / (math.pi * radius ** 2)
        re = fluid_density * vmean * 2 * radius / viscosity
        return {"flow_rate_m3_s": _r(q), "flow_rate_l_min": _r(q * 60000),
                "pressure_drop_pa": _r(dp), "hydraulic_resistance_pa_s_m3": _r(res),
                "mean_velocity_m_s": _r(vmean), "max_velocity_m_s": _r(2 * vmean),
                "wall_shear_stress_pa": _r(dp * radius / (2 * length)),
                "reynolds_number": _r(re),
                "laminar": re < 2300,
                **({"warning": "Re over 2300: Poiseuille does not hold; use "
                    "engineering.pipe_flow"} if re >= 2300 else {})}
    _need(particle_density=particle_density)
    dr = particle_density - fluid_density
    v = 2 * dr * gravity * radius ** 2 / (9 * viscosity)
    re = fluid_density * abs(v) * 2 * radius / viscosity
    return {"settling_velocity_m_s": _r(v), "direction": "sinks" if v > 0 else "rises" if v < 0
            else "neutral", "drag_force_at_terminal_n": _r(6 * math.pi * viscosity * radius * abs(v)),
            "reynolds_number": _r(re), "stokes_valid": re < 1,
            **({"warning": "Re over 1: Stokes' law overestimates the speed; use "
                "physics.drag"} if re >= 1 else {})}


# ------------------------------------------------------------------------ thermodynamics

@tool("physics.gas_process")
def gas_process(
    process: Annotated[Literal["isothermal", "isobaric", "isochoric", "adiabatic", "polytropic"],
                       Field(description="Reversible process of an ideal gas")],
    moles: Annotated[float | None, Field(ge=1e-12, le=1e15)] = None,
    initial_pressure: Annotated[float | None, Field(ge=1e-6, le=1e12, description="Pa")] = None,
    initial_volume: Annotated[float | None, Field(ge=1e-12, le=1e12, description="m³")] = None,
    initial_temperature: Annotated[float | None, Field(ge=1e-3, le=1e9, description="K")] = None,
    final_pressure: Annotated[float | None, Field(ge=1e-6, le=1e12)] = None,
    final_volume: Annotated[float | None, Field(ge=1e-12, le=1e12)] = None,
    final_temperature: Annotated[float | None, Field(ge=1e-3, le=1e9)] = None,
    gas: Annotated[Literal["monatomic", "diatomic", "polyatomic"], Field(
        description="Sets Cv = 3/2 R, 5/2 R or 3R (air is diatomic, γ = 1.4)")] = "diatomic",
    gamma: Annotated[float | None, Field(gt=1, le=5, description="Override the heat capacity "
                                         "ratio")] = None,
    polytropic_n: Annotated[float | None, Field(ge=-10, le=10, description="n for PVⁿ = constant")] = None,
) -> dict:
    """Ideal-gas thermodynamic processes (isothermal, isobaric, isochoric, adiabatic,
    polytropic): from the initial state (two of P, V, T, or with the moles) and one final
    property, get the final state, work done by the gas, heat added, change in internal
    energy and entropy change (first law Q = ΔU + W)."""
    g = gamma if gamma is not None else {"monatomic": 5 / 3, "diatomic": 1.4,
                                         "polyatomic": 4 / 3}[gas]
    cv = R_GAS / (g - 1)
    cp = cv + R_GAS
    p1, v1, t1, n = initial_pressure, initial_volume, initial_temperature, moles
    known = sum(x is not None for x in (p1, v1, t1, n))
    if known < 3:
        raise ToolError("invalid_input", "the initial state needs three of moles, P, V, T")
    if n is None:
        n = p1 * v1 / (R_GAS * t1)
    elif p1 is None:
        p1 = n * R_GAS * t1 / v1
    elif v1 is None:
        v1 = n * R_GAS * t1 / p1
    elif t1 is None:
        t1 = p1 * v1 / (n * R_GAS)
    p2, v2, t2 = final_pressure, final_volume, final_temperature
    if sum(x is not None for x in (p2, v2, t2)) != 1:
        raise ToolError("invalid_input", "give exactly one final property (P, V or T)")
    nR = n * R_GAS
    if process == "isothermal":
        if t2 is not None and abs(t2 - t1) > 1e-9 * t1:
            raise ToolError("invalid_input", "isothermal: the temperature does not change")
        t2 = t1
        if p2 is not None:
            v2 = nR * t1 / p2
        elif v2 is not None:
            p2 = nR * t1 / v2
        else:
            raise ToolError("invalid_input", "isothermal: give the final pressure or volume")
    elif process == "isobaric":
        p2 = p1 if p2 is None else p2
        if abs(p2 - p1) > 1e-9 * p1:
            raise ToolError("invalid_input", "isobaric: the pressure does not change")
        if v2 is not None:
            t2 = p1 * v2 / nR
        elif t2 is not None:
            v2 = nR * t2 / p1
        else:
            raise ToolError("invalid_input", "isobaric: give the final volume or temperature")
    elif process == "isochoric":
        v2 = v1 if v2 is None else v2
        if abs(v2 - v1) > 1e-9 * v1:
            raise ToolError("invalid_input", "isochoric: the volume does not change")
        if p2 is not None:
            t2 = p2 * v1 / nR
        elif t2 is not None:
            p2 = nR * t2 / v1
        else:
            raise ToolError("invalid_input", "isochoric: give the final pressure or temperature")
    else:
        k = g if process == "adiabatic" else polytropic_n
        if k is None:
            raise ToolError("invalid_input", "polytropic: give polytropic_n")
        if k == 0:
            raise ToolError("invalid_input", "n = 0 is isobaric")
        if p2 is not None:
            v2 = v1 * (p1 / p2) ** (1 / k)
        elif v2 is not None:
            p2 = p1 * (v1 / v2) ** k
        else:
            if k == 1:
                raise ToolError("invalid_input", "n = 1 is isothermal: give P or V")
            v2 = v1 * (t1 / t2) ** (1 / (k - 1))
            p2 = p1 * (v1 / v2) ** k
        t2 = p2 * v2 / nR
    du = n * cv * (t2 - t1)
    if process == "isothermal":
        w = nR * t1 * math.log(v2 / v1)
    elif process == "isobaric":
        w = p1 * (v2 - v1)
    elif process == "isochoric":
        w = 0.0
    else:
        k = g if process == "adiabatic" else polytropic_n
        w = nR * t1 * math.log(v2 / v1) if k == 1 else (p1 * v1 - p2 * v2) / (k - 1)
    q = du + w
    if abs(q) < 1e-9 * max(abs(du), abs(w), 1e-300):
        q = 0.0
    ds = n * cv * math.log(t2 / t1) + nR * math.log(v2 / v1)
    return {"process": process, "gamma": _r(g), "cv_j_mol_k": _r(cv), "cp_j_mol_k": _r(cp),
            "moles": _r(n),
            "initial": {"pressure_pa": _r(p1), "volume_m3": _r(v1), "temperature_k": _r(t1)},
            "final": {"pressure_pa": _r(p2), "volume_m3": _r(v2), "temperature_k": _r(t2)},
            "work_by_gas_j": _r(w), "heat_added_j": _r(q), "internal_energy_change_j": _r(du),
            "entropy_change_j_k": _r(0.0 if process == "adiabatic" else ds),
            "sign_convention": "W > 0 when the gas expands and does work; Q > 0 when heat "
                               "flows into the gas"}


@tool("physics.gas_cycle")
def gas_cycle(
    cycle: Annotated[Literal["otto", "diesel", "brayton", "carnot"], Field(
        description="Air-standard cycle: Otto (gasoline), Diesel, Brayton (gas turbine)")],
    compression_ratio: Annotated[float | None, Field(gt=1, le=1000, description="r = V1/V2 "
                                                     "(Otto, Diesel)")] = None,
    cutoff_ratio: Annotated[float | None, Field(gt=1, le=100, description="Diesel rc = V3/V2")] = None,
    pressure_ratio: Annotated[float | None, Field(gt=1, le=1000, description="Brayton rp = "
                                                  "P2/P1")] = None,
    hot_k: Annotated[float | None, Field(gt=0, le=1e5, description="Carnot hot reservoir, or "
                                         "the peak cycle temperature")] = None,
    cold_k: Annotated[float | None, Field(gt=0, le=1e5, description="Carnot cold reservoir, "
                                          "or the intake temperature")] = None,
    gamma: Annotated[float, Field(gt=1, le=3)] = 1.4,
    heat_input_j: Annotated[float | None, Field(gt=0, le=1e15, description="For the net work")] = None,
) -> dict:
    """Air-standard heat engine cycle efficiency: Otto 1 - 1/r^(γ-1), Diesel with the
    cutoff ratio, Brayton 1 - 1/rp^((γ-1)/γ), compared with the Carnot limit at the same
    temperatures; with the intake and peak temperatures, the cycle temperatures, and with
    the heat input, the net work and heat rejected."""
    g = gamma
    out: dict = {"cycle": cycle, "gamma": g}
    if cycle == "otto":
        _need(compression_ratio=compression_ratio)
        eta = 1 - compression_ratio ** (1 - g)
        if cold_k:
            out["temperature_after_compression_k"] = _r(cold_k * compression_ratio ** (g - 1))
    elif cycle == "diesel":
        _need(compression_ratio=compression_ratio, cutoff_ratio=cutoff_ratio)
        r, rc = compression_ratio, cutoff_ratio
        if rc >= r:
            raise ToolError("invalid_input", "cutoff_ratio must be less than compression_ratio")
        eta = 1 - (rc ** g - 1) / (g * (rc - 1) * r ** (g - 1))
        if cold_k:
            t2 = cold_k * r ** (g - 1)
            out["temperature_after_compression_k"] = _r(t2)
            out["temperature_after_combustion_k"] = _r(t2 * rc)
    elif cycle == "brayton":
        _need(pressure_ratio=pressure_ratio)
        eta = 1 - pressure_ratio ** ((1 - g) / g)
        if cold_k:
            t2 = cold_k * pressure_ratio ** ((g - 1) / g)
            out["compressor_exit_temperature_k"] = _r(t2)
            if hot_k:
                t4 = hot_k / pressure_ratio ** ((g - 1) / g)
                out["turbine_exit_temperature_k"] = _r(t4)
                out["back_work_ratio"] = _r((t2 - cold_k) / (hot_k - t4))
                if hot_k <= t2:
                    raise ToolError("infeasible", "turbine inlet must be hotter than the "
                                    "compressor exit")
    else:
        _need(hot_k=hot_k, cold_k=cold_k)
        if cold_k >= hot_k:
            raise ToolError("invalid_input", "hot_k must exceed cold_k")
        eta = 1 - cold_k / hot_k
    out["thermal_efficiency"] = _r(eta)
    out["thermal_efficiency_percent"] = _r(100 * eta)
    if hot_k and cold_k and cycle != "carnot":
        out["carnot_limit_percent"] = _r(100 * (1 - cold_k / hot_k))
    if heat_input_j is not None:
        out["net_work_j"] = _r(eta * heat_input_j)
        out["heat_rejected_j"] = _r((1 - eta) * heat_input_j)
    out["notes"] = ["Air-standard assumptions: ideal gas with constant specific heats, "
                    "reversible processes. Real engines reach roughly half to two thirds of "
                    "these values."]
    return out


_GASES = {"helium": 4.002602, "neon": 20.1797, "argon": 39.948, "hydrogen": 2.01588,
          "nitrogen": 28.0134, "oxygen": 31.9988, "air": 28.9647, "carbon_dioxide": 44.0095,
          "water_vapor": 18.01528, "methane": 16.0425}
# kinetic diameters (m) for mean free path; typical textbook values
_DIAM = {"helium": 2.6e-10, "neon": 2.75e-10, "argon": 3.4e-10, "hydrogen": 2.89e-10,
         "nitrogen": 3.64e-10, "oxygen": 3.46e-10, "air": 3.66e-10, "carbon_dioxide": 3.3e-10,
         "water_vapor": 2.65e-10, "methane": 3.8e-10}


@tool("physics.kinetic_theory")
def kinetic_theory(
    temperature_k: Annotated[float, Field(ge=1e-6, le=1e9)],
    gas: Annotated[Literal[tuple(_GASES)] | None, Field(  # type: ignore[valid-type]
        description="Common gas (sets molar mass and molecular diameter)")] = "nitrogen",
    molar_mass_g_mol: Annotated[float | None, Field(gt=0, le=1e6, description="Or the molar "
                                                    "mass")] = None,
    molecular_diameter_m: Annotated[float | None, Field(ge=1e-12, le=1e-6)] = None,
    pressure_pa: Annotated[float, Field(ge=1e-9, le=1e12, description="For number density and "
                                        "mean free path")] = 101325.0,
) -> dict:
    """Kinetic theory of gases (Maxwell-Boltzmann): rms speed √(3RT/M), mean speed, most
    probable speed, average translational kinetic energy (3/2)kT per molecule, number
    density, mean free path and collision frequency, and the speed of sound."""
    m_g = molar_mass_g_mol if molar_mass_g_mol is not None else _GASES[gas or "nitrogen"]
    d = molecular_diameter_m if molecular_diameter_m is not None else (
        _DIAM.get(gas) if gas and molar_mass_g_mol is None else None)
    M = m_g / 1000
    T = temperature_k
    vrms = math.sqrt(3 * R_GAS * T / M)
    vmean = math.sqrt(8 * R_GAS * T / (math.pi * M))
    vmp = math.sqrt(2 * R_GAS * T / M)
    nd = pressure_pa / (K_B * T)
    out = {"molar_mass_g_mol": m_g, "rms_speed_m_s": _r(vrms), "mean_speed_m_s": _r(vmean),
           "most_probable_speed_m_s": _r(vmp),
           "mean_kinetic_energy_per_molecule_j": _r(1.5 * K_B * T),
           "mean_kinetic_energy_ev": _r(1.5 * K_B * T / 1.602176634e-19),
           "translational_energy_per_mole_j": _r(1.5 * R_GAS * T),
           "number_density_per_m3": _r(nd), "molecule_mass_kg": _r(M / N_A)}
    if d is not None:
        mfp = K_B * T / (math.sqrt(2) * math.pi * d * d * pressure_pa)
        out["molecular_diameter_m"] = d
        out["mean_free_path_m"] = _r(mfp)
        out["collision_frequency_hz"] = _r(vmean / mfp)
    if gas in ("helium", "neon", "argon"):
        g = 5 / 3
    elif gas in ("carbon_dioxide", "water_vapor", "methane"):
        g = 1.3
    else:
        g = 1.4
    out["speed_of_sound_m_s"] = _r(math.sqrt(g * R_GAS * T / M))
    out["gamma_used"] = _r(g)
    return out


# ------------------------------------------------------------- expansion and cooling

_ALPHA = {"aluminum": 23.1e-6, "copper": 16.5e-6, "steel": 12.0e-6, "stainless_steel": 17.3e-6,
          "iron": 11.8e-6, "brass": 19.0e-6, "glass": 8.5e-6, "pyrex": 3.3e-6,
          "concrete": 12.0e-6, "invar": 1.2e-6, "gold": 14.2e-6, "silver": 18.9e-6,
          "lead": 28.9e-6, "titanium": 8.6e-6, "pvc": 52e-6, "wood_along_grain": 4e-6}
_BETA = {"water": 207e-6, "ethanol": 750e-6, "mercury": 181e-6, "gasoline": 950e-6,
         "glycerin": 485e-6, "olive_oil": 700e-6}


@tool("physics.thermal_expansion")
def thermal_expansion(
    temperature_change: Annotated[float, Field(ge=-1e4, le=1e4, description="ΔT in K (= °C)")],
    material: Annotated[Literal[tuple(_ALPHA) + tuple(_BETA)] | None, Field(  # type: ignore[valid-type]
        description="Solid (linear α) or liquid (volume β), room-temperature values")] = None,
    linear_coefficient: Annotated[float | None, Field(ge=-1e-3, le=1e-2, description="α, 1/K")] = None,
    volume_coefficient: Annotated[float | None, Field(ge=-1e-3, le=1e-1, description="β, 1/K")] = None,
    length: Annotated[float | None, Field(gt=0, le=1e7, description="m")] = None,
    area: Annotated[float | None, Field(gt=0, le=1e12, description="m²")] = None,
    volume: Annotated[float | None, Field(gt=0, le=1e15, description="m³")] = None,
) -> dict:
    """Thermal expansion: linear ΔL = αLΔT, area ΔA ≈ 2αAΔT and volume ΔV = βVΔT (β ≈ 3α for
    solids) for common metals, glass, concrete and liquids (water, ethanol, gasoline,
    mercury), e.g. a bridge gap or a tank overflowing when it warms."""
    a = linear_coefficient
    b = volume_coefficient
    if material in _ALPHA and a is None:
        a = _ALPHA[material]
    if material in _BETA and b is None:
        b = _BETA[material]
    if b is None and a is not None:
        b = 3 * a
    if a is None and b is None:
        raise ToolError("invalid_input", "give a material or a coefficient")
    dT = temperature_change
    out: dict = {"linear_coefficient": a, "volume_coefficient": b}
    if length is not None:
        if a is None:
            raise ToolError("invalid_input", "a liquid has no linear coefficient")
        out["length_change_m"] = _r(a * length * dT)
        out["final_length_m"] = _r(length * (1 + a * dT))
    if area is not None:
        if a is None:
            raise ToolError("invalid_input", "a liquid has no linear coefficient")
        out["area_change_m2"] = _r(area * ((1 + a * dT) ** 2 - 1))
    if volume is not None:
        out["volume_change_m3"] = _r(b * volume * dT)
        out["final_volume_m3"] = _r(volume * (1 + b * dT))
    if length is None and area is None and volume is None:
        raise ToolError("invalid_input", "give a length, area or volume")
    out["notes"] = ["Coefficients are typical near room temperature and vary with alloy and "
                    "temperature; water is anomalous below 4 °C."]
    return out


@tool("physics.newton_cooling")
def newton_cooling(
    initial_temperature: Annotated[float, Field(ge=-273.15, le=1e5, description="°C (or K)")],
    ambient_temperature: Annotated[float, Field(ge=-273.15, le=1e5)],
    cooling_constant: Annotated[float | None, Field(gt=0, le=1e6, description="k in 1/s "
                                                    "(or per your time unit)")] = None,
    time: Annotated[float | None, Field(ge=0, le=1e12, description="Temperature after this time")] = None,
    target_temperature: Annotated[float | None, Field(ge=-273.15, le=1e5, description="Time to "
                                                      "reach this temperature")] = None,
    known_time: Annotated[float | None, Field(gt=0, le=1e12, description="Calibrate k: the time "
                                              "at which known_temperature was measured")] = None,
    known_temperature: Annotated[float | None, Field(ge=-273.15, le=1e5)] = None,
) -> dict:
    """Newton's law of cooling T(t) = Ta + (T0 - Ta) e^(-kt): temperature after a time, the
    time to reach a temperature (coffee cooling, time of death estimate), or the cooling
    constant from one measurement, with the half-life of the temperature difference."""
    t0, ta = initial_temperature, ambient_temperature
    if t0 == ta:
        raise ToolError("invalid_input", "already at ambient temperature")
    k = cooling_constant
    if k is None:
        _need(known_time=known_time, known_temperature=known_temperature)
        frac = (known_temperature - ta) / (t0 - ta)
        if not 0 < frac < 1:
            raise ToolError("invalid_input", "known_temperature must lie between the initial "
                            "and ambient temperatures")
        k = -math.log(frac) / known_time
    out: dict = {"cooling_constant": _r(k), "half_life_of_difference": _r(math.log(2) / k),
                 "time_constant": _r(1 / k)}
    if time is not None:
        out["temperature_at_time"] = _r(ta + (t0 - ta) * math.exp(-k * time))
    if target_temperature is not None:
        frac = (target_temperature - ta) / (t0 - ta)
        if not 0 < frac <= 1:
            raise ToolError("infeasible", "the target is never reached (it must lie between "
                            "the initial and ambient temperatures)")
        out["time_to_target"] = _r(-math.log(frac) / k)
    out["notes"] = ["Assumes a lumped body (Biot number under 0.1) and a constant ambient "
                    "temperature; time units follow those of k."]
    return out
