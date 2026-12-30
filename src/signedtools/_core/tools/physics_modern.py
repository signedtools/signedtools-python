# Copied from the SignedTools service by dev/sync_core.py: do not edit here.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Modern physics: the photoelectric effect, matter waves (de Broglie, Compton scattering,
Heisenberg uncertainty), the hydrogen atom (Bohr levels and Rydberg spectral lines),
quantum wells, harmonic oscillator and tunneling, nuclear binding energy and reaction
Q-values from isotope masses, radiation shielding, and stellar astronomy (magnitudes,
parallax, luminosity, Hubble's law, Schwarzschild radius). CODATA 2022 constants; isotope
masses from the periodictable package's NIST data."""

from __future__ import annotations

import math
import re
from typing import Annotated, Literal

from pydantic import Field

from signedtools._core.errors import ToolError
from signedtools._core.registry import tool
from signedtools._core.tools.physics import C, G, H, _r

EV = 1.602176634e-19
M_E = 9.1093837139e-31
M_P = 1.67262192595e-27
M_N = 1.67492750056e-27
HBAR = H / (2 * math.pi)
RYD_EV = 13.605693122990        # Rydberg energy, eV
R_INF = 10973731.568157         # 1/m
U_MEV = 931.49410372            # MeV per atomic mass unit
M_N_U = 1.00866491606           # neutron mass, u
M_H_U = 1.00782503223           # hydrogen-1 atom, u
_PART = {"electron": M_E, "proton": M_P, "neutron": M_N, "alpha": 6.6446573450e-27,
         "muon": 1.883531627e-28}
# typical work functions (eV) of clean polycrystalline surfaces; vary with surface state
_WORK = {"cesium": 2.14, "potassium": 2.30, "sodium": 2.36, "lithium": 2.93, "calcium": 2.87,
         "barium": 2.52, "magnesium": 3.66, "aluminum": 4.28, "zinc": 4.33, "silver": 4.26,
         "iron": 4.5, "tungsten": 4.55, "copper": 4.65, "nickel": 5.15, "gold": 5.1,
         "platinum": 5.65}


def _need(**kw) -> None:
    missing = [k for k, v in kw.items() if v is None]
    if missing:
        raise ToolError("invalid_input", "give " + ", ".join(missing))


@tool("physics.photoelectric")
def photoelectric(
    wavelength_nm: Annotated[float, Field(ge=1e-6, le=1e9, description="Incident light")],
    metal: Annotated[Literal[tuple(_WORK)] | None, Field(  # type: ignore[valid-type]
        description="Sets the work function (typical values)")] = None,
    work_function_ev: Annotated[float | None, Field(ge=1e-3, le=100)] = None,
    intensity_w_m2: Annotated[float | None, Field(gt=0, le=1e15, description="For the photon "
                                                  "flux")] = None,
) -> dict:
    """Photoelectric effect (Einstein): photon energy hf, whether electrons are emitted
    from a metal, their maximum kinetic energy KEmax = hf - φ, speed and the stopping
    voltage, the threshold frequency and wavelength, and the photon flux at an intensity."""
    f = C / (wavelength_nm * 1e-9)
    e_ph = H * f
    out: dict = {"frequency_hz": _r(f), "wavelength_nm": _r(C / f * 1e9),
                 "photon_energy_j": _r(e_ph), "photon_energy_ev": _r(e_ph / EV),
                 "photon_momentum_kg_m_s": _r(e_ph / C)}
    phi = work_function_ev if work_function_ev is not None else (_WORK[metal] if metal else None)
    if phi is not None:
        f0 = phi * EV / H
        ke = e_ph / EV - phi
        out.update({"work_function_ev": phi, "threshold_frequency_hz": _r(f0),
                    "threshold_wavelength_nm": _r(C / f0 * 1e9), "emits_electrons": ke > 0})
        if ke > 0:
            out.update({"max_kinetic_energy_ev": _r(ke), "max_kinetic_energy_j": _r(ke * EV),
                        "stopping_voltage_v": _r(ke),
                        "max_electron_speed_m_s": _r(math.sqrt(2 * ke * EV / M_E))})
    if intensity_w_m2 is not None:
        out["photon_flux_per_m2_s"] = _r(intensity_w_m2 / e_ph)
    return out


@tool("physics.matter_waves")
def matter_waves(
    mode: Annotated[Literal["de_broglie", "compton", "uncertainty"], Field(
        description="de Broglie wavelength, Compton scattering, or Heisenberg uncertainty")],
    particle: Annotated[Literal[tuple(_PART)] | None, Field(  # type: ignore[valid-type]
        description="Sets the mass")] = "electron",
    mass_kg: Annotated[float | None, Field(ge=1e-36, le=1e6)] = None,
    speed: Annotated[float | None, Field(ge=1e-9, lt=C, description="m/s")] = None,
    kinetic_ev: Annotated[float | None, Field(ge=1e-12, le=1e15)] = None,
    accelerating_voltage: Annotated[float | None, Field(ge=1e-12, le=1e12, description="Electron "
                                                        "or ion accelerated through this, V "
                                                        "(charge e)")] = None,
    scattering_angle_deg: Annotated[float | None, Field(ge=0, le=180)] = None,
    incident_wavelength_pm: Annotated[float | None, Field(ge=1e-6, le=1e9, description="Compton: "
                                                          "photon wavelength, pm")] = None,
    position_uncertainty_m: Annotated[float | None, Field(ge=1e-30, le=1e3)] = None,
    momentum_uncertainty: Annotated[float | None, Field(ge=1e-60, le=1e3, description="kg m/s")] = None,
) -> dict:
    """Matter waves and quantum limits: the de Broglie wavelength λ = h/p of an electron,
    proton, neutron or any mass from its speed, kinetic energy or accelerating voltage
    (relativistic); Compton scattering of a photon (wavelength shift, scattered photon and
    electron energies); and the Heisenberg uncertainty minimum Δx Δp ≥ ħ/2."""
    m = mass_kg if mass_kg is not None else _PART[particle or "electron"]
    out: dict = {"mode": mode}
    if mode == "de_broglie":
        ke = kinetic_ev if kinetic_ev is not None else accelerating_voltage
        if speed is not None:
            b2 = (speed / C) ** 2
            s = math.sqrt(1 - b2)
            p = m * speed / s
            ke_j = m * C * C * b2 / (s * (1 + s))     # (γ - 1) m c², precise at low speed
        elif ke is not None:
            ke_j = ke * EV
            p = math.sqrt(ke_j ** 2 + 2 * ke_j * m * C * C) / C
        else:
            raise ToolError("invalid_input", "give speed, kinetic_ev or accelerating_voltage")
        lam = H / p
        out.update({"mass_kg": m, "momentum_kg_m_s": _r(p), "kinetic_energy_ev": _r(ke_j / EV),
                    "wavelength_m": _r(lam), "wavelength_nm": _r(lam * 1e9),
                    "wavelength_pm": _r(lam * 1e12)})
        out["wavelength_nonrelativistic_m"] = _r(H / math.sqrt(2 * m * ke_j))
        return out
    if mode == "compton":
        _need(scattering_angle_deg=scattering_angle_deg, incident_wavelength_pm=incident_wavelength_pm)
        lc = H / (M_E * C)
        th = math.radians(scattering_angle_deg)
        dl = lc * (1 - math.cos(th))
        l0 = incident_wavelength_pm * 1e-12
        l1 = l0 + dl
        e0, e1 = H * C / l0, H * C / l1
        out.update({"compton_wavelength_pm": _r(lc * 1e12), "wavelength_shift_pm": _r(dl * 1e12),
                    "scattered_wavelength_pm": _r(l1 * 1e12),
                    "incident_photon_ev": _r(e0 / EV), "scattered_photon_ev": _r(e1 / EV),
                    "electron_kinetic_energy_ev": _r((e0 - e1) / EV)})
        return out
    hb2 = HBAR / 2
    if position_uncertainty_m is not None:
        dp = hb2 / position_uncertainty_m
        out.update({"min_momentum_uncertainty": _r(dp), "min_velocity_uncertainty_m_s": _r(dp / m)})
    elif momentum_uncertainty is not None:
        out["min_position_uncertainty_m"] = _r(hb2 / momentum_uncertainty)
    else:
        raise ToolError("invalid_input", "give position_uncertainty_m or momentum_uncertainty")
    out["hbar_over_2"] = _r(hb2)
    return out


_SERIES = {1: "Lyman (ultraviolet)", 2: "Balmer (visible)", 3: "Paschen (infrared)",
           4: "Brackett (infrared)", 5: "Pfund (infrared)", 6: "Humphreys (infrared)"}


@tool("physics.hydrogen_atom")
def hydrogen_atom(
    n_upper: Annotated[int | None, Field(ge=1, le=10000, description="Upper level for a "
                                         "transition")] = None,
    n_lower: Annotated[int | None, Field(ge=1, le=10000, description="Lower level")] = None,
    level: Annotated[int | None, Field(ge=1, le=10000, description="One energy level")] = None,
    atomic_number: Annotated[int, Field(ge=1, le=137, description="Z for hydrogen-like ions "
                                        "(He+ = 2)")] = 1,
    series_lines: Annotated[int, Field(ge=0, le=50, description="List this many lines of the "
                                       "lower level's series")] = 0,
    reduced_mass: Annotated[bool, Field(description="Correct for the finite nuclear mass "
                                        "(hydrogen only)")] = True,
) -> dict:
    """Hydrogen atom (Bohr model and Rydberg formula): energy levels En = -13.6 Z²/n² eV,
    orbit radius, ionization energy, and the photon wavelength, frequency and energy of a
    transition between two levels, naming its series (Lyman, Balmer H-alpha, Paschen), with
    a list of the series' lines."""
    z2 = atomic_number ** 2
    mu = 1 / (1 + M_E / M_P) if reduced_mass and atomic_number == 1 else 1.0
    ry = RYD_EV * mu * z2
    a0 = 5.29177210544e-11 / mu
    out: dict = {"atomic_number": atomic_number, "rydberg_energy_ev": _r(ry)}
    if level is not None:
        out["level"] = {"n": level, "energy_ev": _r(-ry / level ** 2),
                        "orbit_radius_m": _r(a0 * level ** 2 / atomic_number),
                        "ionization_energy_ev": _r(ry / level ** 2)}

    def line(nu, nl):
        de = ry * (1 / nl ** 2 - 1 / nu ** 2)
        lam = H * C / (de * EV)
        return {"n_upper": nu, "n_lower": nl, "photon_energy_ev": _r(de),
                "wavelength_nm": _r(lam * 1e9), "frequency_hz": _r(C / lam)}
    if n_upper is not None or n_lower is not None:
        _need(n_upper=n_upper, n_lower=n_lower)
        if n_upper <= n_lower:
            raise ToolError("invalid_input", "n_upper must be greater than n_lower")
        tr = line(n_upper, n_lower)
        tr["series"] = _SERIES.get(n_lower, f"n = {n_lower} series")
        if n_lower == 2 and atomic_number == 1:
            tr["line_name"] = {3: "H-alpha (red)", 4: "H-beta (blue-green)", 5: "H-gamma (violet)",
                               6: "H-delta (violet)"}.get(n_upper)
        out["transition"] = tr
        if series_lines:
            out["series_lines"] = [line(n_lower + k, n_lower) for k in range(1, series_lines + 1)]
            limit = H * C / (ry / n_lower ** 2 * EV)
            out["series_limit_nm"] = _r(limit * 1e9)
    if len(out) == 2:
        raise ToolError("invalid_input", "give a level or a transition (n_upper, n_lower)")
    return out


@tool("physics.quantum_well")
def quantum_well(
    system: Annotated[Literal["infinite_well", "harmonic_oscillator", "tunneling"], Field(
        description="Particle in a 1-D box, quantum harmonic oscillator, or tunneling "
        "through a rectangular barrier")],
    particle: Annotated[Literal[tuple(_PART)] | None, Field(  # type: ignore[valid-type]
        description="Sets the mass")] = "electron",
    mass_kg: Annotated[float | None, Field(ge=1e-36, le=1e6)] = None,
    width_nm: Annotated[float | None, Field(ge=1e-6, le=1e9, description="Box or barrier width")] = None,
    angular_frequency: Annotated[float | None, Field(ge=1e-6, le=1e20, description="Oscillator ω, rad/s")] = None,
    levels: Annotated[int, Field(ge=1, le=100)] = 4,
    energy_ev: Annotated[float | None, Field(ge=1e-12, le=1e9, description="Tunneling: particle energy")] = None,
    barrier_ev: Annotated[float | None, Field(ge=1e-12, le=1e9, description="Tunneling: barrier height")] = None,
) -> dict:
    """Simple quantum systems: energy levels of a particle in a 1-D infinite well
    En = n²h²/(8mL²) and the photon for each transition down, the quantum harmonic
    oscillator levels (n + ½)ħω, and the transmission probability for tunneling through a
    rectangular barrier (exact, with the WKB-style estimate)."""
    m = mass_kg if mass_kg is not None else _PART[particle or "electron"]
    if system == "infinite_well":
        _need(width_nm=width_nm)
        L = width_nm * 1e-9
        e1 = H * H / (8 * m * L * L)
        rows = [{"n": n, "energy_ev": _r(n * n * e1 / EV)} for n in range(1, levels + 1)]
        de = 3 * e1
        return {"ground_state_ev": _r(e1 / EV), "levels": rows,
                "transition_2_to_1": {"energy_ev": _r(de / EV),
                                      "wavelength_nm": _r(H * C / de * 1e9)}}
    if system == "harmonic_oscillator":
        _need(angular_frequency=angular_frequency)
        q = HBAR * angular_frequency
        return {"quantum_ev": _r(q / EV), "zero_point_energy_ev": _r(q / 2 / EV),
                "levels": [{"n": n, "energy_ev": _r((n + 0.5) * q / EV)} for n in range(levels)],
                "photon_wavelength_m": _r(2 * math.pi * C / angular_frequency)}
    _need(width_nm=width_nm, energy_ev=energy_ev, barrier_ev=barrier_ev)
    E, V, a = energy_ev * EV, barrier_ev * EV, width_nm * 1e-9
    if E < V:
        kappa = math.sqrt(2 * m * (V - E)) / HBAR
        x = kappa * a
        approx = 16 * E / V * (1 - E / V) * math.exp(-2 * x)
        if x > 300:          # sinh² overflows; the thick-barrier form is exact to 1e-260
            t = approx
        else:
            t = 1 / (1 + V * V * math.sinh(x) ** 2 / (4 * E * (V - E)))
        return {"regime": "tunneling (E < V)", "decay_constant_per_m": _r(kappa),
                "kappa_a": _r(x), "transmission_probability": _r(t) if t else 0.0,
                "thick_barrier_estimate": _r(approx) if approx else 0.0,
                "reflection_probability": _r(1 - t)}
    if E == V:
        t = 1 / (1 + (m * a * a * V) / (2 * HBAR * HBAR))
        return {"regime": "E = V", "transmission_probability": _r(t)}
    k2 = math.sqrt(2 * m * (E - V)) / HBAR
    t = 1 / (1 + V * V * math.sin(k2 * a) ** 2 / (4 * E * (E - V)))
    return {"regime": "above the barrier (E > V)", "transmission_probability": _r(t),
            "reflection_probability": _r(1 - t)}


def _isotope(spec: str):
    """'U-235', 'U235', '235U', 'He-4', 'n' (neutron), 'p' (proton = H-1)."""
    import periodictable as pt  # noqa: PLC0415
    s = spec.strip()
    if s.lower() in ("n", "neutron", "n-1", "n1"):
        return 0, 1, M_N_U, "n"
    if s.lower() in ("p", "proton"):
        s = "H-1"
    if s.lower() in ("d", "deuteron"):
        s = "H-2"
    if s.lower() in ("t", "triton"):
        s = "H-3"
    if s.lower() in ("alpha", "a"):
        s = "He-4"
    m = re.fullmatch(r"([A-Za-z]{1,2})-?(\d{1,3})", s) or re.fullmatch(r"(\d{1,3})-?([A-Za-z]{1,2})", s)
    if not m:
        raise ToolError("invalid_input", f"write isotopes like 'U-235' or 'He-4': {spec!r}")
    sym, a = (m.group(1), m.group(2)) if m.group(1).isalpha() else (m.group(2), m.group(1))
    sym = sym[0].upper() + sym[1:].lower()
    el = getattr(pt, sym, None)
    if el is None or not hasattr(el, "number") or el.number == 0:
        raise ToolError("invalid_input", f"unknown element {sym!r}")
    a = int(a)
    if a not in el.isotopes:
        raise ToolError("invalid_input", f"no data for {sym}-{a}")
    return el.number, a, float(el[a].mass), f"{sym}-{a}"


@tool("physics.nuclear_binding", rules=("periodictable",))
def nuclear_binding(
    isotope: Annotated[str | None, Field(max_length=20, description="e.g. 'Fe-56', 'U-235', "
                                         "'He-4'")] = None,
    nuclides_in: Annotated[list[Annotated[str, Field(max_length=20)]], Field(
        max_length=10, description="Reaction left side, e.g. ['H-2', 'H-3'] or ['n', 'U-235']")] = [],  # noqa: B006
    nuclides_out: Annotated[list[Annotated[str, Field(max_length=20)]], Field(
        max_length=10, description="Right side, e.g. ['He-4', 'n']")] = [],  # noqa: B006
) -> dict:
    """Nuclear binding energy and reaction energy: the mass defect, total binding energy
    and binding energy per nucleon of an isotope (Fe-56 is near the peak) from NIST atomic
    masses, and the Q-value of a nuclear reaction (fusion, fission, alpha or beta decay) with
    conservation of nucleon number and charge checked."""
    out: dict = {}
    if isotope:
        z, a, mass, name = _isotope(isotope)
        if a == 1 and z <= 1:
            raise ToolError("invalid_input", "a single nucleon has no binding energy")
        n = a - z
        defect = z * M_H_U + n * M_N_U - mass
        be = defect * U_MEV
        out["isotope"] = {"isotope": name, "protons": z, "neutrons": n, "atomic_mass_u": _r(mass, 12),
                          "mass_defect_u": _r(defect), "binding_energy_mev": _r(be),
                          "binding_energy_per_nucleon_mev": _r(be / a)}
    if nuclides_in or nuclides_out:
        if not nuclides_in or not nuclides_out:
            raise ToolError("invalid_input", "give both nuclides_in and nuclides_out")
        r = [_isotope(x) for x in nuclides_in]
        p = [_isotope(x) for x in nuclides_out]
        za, zb = sum(x[0] for x in r), sum(x[0] for x in p)
        aa, ab = sum(x[1] for x in r), sum(x[1] for x in p)
        if aa != ab:
            raise ToolError("invalid_input", f"nucleon number not conserved ({aa} -> {ab})")
        note = None
        if za != zb:
            if za - zb in (1, -1):
                note = ("charge changes by 1: a beta decay. With atomic masses, Q for beta-minus "
                        "is M(parent) - M(daughter); beta-plus subtracts two electron masses "
                        "(1.022 MeV)")
            else:
                raise ToolError("invalid_input", f"charge not conserved ({za} -> {zb})")
        dm = sum(x[2] for x in r) - sum(x[2] for x in p)
        q = dm * U_MEV
        if za - zb == 1:             # beta-plus (atomic masses): two electron masses
            q -= 2 * 0.51099895069
            note += "; electron capture would not subtract them"
        out["reaction"] = {"equation": " + ".join(x[3] for x in r) + " -> " + " + ".join(x[3] for x in p),
                           "mass_difference_u": _r(dm), "q_value_mev": _r(q),
                           "q_value_j": _r(q * 1e6 * EV),
                           "kind": "exothermic (releases energy)" if q > 0 else "endothermic",
                           "energy_per_kg_reactant_j": _r(q * 1e6 * EV / (sum(x[2] for x in r) * 1.66053906892e-27))}
        if note:
            out["reaction"]["note"] = note
    if not out:
        raise ToolError("invalid_input", "give an isotope or a reaction")
    return out


@tool("physics.radiation_shielding")
def radiation_shielding(
    initial_intensity: Annotated[float, Field(gt=0, le=1e30, description="Dose rate, count "
                                              "rate or intensity without the shield")] = 1.0,
    thickness: Annotated[float | None, Field(ge=0, le=1e6, description="Shield thickness (same "
                                             "unit as the half-value layer, e.g. cm)")] = None,
    half_value_layer: Annotated[float | None, Field(gt=0, le=1e6, description="Thickness that "
                                                    "halves the beam")] = None,
    tenth_value_layer: Annotated[float | None, Field(gt=0, le=1e6)] = None,
    attenuation_coefficient: Annotated[float | None, Field(gt=0, le=1e6, description="Linear μ "
                                                           "per unit thickness")] = None,
    target_intensity: Annotated[float | None, Field(gt=0, le=1e30, description="Thickness "
                                                    "needed to get down to this")] = None,
    distance: Annotated[float | None, Field(ge=1e-9, le=1e9, description="Reference distance from "
                                            "a point source")] = None,
    new_distance: Annotated[float | None, Field(ge=1e-9, le=1e9, description="Inverse-square "
                                                "change to this distance")] = None,
) -> dict:
    """Radiation shielding and distance: exponential attenuation I = I0 e^(-μx), from the
    linear attenuation coefficient, half-value layer or tenth-value layer; the shield
    thickness to reach a target dose rate; and the inverse-square law for a point source."""
    mu = attenuation_coefficient
    if mu is None and half_value_layer is not None:
        mu = math.log(2) / half_value_layer
    if mu is None and tenth_value_layer is not None:
        mu = math.log(10) / tenth_value_layer
    out: dict = {}
    i0 = initial_intensity
    if new_distance is not None:
        _need(distance=distance)
        i0 = i0 * (distance / new_distance) ** 2
        out["after_distance_change"] = _r(i0)
        out["distance_factor"] = _r((distance / new_distance) ** 2)
    if mu is not None:
        out.update({"attenuation_coefficient": _r(mu), "half_value_layer": _r(math.log(2) / mu),
                    "tenth_value_layer": _r(math.log(10) / mu)})
        if thickness is not None:
            f = math.exp(-mu * thickness)
            out.update({"transmitted_fraction": _r(f), "transmitted_intensity": _r(i0 * f),
                        "half_value_layers": _r(thickness * mu / math.log(2))})
        if target_intensity is not None:
            if target_intensity >= i0:
                out["thickness_needed"] = 0.0
            else:
                out["thickness_needed"] = _r(math.log(i0 / target_intensity) / mu)
    elif thickness is not None or target_intensity is not None:
        raise ToolError("invalid_input", "give attenuation_coefficient, half_value_layer or "
                        "tenth_value_layer")
    if not out:
        raise ToolError("invalid_input", "give a shield (μ or HVL with a thickness or target) or "
                        "a distance change")
    out["notes"] = ["Narrow-beam attenuation; broad beams through thick shields transmit more "
                    "(buildup). HVL depends on the material and photon energy (e.g. lead at "
                    "662 keV about 0.65 cm): take it from NIST XCOM or the source's data sheet."]
    return out


L_SUN = 3.828e26          # W, IAU nominal
PC_M = 3.0856775814913673e16
LY_M = 9.4607304725808e15
M_SUN = 1.98840987e30


@tool("physics.stellar")
def stellar(
    apparent_magnitude: Annotated[float | None, Field(ge=-30, le=40)] = None,
    absolute_magnitude: Annotated[float | None, Field(ge=-30, le=40)] = None,
    distance_pc: Annotated[float | None, Field(ge=1e-12, le=1e11, description="Distance in parsecs")] = None,
    distance_ly: Annotated[float | None, Field(ge=1e-12, le=1e11, description="Or light years")] = None,
    parallax_arcsec: Annotated[float | None, Field(gt=0, le=10)] = None,
    luminosity_solar: Annotated[float | None, Field(ge=1e-15, le=1e15, description="L / L_sun")] = None,
    radius_solar: Annotated[float | None, Field(ge=1e-9, le=1e5, description="R / R_sun")] = None,
    temperature_k: Annotated[float | None, Field(ge=1e-3, le=1e7, description="Surface temperature")] = None,
    mass_solar: Annotated[float | None, Field(gt=0, le=1e12, description="For the Schwarzschild "
                                              "radius")] = None,
    redshift_velocity_km_s: Annotated[float | None, Field(gt=0, le=3e5, description="Recession "
                                                          "velocity for Hubble's law")] = None,
    hubble_constant: Annotated[float, Field(gt=0, le=200, description="km/s/Mpc")] = 70.0,
) -> dict:
    """Stellar astronomy: distance from parallax (d = 1/p parsecs), the distance modulus
    m - M = 5 log10(d/10 pc) linking apparent and absolute magnitude, luminosity from radius
    and temperature (Stefan-Boltzmann) and the flux at Earth, the Schwarzschild radius
    2GM/c², and distance from Hubble's law v = H0 d."""
    out: dict = {}
    d = distance_pc
    if d is None and distance_ly is not None:
        d = distance_ly * LY_M / PC_M
    if d is None and parallax_arcsec is not None:
        d = 1 / parallax_arcsec
        out["distance_from_parallax_pc"] = _r(d)
    if d is None and apparent_magnitude is not None and absolute_magnitude is not None:
        d = 10 ** ((apparent_magnitude - absolute_magnitude + 5) / 5)
        out["distance_from_magnitudes_pc"] = _r(d)
    if d is not None:
        out.update({"distance_pc": _r(d), "distance_ly": _r(d * PC_M / LY_M),
                    "distance_m": _r(d * PC_M), "distance_modulus": _r(5 * math.log10(d / 10))})
        if apparent_magnitude is not None and absolute_magnitude is None:
            out["absolute_magnitude"] = _r(apparent_magnitude - 5 * math.log10(d / 10))
        if absolute_magnitude is not None and apparent_magnitude is None:
            out["apparent_magnitude"] = _r(absolute_magnitude + 5 * math.log10(d / 10))
    L = luminosity_solar
    if L is None and radius_solar is not None and temperature_k is not None:
        L = radius_solar ** 2 * (temperature_k / 5772) ** 4
        out["luminosity_from_radius_temperature_solar"] = _r(L)
    if L is not None:
        out["luminosity_w"] = _r(L * L_SUN)
        out["absolute_bolometric_magnitude"] = _r(4.74 - 2.5 * math.log10(L))
        if d is not None:
            out["flux_at_earth_w_m2"] = _r(L * L_SUN / (4 * math.pi * (d * PC_M) ** 2))
        if radius_solar is None and temperature_k is not None:
            out["radius_solar"] = _r(math.sqrt(L) * (5772 / temperature_k) ** 2)
        if temperature_k is None and radius_solar is not None:
            out["temperature_k"] = _r(5772 * (L / radius_solar ** 2) ** 0.25)
    if temperature_k is not None:
        out["peak_wavelength_nm"] = _r(2.897771955e-3 / temperature_k * 1e9)
    if mass_solar is not None:
        rs = 2 * G * mass_solar * M_SUN / C ** 2
        out["schwarzschild_radius_m"] = _r(rs)
        out["schwarzschild_radius_km"] = _r(rs / 1000)
    if redshift_velocity_km_s is not None:
        dm = redshift_velocity_km_s / hubble_constant
        out["hubble_distance_mpc"] = _r(dm)
        out["hubble_distance_ly"] = _r(dm * 1e6 * PC_M / LY_M)
        out["redshift_z_approx"] = _r(redshift_velocity_km_s / 299792.458)
        out["hubble_time_gyr"] = _r(PC_M * 1e6 / 1000 / hubble_constant / (3.15576e16))
    if not out:
        raise ToolError("invalid_input", "give a distance, parallax, magnitudes, luminosity, "
                        "radius and temperature, mass or recession velocity")
    return out
