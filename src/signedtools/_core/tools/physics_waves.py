# Copied from the SignedTools service by dev/sync_core.py: do not edit here.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Physics: standing waves and beats, sound intensity level, interference and diffraction,
polarization and Fresnel reflection, lens systems and optical instruments, point charges
(fields, potentials, forces), capacitors, magnetic fields of currents, charged particles in
fields, electromagnetic induction and resistivity. SI units; results to 10 significant
digits; exact SI constants where they exist."""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from signedtools._core.errors import ToolError
from signedtools._core.registry import tool
from signedtools._core.tools.physics import C, K_E, _r

EPS0 = 8.8541878188e-12      # F/m, CODATA 2022
MU0 = 1.25663706127e-6       # N/A², CODATA 2022
E_CHARGE = 1.602176634e-19   # C, exact
M_E = 9.1093837139e-31       # kg
M_P = 1.67262192595e-27      # kg
PARTICLES = {"electron": (M_E, -E_CHARGE), "proton": (M_P, E_CHARGE),
             "alpha": (6.6446573450e-27, 2 * E_CHARGE), "positron": (M_E, E_CHARGE),
             "deuteron": (3.3435837768e-27, E_CHARGE)}


def _need(**kw) -> None:
    missing = [k for k, v in kw.items() if v is None]
    if missing:
        raise ToolError("invalid_input", "give " + ", ".join(missing))


# ------------------------------------------------------------------------ standing waves

@tool("physics.standing_waves")
def standing_waves(
    system: Annotated[Literal["string", "open_pipe", "closed_pipe"], Field(
        description="string fixed at both ends; pipe open at both ends; pipe closed at one end")],
    length: Annotated[float, Field(gt=0, le=1e6, description="String or pipe length, m")],
    wave_speed: Annotated[float | None, Field(gt=0, le=1e9, description="m/s (default: from "
                                              "tension and linear density for a string, "
                                              "343 m/s sound in air for a pipe)")] = None,
    tension: Annotated[float | None, Field(gt=0, le=1e12, description="String tension, N")] = None,
    linear_density: Annotated[float | None, Field(gt=0, le=1e6, description="String mass per "
                                                  "length, kg/m")] = None,
    harmonics: Annotated[int, Field(ge=1, le=100, description="How many modes to list")] = 5,
    beat_with_hz: Annotated[float | None, Field(gt=0, le=1e9, description="Another frequency: "
                                                "the beat frequency with the fundamental")] = None,
    end_correction: Annotated[bool, Field(description="Pipes: add 0.6 r per open end (needs "
                                          "pipe_radius)")] = False,
    pipe_radius: Annotated[float | None, Field(gt=0, le=1e3)] = None,
) -> dict:
    """Standing waves and harmonics: wave speed on a string √(T/μ), the fundamental and
    overtones of a string fixed at both ends, a pipe open at both ends (all harmonics) or
    closed at one end (odd harmonics only), their wavelengths, and the beat frequency with
    another tone (tuning a guitar string, organ pipe length)."""
    if wave_speed is None:
        if system == "string":
            _need(tension=tension, linear_density=linear_density)
            wave_speed = math.sqrt(tension / linear_density)
        else:
            wave_speed = 343.0
    L = length
    if system != "string" and end_correction:
        _need(pipe_radius=pipe_radius)
        L += 0.6 * pipe_radius * (2 if system == "open_pipe" else 1)
    if system == "closed_pipe":
        ns = [2 * k - 1 for k in range(1, harmonics + 1)]
        f = [n * wave_speed / (4 * L) for n in ns]
        lam = [4 * L / n for n in ns]
    else:
        ns = list(range(1, harmonics + 1))
        f = [n * wave_speed / (2 * L) for n in ns]
        lam = [2 * L / n for n in ns]
    out = {"wave_speed_m_s": _r(wave_speed), "effective_length_m": _r(L),
           "fundamental_hz": _r(f[0]),
           "modes": [{"harmonic": n, "frequency_hz": _r(x), "wavelength_m": _r(w)}
                     for n, x, w in zip(ns, f, lam, strict=True)],
           "allowed_harmonics": "odd only" if system == "closed_pipe" else "all"}
    if beat_with_hz is not None:
        out["beat_frequency_hz"] = _r(abs(f[0] - beat_with_hz))
    return out


# --------------------------------------------------------------------------- sound level

class Source(BaseModel):
    model_config = ConfigDict(extra="forbid")
    level_db: Annotated[float, Field(ge=-100, le=300)]


@tool("physics.sound_level")
def sound_level(
    intensity_w_m2: Annotated[float | None, Field(gt=0, le=1e12, description="Sound intensity")] = None,
    level_db: Annotated[float | None, Field(ge=-100, le=300, description="Or the intensity "
                                            "level in dB (re 1e-12 W/m²)")] = None,
    source_power_w: Annotated[float | None, Field(gt=0, le=1e12, description="Point source "
                                                  "acoustic power")] = None,
    distance_m: Annotated[float | None, Field(ge=1e-6, le=1e7, description="Distance for the "
                                              "point source, or the reference distance")] = None,
    new_distance_m: Annotated[float | None, Field(ge=1e-6, le=1e7, description="Level at a new "
                                                  "distance (inverse-square law)")] = None,
    add_levels_db: Annotated[list[Annotated[float, Field(ge=-100, le=300)]], Field(max_length=1000, description="Several sources' "
                                                "levels to add incoherently")] = [],  # noqa: B006
    air_temperature_c: Annotated[float | None, Field(ge=-100, le=1000, description="Speed of "
                                                     "sound in air at this temperature")] = None,
) -> dict:
    """Sound intensity level and decibels: dB from intensity (and back), the intensity of a
    point source at a distance (inverse-square law, -6 dB per doubling), the level at a new
    distance, adding several sources' decibel levels, and the speed of sound in air at a
    temperature."""
    i0 = 1e-12
    out: dict = {}
    I = intensity_w_m2
    if I is None and level_db is not None:
        I = i0 * 10 ** (level_db / 10)
    if I is None and source_power_w is not None and distance_m is not None:
        I = source_power_w / (4 * math.pi * distance_m ** 2)
    if I is not None:
        out["intensity_w_m2"] = _r(I)
        out["level_db"] = _r(10 * math.log10(I / i0))
        out["pressure_amplitude_rms_pa"] = _r(math.sqrt(I * 413.3))
        if new_distance_m is not None:
            _need(distance_m=distance_m)
            I2 = I * (distance_m / new_distance_m) ** 2
            out["at_new_distance"] = {"distance_m": new_distance_m, "intensity_w_m2": _r(I2),
                                      "level_db": _r(10 * math.log10(I2 / i0)),
                                      "change_db": _r(20 * math.log10(distance_m / new_distance_m))}
    if add_levels_db:
        tot = sum(10 ** (x / 10) for x in add_levels_db)
        out["combined_level_db"] = _r(10 * math.log10(tot))
    if air_temperature_c is not None:
        out["speed_of_sound_m_s"] = _r(331.3 * math.sqrt(1 + air_temperature_c / 273.15))
    if not out:
        raise ToolError("invalid_input", "give an intensity, a level, a source power and "
                        "distance, levels to add, or an air temperature")
    out["notes"] = ["Reference intensity 1e-12 W/m²; pressure uses air impedance about 413 "
                    "Pa s/m (20 °C). Adding levels assumes incoherent sources."]
    return out


# ----------------------------------------------------------------- interference and optics

@tool("physics.interference")
def interference(
    setup: Annotated[Literal["double_slit", "single_slit", "grating", "thin_film", "resolution"],
                     Field(description="Young's double slit, single-slit diffraction, "
                           "diffraction grating, thin-film interference, or the Rayleigh "
                           "resolution limit of a circular aperture")],
    wavelength_nm: Annotated[float, Field(ge=1e-3, le=1e9, description="Wavelength in vacuum")] = 550,
    slit_separation_m: Annotated[float | None, Field(gt=0, le=10, description="Double slit d")] = None,
    slit_width_m: Annotated[float | None, Field(gt=0, le=10, description="Single slit a")] = None,
    lines_per_mm: Annotated[float | None, Field(ge=1e-3, le=1e5, description="Grating")] = None,
    screen_distance_m: Annotated[float | None, Field(gt=0, le=1e6, description="Slit to screen L")] = None,
    orders: Annotated[int, Field(ge=1, le=50)] = 3,
    film_thickness_nm: Annotated[float | None, Field(gt=0, le=1e7)] = None,
    film_index: Annotated[float | None, Field(ge=1, le=5)] = None,
    index_above: Annotated[float, Field(ge=1, le=5)] = 1.0,
    index_below: Annotated[float, Field(ge=1, le=5)] = 1.52,
    aperture_diameter_m: Annotated[float | None, Field(gt=0, le=1e3)] = None,
) -> dict:
    """Interference and diffraction of light: Young's double-slit bright and dark fringe
    angles and positions and fringe spacing, single-slit diffraction minima and central
    maximum width, diffraction grating orders (d sin θ = mλ), thin-film interference
    (soap bubble, anti-reflection coating: which wavelengths reflect strongly or are
    cancelled), and the Rayleigh resolution limit 1.22 λ/D."""
    lam = wavelength_nm * 1e-9
    out: dict = {"setup": setup, "wavelength_nm": wavelength_nm}

    def angle_rows(d, kind_max, start):
        rows = []
        for m in range(start, orders + 1):
            s = (m if kind_max else m + 0.5) * lam / d
            if s > 1:
                break
            th = math.asin(s)
            row = {"order": m, "angle_deg": _r(math.degrees(th))}
            if screen_distance_m:
                row["position_m"] = _r(screen_distance_m * math.tan(th))
            rows.append(row)
        return rows
    if setup == "double_slit":
        _need(slit_separation_m=slit_separation_m)
        d = slit_separation_m
        out["bright_fringes"] = angle_rows(d, True, 0)
        out["dark_fringes"] = angle_rows(d, False, 0)
        if screen_distance_m:
            out["fringe_spacing_small_angle_m"] = _r(lam * screen_distance_m / d)
    elif setup == "single_slit":
        _need(slit_width_m=slit_width_m)
        a = slit_width_m
        out["dark_fringes"] = angle_rows(a, True, 1)
        if lam / a < 1:
            th = math.asin(lam / a)
            out["central_max_angular_width_deg"] = _r(2 * math.degrees(th))
            if screen_distance_m:
                out["central_max_width_m"] = _r(2 * screen_distance_m * math.tan(th))
        else:
            out["note"] = "slit narrower than the wavelength: no minima, light spreads widely"
    elif setup == "grating":
        _need(lines_per_mm=lines_per_mm)
        d = 1e-3 / lines_per_mm
        out["line_spacing_m"] = _r(d)
        out["maxima"] = angle_rows(d, True, 0)
        out["highest_order"] = int(min(math.floor(d / lam + 1e-12), 10**9))
    elif setup == "thin_film":
        _need(film_thickness_nm=film_thickness_nm, film_index=film_index)
        t, n = film_thickness_nm, film_index
        flips = (film_index > index_above) + (index_below > film_index)
        shift = flips % 2 == 1     # one half-wave shift: constructive at 2nt = (m+1/2) λ
        strong, weak = [], []
        for m in range(0, 200):
            lc = 2 * n * t / (m + 0.5) if shift else (2 * n * t / m if m else None)
            ld = 2 * n * t / m if shift and m else (2 * n * t / (m + 0.5) if not shift else None)
            if lc and 380 <= lc <= 780:
                strong.append(_r(lc))
            if ld and 380 <= ld <= 780:
                weak.append(_r(ld))
            if (lc or 1e9) < 380 and (ld or 1e9) < 380:
                break
        out.update({"phase_flips": flips,
                    "reflected_strongly_nm_visible": strong,
                    "cancelled_in_reflection_nm_visible": weak,
                    "condition": ("2nt = (m + ½)λ constructive" if shift else
                                  "2nt = mλ constructive")})
        if shift:
            out["quarter_wave_thickness_nm"] = None
        else:
            out["quarter_wave_thickness_nm"] = _r(wavelength_nm / (4 * n))
            out["note"] = (f"anti-reflection at {wavelength_nm:g} nm needs t = λ/(4n) = "
                           f"{wavelength_nm / (4 * n):.4g} nm and ideally n = "
                           f"√(n_above n_below) = {math.sqrt(index_above * index_below):.4g}")
        if shift:
            out.pop("quarter_wave_thickness_nm")
    else:
        _need(aperture_diameter_m=aperture_diameter_m)
        th = 1.22 * lam / aperture_diameter_m
        out["angular_resolution_rad"] = _r(th)
        out["angular_resolution_arcsec"] = _r(math.degrees(th) * 3600)
        if screen_distance_m:
            out["smallest_separation_at_distance_m"] = _r(th * screen_distance_m)
    return out


@tool("physics.polarization")
def polarization(
    n1: Annotated[float, Field(ge=1, le=10, description="Refractive index of the incident "
                               "medium")] = 1.0,
    n2: Annotated[float, Field(ge=1, le=10, description="Second medium (glass 1.5, water "
                               "1.333)")] = 1.5,
    incidence_deg: Annotated[float | None, Field(ge=0, lt=90, description="For the Fresnel "
                                                 "reflectance")] = None,
    intensity_in: Annotated[float, Field(gt=0, le=1e15, description="Light reaching the "
                                         "polarizers")] = 1.0,
    polarizer_angles_deg: Annotated[list[float], Field(max_length=100, description="Malus's "
                                                       "law: transmission axes of successive "
                                                       "polarizers")] = [],  # noqa: B006
    unpolarized: Annotated[bool, Field(description="Incoming light unpolarized (first "
                                       "polarizer passes half)")] = True,
) -> dict:
    """Polarization of light: Malus's law I = I0 cos²θ through a chain of polarizers
    (unpolarized light loses half at the first), Brewster's angle tan θB = n2/n1, the
    critical angle, and the Fresnel reflectance for s and p polarization at an angle of
    incidence."""
    out: dict = {"brewster_angle_deg": _r(math.degrees(math.atan2(n2, n1)))}
    if n1 > n2:
        out["critical_angle_deg"] = _r(math.degrees(math.asin(n2 / n1)))
    if incidence_deg is not None:
        ti = math.radians(incidence_deg)
        st = n1 * math.sin(ti) / n2
        if st >= 1:
            out["fresnel"] = {"total_internal_reflection": True, "reflectance_s": 1.0,
                              "reflectance_p": 1.0}
        else:
            tt = math.asin(st)
            ci, ct = math.cos(ti), math.cos(tt)
            rs = ((n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)) ** 2
            rp = ((n1 * ct - n2 * ci) / (n1 * ct + n2 * ci)) ** 2
            out["fresnel"] = {"refraction_angle_deg": _r(math.degrees(tt)),
                              "reflectance_s": _r(rs), "reflectance_p": _r(rp),
                              "reflectance_unpolarized": _r((rs + rp) / 2),
                              "transmittance_unpolarized": _r(1 - (rs + rp) / 2)}
    if polarizer_angles_deg:
        I = intensity_in
        steps = []
        prev = None
        for k, a in enumerate(polarizer_angles_deg):
            if k == 0 and unpolarized:
                I = I / 2
            elif prev is not None:
                I = I * math.cos(math.radians(a - prev)) ** 2
            steps.append({"polarizer": k + 1, "axis_deg": a, "intensity_after": _r(I)})
            prev = a
        if not unpolarized and polarizer_angles_deg:
            steps[0]["note"] = "polarized light assumed aligned with the first axis"
        out["malus"] = {"steps": steps, "transmitted_intensity": _r(I),
                        "transmitted_fraction": _r(I / intensity_in)}
    return out


@tool("physics.lens_system")
def lens_system(
    mode: Annotated[Literal["lensmaker", "two_lenses", "magnifier", "microscope", "telescope"],
                    Field(description="What to compute")],
    focal_length_1: Annotated[float | None, Field(ge=-1e6, le=1e6, description="m (negative "
                                                  "for diverging)")] = None,
    focal_length_2: Annotated[float | None, Field(ge=-1e6, le=1e6)] = None,
    separation: Annotated[float | None, Field(ge=0, le=1e6, description="Distance between "
                                              "lenses, m")] = None,
    object_distance: Annotated[float | None, Field(gt=0, le=1e9, description="Object to "
                                                   "first lens, m")] = None,
    refractive_index: Annotated[float | None, Field(gt=1, le=5, description="Lensmaker: lens "
                                                    "material")] = None,
    radius_1: Annotated[float | None, Field(ge=-1e6, le=1e6, description="Lensmaker: first "
                                            "surface radius (+ if center is beyond the "
                                            "lens); 0 = flat")] = None,
    radius_2: Annotated[float | None, Field(ge=-1e6, le=1e6)] = None,
    near_point: Annotated[float, Field(gt=0, le=10, description="Near point, m")] = 0.25,
    tube_length: Annotated[float | None, Field(gt=0, le=10, description="Microscope tube "
                                               "length, m")] = None,
) -> dict:
    """Lens systems and optical instruments: the lensmaker's equation
    1/f = (n-1)(1/R1 - 1/R2), two thin lenses in series (final image position and total
    magnification, combined focal length), and the magnification of a simple magnifier,
    compound microscope and refracting telescope."""
    out: dict = {"mode": mode}
    if mode == "lensmaker":
        _need(refractive_index=refractive_index, radius_1=radius_1, radius_2=radius_2)
        c1 = 0 if radius_1 == 0 else 1 / radius_1
        c2 = 0 if radius_2 == 0 else 1 / radius_2
        p = (refractive_index - 1) * (c1 - c2)
        if p == 0:
            raise ToolError("infeasible", "zero power: the lens neither converges nor diverges")
        out.update({"focal_length_m": _r(1 / p), "power_diopters": _r(p),
                    "type": "converging" if p > 0 else "diverging"})
        return out
    if mode == "two_lenses":
        _need(focal_length_1=focal_length_1, focal_length_2=focal_length_2, separation=separation)
        f1, f2, d = focal_length_1, focal_length_2, separation
        if f1 == 0 or f2 == 0:
            raise ToolError("invalid_input", "focal lengths cannot be zero")
        den = f1 + f2 - d
        if den != 0:
            out["combined_focal_length_m"] = _r(f1 * f2 / den)
        out["combined_power_diopters"] = _r(1 / f1 + 1 / f2 - d / (f1 * f2))
        if object_distance is not None:
            do = object_distance
            if do == f1:
                raise ToolError("infeasible", "object at the first focal point: image at infinity")
            di1 = 1 / (1 / f1 - 1 / do)
            m1 = -di1 / do
            do2 = d - di1
            if abs(do2) <= 1e-9 * max(abs(d), abs(di1)):
                do2, di2, m2 = 0.0, 0.0, 1.0       # first image sits on the second lens
            elif abs(do2 - f2) <= 1e-12 * abs(f2):
                raise ToolError("infeasible", "final image at infinity")
            else:
                di2 = 1 / (1 / f2 - 1 / do2)
                m2 = -di2 / do2
            out.update({"image_1_distance_m": _r(di1), "magnification_1": _r(m1),
                        "object_2_distance_m": _r(do2),
                        "virtual_object_for_lens_2": do2 < 0,
                        "final_image_distance_from_lens_2_m": _r(di2),
                        "total_magnification": _r(m1 * m2),
                        "final_image": ("real" if di2 > 0 else "virtual") + ", " +
                        ("upright" if m1 * m2 > 0 else "inverted")})
        return out
    if not focal_length_1 or (mode != "magnifier" and not focal_length_2):
        raise ToolError("invalid_input", "give non-zero focal lengths")
    if mode == "magnifier":
        f = focal_length_1
        out.update({"angular_magnification_relaxed": _r(near_point / f),
                    "angular_magnification_at_near_point": _r(1 + near_point / f)})
        return out
    if mode == "microscope":
        _need(focal_length_1=focal_length_1, focal_length_2=focal_length_2)
        fo, fe = focal_length_1, focal_length_2
        L = tube_length if tube_length is not None else separation
        if L is None:
            raise ToolError("invalid_input", "give tube_length (or separation)")
        mo = -L / fo
        me = near_point / fe
        out.update({"objective_magnification": _r(mo), "eyepiece_magnification": _r(me),
                    "total_magnification": _r(mo * me)})
        return out
    _need(focal_length_1=focal_length_1, focal_length_2=focal_length_2)
    fo, fe = focal_length_1, focal_length_2
    out.update({"angular_magnification": _r(-fo / fe), "tube_length_m": _r(fo + fe)})
    return out


# ------------------------------------------------------------------------ electrostatics

class Charge(BaseModel):
    model_config = ConfigDict(extra="forbid")
    q: Annotated[float, Field(ge=-1e6, le=1e6, description="Charge, C (1 µC = 1e-6)")]
    x: Annotated[float, Field(ge=-1e9, le=1e9)]
    y: Annotated[float, Field(ge=-1e9, le=1e9)] = 0
    z: Annotated[float, Field(ge=-1e9, le=1e9)] = 0


@tool("physics.point_charges")
def point_charges(
    charges: Annotated[list[Charge], Field(min_length=1, max_length=200)],
    field_point: Annotated[list[float] | None, Field(min_length=2, max_length=3, description=
                                                     "[x, y] or [x, y, z] where to find E and V")] = None,
    relative_permittivity: Annotated[float, Field(ge=1, le=1e5)] = 1.0,
) -> dict:
    """Systems of point charges (Coulomb's law, superposition): the net electric force on
    each charge, the electric field vector and potential at a point, and the total
    electrostatic potential energy, in 1-D, 2-D or 3-D."""
    k = K_E / relative_permittivity
    pts = [(c.q, (c.x, c.y, c.z)) for c in charges]
    for i in range(len(pts)):
        for j in range(i):
            if pts[i][1] == pts[j][1]:
                raise ToolError("invalid_input", f"charges {j + 1} and {i + 1} are at the same point")
    forces, U = [], 0.0
    for i, (qi, pi) in enumerate(pts):
        F = [0.0, 0.0, 0.0]
        for j, (qj, pj) in enumerate(pts):
            if i == j:
                continue
            d = [pi[a] - pj[a] for a in range(3)]
            r = math.sqrt(sum(x * x for x in d))
            f = k * qi * qj / r ** 3
            for a in range(3):
                F[a] += f * d[a]
            if j < i:
                U += k * qi * qj / r
        mag = math.sqrt(sum(x * x for x in F))
        forces.append({"charge": i + 1, "force_n": [_r(x) for x in F], "magnitude_n": _r(mag),
                       "direction_deg_xy": _r(math.degrees(math.atan2(F[1], F[0]))) if mag else None})
    out: dict = {"forces": forces, "potential_energy_j": _r(U)}
    if field_point is not None:
        p = list(field_point) + [0.0] * (3 - len(field_point))
        E = [0.0, 0.0, 0.0]
        V = 0.0
        for q, pc in pts:
            d = [p[a] - pc[a] for a in range(3)]
            r = math.sqrt(sum(x * x for x in d))
            if r == 0:
                raise ToolError("invalid_input", "the field point is on a charge")
            for a in range(3):
                E[a] += k * q * d[a] / r ** 3
            V += k * q / r
        out["field_at_point"] = {"e_field_n_c": [_r(x) for x in E],
                                 "magnitude_n_c": _r(math.sqrt(sum(x * x for x in E))),
                                 "potential_v": _r(V)}
    return out


@tool("physics.capacitor")
def capacitor(
    geometry: Annotated[Literal["parallel_plate", "cylindrical", "spherical", "isolated_sphere"],
                        Field(description="Capacitor shape")] = "parallel_plate",
    plate_area: Annotated[float | None, Field(gt=0, le=1e6, description="m²")] = None,
    separation: Annotated[float | None, Field(gt=0, le=1e3, description="Gap d, m")] = None,
    inner_radius: Annotated[float | None, Field(gt=0, le=1e6, description="m")] = None,
    outer_radius: Annotated[float | None, Field(gt=0, le=1e6, description="m")] = None,
    length: Annotated[float | None, Field(gt=0, le=1e6, description="Cylinder length, m")] = None,
    relative_permittivity: Annotated[float, Field(ge=1, le=1e5, description="Dielectric "
                                                  "constant κ (air 1.0006, PTFE 2.1, glass "
                                                  "4-10, water 80)")] = 1.0,
    voltage: Annotated[float | None, Field(ge=-1e9, le=1e9, description="Applied voltage V")] = None,
    charge: Annotated[float | None, Field(ge=-1e6, le=1e6, description="Or the charge, C")] = None,
    dielectric_strength_v_m: Annotated[float | None, Field(gt=0, le=1e12, description=
                                                           "Breakdown field of the dielectric "
                                                           "(air about 3e6)")] = None,
) -> dict:
    """Capacitance from geometry: parallel plates C = κε0A/d, coaxial cylinder, concentric
    spheres and an isolated sphere, with a dielectric; with a voltage or charge, the charge,
    stored energy ½CV², energy density, electric field and the breakdown voltage."""
    eps = EPS0 * relative_permittivity
    if geometry == "parallel_plate":
        _need(plate_area=plate_area, separation=separation)
        c = eps * plate_area / separation
    elif geometry == "cylindrical":
        _need(inner_radius=inner_radius, outer_radius=outer_radius, length=length)
        if outer_radius <= inner_radius:
            raise ToolError("invalid_input", "outer_radius must exceed inner_radius")
        c = 2 * math.pi * eps * length / math.log(outer_radius / inner_radius)
    elif geometry == "spherical":
        _need(inner_radius=inner_radius, outer_radius=outer_radius)
        if outer_radius <= inner_radius:
            raise ToolError("invalid_input", "outer_radius must exceed inner_radius")
        c = 4 * math.pi * eps * inner_radius * outer_radius / (outer_radius - inner_radius)
    else:
        _need(outer_radius=outer_radius)
        c = 4 * math.pi * eps * outer_radius
    out: dict = {"capacitance_f": _r(c), "capacitance_pf": _r(c * 1e12)}
    v = voltage if voltage is not None else (charge / c if charge is not None else None)
    if v is not None:
        q = c * v
        out.update({"voltage_v": _r(v), "charge_c": _r(q), "energy_j": _r(0.5 * c * v * v)})
        if geometry == "parallel_plate":
            e = abs(v) / separation
            out["electric_field_v_m"] = _r(e)
            out["energy_density_j_m3"] = _r(0.5 * eps * e * e)
            out["surface_charge_density_c_m2"] = _r(abs(q) / plate_area)
    if dielectric_strength_v_m is not None and geometry == "parallel_plate":
        out["breakdown_voltage_v"] = _r(dielectric_strength_v_m * separation)
    return out


# ------------------------------------------------------------------------- magnetism

@tool("physics.magnetic_field")
def magnetic_field(
    source: Annotated[Literal["long_wire", "loop_center", "loop_axis", "solenoid", "toroid",
                              "parallel_wires"], Field(description="Current geometry")],
    current: Annotated[float, Field(ge=-1e9, le=1e9, description="A")],
    distance: Annotated[float | None, Field(gt=0, le=1e9, description="From the wire, or along "
                                            "the loop axis, m")] = None,
    radius: Annotated[float | None, Field(gt=0, le=1e6, description="Loop radius, or toroid "
                                          "mean radius, m")] = None,
    turns: Annotated[int, Field(ge=1, le=10**9)] = 1,
    length: Annotated[float | None, Field(gt=0, le=1e6, description="Solenoid length, or the "
                                          "wire length for the force, m")] = None,
    current_2: Annotated[float | None, Field(ge=-1e9, le=1e9, description="Second wire")] = None,
    relative_permeability: Annotated[float, Field(ge=1e-6, le=1e7, description="Core μr "
                                                  "(iron 200-5000)")] = 1.0,
) -> dict:
    """Magnetic field of currents (Biot-Savart and Ampère's law): a long straight wire
    B = μ0I/(2πr), the center and axis of a circular loop or coil, a solenoid B = μ0nI, a
    toroid, and the force per length between two parallel wires."""
    mu = MU0 * relative_permeability
    I = current
    if source == "long_wire":
        _need(distance=distance)
        b = mu * I / (2 * math.pi * distance)
    elif source == "loop_center":
        _need(radius=radius)
        b = mu * turns * I / (2 * radius)
    elif source == "loop_axis":
        _need(radius=radius, distance=distance)
        b = mu * turns * I * radius ** 2 / (2 * (radius ** 2 + distance ** 2) ** 1.5)
    elif source == "solenoid":
        _need(length=length)
        b = mu * turns / length * I
    elif source == "toroid":
        _need(radius=radius)
        b = mu * turns * I / (2 * math.pi * radius)
    else:
        _need(distance=distance, current_2=current_2)
        f = mu * I * current_2 / (2 * math.pi * distance)
        out = {"force_per_length_n_m": _r(abs(f)),
               "interaction": "attract" if I * current_2 > 0 else "repel" if I * current_2 < 0 else "none",
               "field_of_wire_1_at_wire_2_t": _r(mu * I / (2 * math.pi * distance))}
        if length:
            out["force_n"] = _r(abs(f) * length)
        return out
    out = {"field_t": _r(b), "field_gauss": _r(b * 1e4), "field_mt": _r(b * 1e3)}
    if source == "solenoid":
        out["turns_per_meter"] = _r(turns / length)
        out["notes"] = ["Ideal long solenoid (length much greater than radius), field inside."]
    out["earth_field_comparison"] = _r(abs(b) / 50e-6)
    return out


@tool("physics.charged_particle")
def charged_particle(
    particle: Annotated[Literal[tuple(PARTICLES)] | None, Field(  # type: ignore[valid-type]
        description="Common particle (sets mass and charge)")] = "electron",
    mass_kg: Annotated[float | None, Field(ge=1e-36, le=1e3)] = None,
    charge_c: Annotated[float | None, Field(ge=-1e3, le=1e3)] = None,
    speed: Annotated[float | None, Field(ge=1e-9, lt=C, description="m/s")] = None,
    accelerating_voltage: Annotated[float | None, Field(ge=1e-12, le=1e12, description="Or "
                                                        "accelerated from rest through this "
                                                        "voltage, V")] = None,
    b_field_t: Annotated[float | None, Field(ge=1e-15, le=1e4, description="Magnetic field, T")] = None,
    e_field_v_m: Annotated[float | None, Field(ge=1e-12, le=1e13, description="Electric field, V/m")] = None,
    angle_deg: Annotated[float, Field(ge=0, le=180, description="Angle between velocity and B")] = 90,
) -> dict:
    """Charged particle in electric and magnetic fields: speed after acceleration through
    a voltage (relativistic), the Lorentz force qvB sinθ, cyclotron radius, frequency and
    period, helix pitch, the velocity selector speed E/B, and the acceleration in an
    electric field (mass spectrometer, cyclotron, CRT)."""
    m = mass_kg if mass_kg is not None else PARTICLES[particle or "electron"][0]
    q = charge_c if charge_c is not None else PARTICLES[particle or "electron"][1]
    if q == 0:
        raise ToolError("invalid_input", "a neutral particle feels no electromagnetic force")
    out: dict = {"mass_kg": m, "charge_c": q}
    v = speed
    gamma = None
    if v is None and accelerating_voltage is not None:
        ke = abs(q) * accelerating_voltage
        gamma = 1 + ke / (m * C * C)
        v = C * math.sqrt(-math.expm1(-2 * math.log(gamma)))
        out["kinetic_energy_j"] = _r(ke)
        out["kinetic_energy_ev"] = _r(ke / E_CHARGE)
        out["speed_classical_m_s"] = _r(math.sqrt(2 * ke / m))
    if v is not None:
        if gamma is None:
            gamma = 1 / math.sqrt(1 - (v / C) ** 2)
        out["speed_m_s"] = _r(v)
        out["fraction_of_c"] = _r(v / C)
        out["lorentz_factor"] = _r(gamma)
        p = gamma * m * v
        out["momentum_kg_m_s"] = _r(p)
    if b_field_t is not None:
        w = abs(q) * b_field_t / m
        out["cyclotron_frequency_hz_nonrelativistic"] = _r(w / (2 * math.pi))
        if v is not None:
            th = math.radians(angle_deg)
            vperp, vpar = v * math.sin(th), v * math.cos(th)
            out["magnetic_force_n"] = _r(abs(q) * v * b_field_t * math.sin(th))
            if vperp > 0:
                r = gamma * m * vperp / (abs(q) * b_field_t)
                period = 2 * math.pi * gamma * m / (abs(q) * b_field_t)
                out["radius_m"] = _r(r)
                out["period_s"] = _r(period)
                out["frequency_hz"] = _r(1 / period)
                if abs(vpar) > 1e-9 * v:
                    out["helix_pitch_m"] = _r(abs(vpar) * period)
            if e_field_v_m is not None:
                out["velocity_selector_speed_m_s"] = _r(e_field_v_m / b_field_t)
                out["passes_undeflected"] = abs(e_field_v_m / b_field_t - v) / v < 1e-3
    if e_field_v_m is not None:
        out["electric_force_n"] = _r(abs(q) * e_field_v_m)
        out["acceleration_m_s2"] = _r(abs(q) * e_field_v_m / m)
    if len(out) <= 2:
        raise ToolError("invalid_input", "give a speed or voltage, and a field")
    return out


@tool("physics.induction")
def induction(
    mode: Annotated[Literal["faraday", "motional_emf", "solenoid_inductance", "rl_circuit",
                            "transformer", "generator"], Field(description="What to compute")],
    turns: Annotated[int, Field(ge=1, le=10**9)] = 1,
    flux_change_wb: Annotated[float | None, Field(ge=-1e9, le=1e9, description="Faraday: ΔΦ "
                                                  "per turn")] = None,
    b_initial_t: Annotated[float | None, Field(ge=-1e4, le=1e4)] = None,
    b_final_t: Annotated[float | None, Field(ge=-1e4, le=1e4)] = None,
    area_m2: Annotated[float | None, Field(gt=0, le=1e6)] = None,
    time_s: Annotated[float | None, Field(gt=0, le=1e9, description="Over this time, or for "
                                          "the RL current at a time")] = None,
    b_field_t: Annotated[float | None, Field(gt=0, le=1e4)] = None,
    rod_length_m: Annotated[float | None, Field(gt=0, le=1e6)] = None,
    speed_m_s: Annotated[float | None, Field(gt=0, le=1e8)] = None,
    length_m: Annotated[float | None, Field(gt=0, le=1e6, description="Solenoid length")] = None,
    relative_permeability: Annotated[float, Field(ge=1e-6, le=1e7)] = 1.0,
    inductance_h: Annotated[float | None, Field(gt=0, le=1e9)] = None,
    resistance_ohm: Annotated[float | None, Field(gt=0, le=1e12)] = None,
    voltage_v: Annotated[float | None, Field(ge=-1e9, le=1e9, description="Source voltage "
                                             "(RL) or primary voltage (transformer)")] = None,
    secondary_turns: Annotated[int | None, Field(ge=1, le=10**9)] = None,
    primary_current_a: Annotated[float | None, Field(ge=0, le=1e9)] = None,
    rpm: Annotated[float | None, Field(gt=0, le=1e7, description="Generator speed")] = None,
) -> dict:
    """Electromagnetic induction: Faraday's law EMF = -N ΔΦ/Δt, motional EMF BLv, the
    inductance of a solenoid μ0μrN²A/l and its stored energy, the RL circuit time constant
    and current rise, the ideal transformer voltage and current ratios, and the peak EMF of
    an AC generator NBAω."""
    out: dict = {"mode": mode}
    if mode == "faraday":
        dphi = flux_change_wb
        if dphi is None:
            _need(b_initial_t=b_initial_t, b_final_t=b_final_t, area_m2=area_m2)
            dphi = (b_final_t - b_initial_t) * area_m2
        _need(time_s=time_s)
        emf = -turns * dphi / time_s
        out.update({"flux_change_wb": _r(dphi), "emf_v": _r(emf)})
        if resistance_ohm:
            out["induced_current_a"] = _r(emf / resistance_ohm)
            out["charge_moved_c"] = _r(abs(turns * dphi / resistance_ohm))
        out["notes"] = ["The minus sign is Lenz's law: the induced current opposes the change."]
    elif mode == "motional_emf":
        _need(b_field_t=b_field_t, rod_length_m=rod_length_m, speed_m_s=speed_m_s)
        emf = b_field_t * rod_length_m * speed_m_s
        out["emf_v"] = _r(emf)
        if resistance_ohm:
            i = emf / resistance_ohm
            out.update({"current_a": _r(i), "retarding_force_n": _r(i * rod_length_m * b_field_t),
                        "power_w": _r(emf * i)})
    elif mode == "solenoid_inductance":
        _need(area_m2=area_m2, length_m=length_m)
        L = MU0 * relative_permeability * turns ** 2 * area_m2 / length_m
        out["inductance_h"] = _r(L)
        out["inductance_mh"] = _r(L * 1e3)
        if primary_current_a is not None:
            out["stored_energy_j"] = _r(0.5 * L * primary_current_a ** 2)
    elif mode == "rl_circuit":
        _need(inductance_h=inductance_h, resistance_ohm=resistance_ohm)
        tau = inductance_h / resistance_ohm
        out["time_constant_s"] = _r(tau)
        if voltage_v is not None:
            imax = voltage_v / resistance_ohm
            out["final_current_a"] = _r(imax)
            out["final_energy_j"] = _r(0.5 * inductance_h * imax ** 2)
            if time_s is not None:
                out["current_rising_at_time_a"] = _r(imax * -math.expm1(-time_s / tau))
                out["current_decaying_at_time_a"] = _r(imax * math.exp(-time_s / tau))
        out["time_to_99_percent_s"] = _r(tau * math.log(100))
    elif mode == "transformer":
        _need(secondary_turns=secondary_turns, voltage_v=voltage_v)
        ratio = secondary_turns / turns
        out.update({"turns_ratio_secondary_to_primary": _r(ratio),
                    "secondary_voltage_v": _r(voltage_v * ratio),
                    "type": "step-up" if ratio > 1 else "step-down" if ratio < 1 else "isolation"})
        if primary_current_a is not None:
            out["secondary_current_a"] = _r(primary_current_a / ratio)
            out["power_w"] = _r(abs(voltage_v) * primary_current_a)
        out["notes"] = ["Ideal transformer: no losses, Vp Ip = Vs Is."]
    else:
        _need(b_field_t=b_field_t, area_m2=area_m2, rpm=rpm)
        w = rpm * 2 * math.pi / 60
        peak = turns * b_field_t * area_m2 * w
        out.update({"angular_speed_rad_s": _r(w), "frequency_hz": _r(rpm / 60),
                    "peak_emf_v": _r(peak), "rms_emf_v": _r(peak / math.sqrt(2))})
    return out


# ---------------------------------------------------------------------------- resistivity

# resistivity at 20 °C (ohm m) and temperature coefficient (1/K), common reference values
_RHO = {"silver": (1.59e-8, 0.0038), "copper": (1.68e-8, 0.00404),
        "annealed_copper_iacs": (1.7241e-8, 0.00393), "gold": (2.44e-8, 0.0034),
        "aluminum": (2.65e-8, 0.00429), "tungsten": (5.60e-8, 0.0045),
        "zinc": (5.90e-8, 0.0037), "nickel": (6.99e-8, 0.006), "brass": (7.0e-8, 0.0015),
        "iron": (9.71e-8, 0.00651), "platinum": (1.06e-7, 0.00392), "tin": (1.09e-7, 0.0045),
        "lead": (2.2e-7, 0.0039), "stainless_steel": (6.9e-7, 0.00094),
        "constantan": (4.9e-7, 0.000008), "manganin": (4.82e-7, 0.000002),
        "nichrome": (1.10e-6, 0.0004), "mercury": (9.8e-7, 0.0009),
        "graphite": (3.5e-5, -0.0005)}


@tool("physics.resistivity")
def resistivity(
    material: Annotated[Literal[tuple(_RHO)] | None, Field(  # type: ignore[valid-type]
        description="Conductor (20 °C values)")] = "copper",
    resistivity_ohm_m: Annotated[float | None, Field(gt=0, le=1e20, description="Or ρ")] = None,
    length_m: Annotated[float | None, Field(gt=0, le=1e9)] = None,
    area_m2: Annotated[float | None, Field(ge=1e-18, le=1e3, description="Cross-section")] = None,
    diameter_m: Annotated[float | None, Field(ge=1e-9, le=10, description="Or the round wire "
                                              "diameter")] = None,
    resistance_ohm: Annotated[float | None, Field(gt=0, le=1e18, description="Measured "
                                                  "resistance: solve for the length")] = None,
    temperature_c: Annotated[float, Field(ge=-273, le=3000, description="Operating temperature")] = 20,
    current_a: Annotated[float | None, Field(ge=0, le=1e7, description="For the voltage drop, "
                                             "power and current density")] = None,
) -> dict:
    """Wire resistance from resistivity R = ρL/A for copper, aluminum, silver, nichrome,
    tungsten and other conductors, adjusted to temperature R = R20(1 + αΔT), or the length of
    wire for a given resistance (a heating element), with the voltage drop, power and current
    density at a current."""
    if resistivity_ohm_m is not None:
        rho20, alpha = resistivity_ohm_m, 0.0
    else:
        rho20, alpha = _RHO[material or "copper"]
    rho = rho20 * (1 + alpha * (temperature_c - 20))
    if rho <= 0:
        raise ToolError("out_of_range", "temperature outside the linear model's range")
    a = area_m2 if area_m2 is not None else (math.pi * diameter_m ** 2 / 4 if diameter_m else None)
    _need(area=a)
    out: dict = {"resistivity_ohm_m": _r(rho), "temperature_coefficient": alpha,
                 "area_m2": _r(a), "conductivity_s_m": _r(1 / rho)}
    if length_m is not None:
        r = rho * length_m / a
    elif resistance_ohm is not None:
        length_m = resistance_ohm * a / rho
        r = resistance_ohm
        out["length_for_resistance_m"] = _r(length_m)
    else:
        raise ToolError("invalid_input", "give a length or a resistance")
    out["resistance_ohm"] = _r(r)
    out["resistance_per_km_ohm"] = _r(rho * 1000 / a)
    if current_a is not None:
        out.update({"voltage_drop_v": _r(current_a * r), "power_w": _r(current_a ** 2 * r),
                    "current_density_a_mm2": _r(current_a / (a * 1e6))})
    out["notes"] = ["Handbook values; alloys and purity change them. The linear temperature "
                    "model is good within about ±100 °C of 20 °C."]
    return out
