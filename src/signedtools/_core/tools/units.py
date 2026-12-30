# Copied from the SignedTools service by dev/sync_core.py: do not edit here.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Unit conversion with dimension checks, built on Pint with exact decimal factors."""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Context, Decimal, InvalidOperation, localcontext
from fractions import Fraction
from functools import cache
from tokenize import TokenError
from typing import Annotated, Literal

from pydantic import Field

from signedtools._core.errors import ToolError
from signedtools._core.lazy import lazy
from signedtools._core.registry import tool

pint = lazy("pint")


# Names LLMs (and people) use ambiguously, mapped to the explicit unit plus a note.
_AMBIGUOUS = {
    "gallon": ("US liquid gallon", "use 'imperial_gallon' for the UK gallon"),
    "gal": ("US liquid gallon", "use 'imperial_gallon' for the UK gallon"),
    "ounce": ("avoirdupois ounce", "use 'troy_ounce' for precious metals, 'fluid_ounce' for volume"),
    "oz": ("avoirdupois ounce", "use 'troy_ounce' for precious metals, 'fluid_ounce' for volume"),
    "ton": ("US short ton (2000 lb)", "use 'long_ton' (UK) or 'tonne'/'t' (metric)"),
    "pint": ("US liquid pint", "use 'imperial_pint' for the UK pint"),
    "cup": ("US cup", None),
    "kb": ("kilobyte = 1000 bytes", "use 'KiB' for 1024 bytes"),
    "mb": ("megabyte = 10^6 bytes", "use 'MiB' for 2^20 bytes"),
    "gb": ("gigabyte = 10^9 bytes", "use 'GiB' for 2^30 bytes"),
}

_OFFSET_DELTAS = {
    "degC": "delta_degC", "°C": "delta_degC", "celsius": "delta_degC", "degree_Celsius": "delta_degC",
    "degF": "delta_degF", "°F": "delta_degF", "fahrenheit": "delta_degF",
    "degree_Fahrenheit": "delta_degF",
    "degR": "delta_degR", "rankine": "kelvin",
}


@cache
def _ureg() -> pint.UnitRegistry:
    ureg = pint.UnitRegistry(non_int_type=Decimal, autoconvert_offset_to_baseunit=True)
    ureg.define("KiB = 1024 * byte")
    ureg.define("MiB = 1024 * KiB")
    ureg.define("GiB = 1024 * MiB")
    ureg.define("TiB = 1024 * GiB")
    return ureg


def _normalize_unit(text: str, kind: str) -> tuple[str, list[str]]:
    notes: list[str] = []
    unit = text.strip()
    key = unit.lower()
    if key in ("kb", "mb", "gb", "tb"):
        unit = {"kb": "kilobyte", "mb": "megabyte", "gb": "gigabyte", "tb": "terabyte"}[key]
    if key in _AMBIGUOUS:
        meaning, hint = _AMBIGUOUS[key]
        notes.append(f"'{text}' interpreted as {meaning}" + (f"; {hint}" if hint else ""))
    if kind == "difference" and unit in _OFFSET_DELTAS:
        unit = _OFFSET_DELTAS[unit]
        notes.append(f"temperature difference: '{text}' treated as {unit}")
    return unit, notes


def _unit(text: str) -> pint.Unit:
    try:
        return _ureg().Unit(text)
    except (pint.UndefinedUnitError, AttributeError, ValueError, TypeError, AssertionError,
            TokenError):
        raise ToolError("unknown_unit", f"unknown unit {text!r}") from None


def _fmt(value: Decimal, sig_figs: int | None) -> str:
    with localcontext(Context(prec=sig_figs or 34)):
        v = +Decimal(value)
    if sig_figs is None or v == v.to_integral_value() and v.adjusted() >= sig_figs:
        v = v.normalize()  # keep trailing zeros only when they are significant figures
    return format(v, "f") if -30 < v.adjusted() < 30 else str(v)


@tool("units.convert", rules=("units",))
def convert(
    value: Annotated[Decimal, Field(description="Amount; pass as a string for exactness")],
    from_unit: Annotated[str, Field(description="e.g. 'mile', 'degF', 'kWh', 'imperial_gallon'")],
    to_unit: str,
    quantity_kind: Annotated[
        Literal["absolute", "difference"],
        Field(description="'difference' converts temperature intervals (10 degC change = 18 degF)"),
    ] = "absolute",
    significant_figures: Annotated[int | None, Field(ge=1, le=34)] = None,
) -> dict:
    """Convert a quantity between units, refusing dimensionally invalid conversions.

    Handles the classic traps explicitly: US vs imperial gallons, troy vs avoirdupois ounces,
    decimal kB vs binary KiB, and temperature differences vs absolute temperatures.
    """
    src, notes = _normalize_unit(from_unit, quantity_kind)
    dst, notes2 = _normalize_unit(to_unit, quantity_kind)
    ureg = _ureg()
    q = ureg.Quantity(value, _unit(src))
    try:
        out = q.to(_unit(dst))
    except pint.DimensionalityError:
        raise ToolError(
            "dimension_mismatch",
            f"cannot convert {from_unit} ({q.dimensionality}) to {to_unit} "
            f"({_unit(dst).dimensionality})",
        ) from None
    except pint.OffsetUnitCalculusError as e:
        raise ToolError("invalid_input", str(e)) from None
    return {
        "value": _fmt(out.magnitude, significant_figures),
        "unit": str(out.units),
        "dimensionality": str(out.dimensionality),
        "notes": notes + notes2,
    }


@tool("units.simplify", rules=("units",))
def simplify(
    expression: Annotated[str, Field(description="Compound quantity, e.g. '3 kg*m/s**2'")],
    target: Annotated[
        Literal["base", "compact", "named"],
        Field(description="base=SI base units; compact=prefixed; named=e.g. kg*m/s**2 -> N"),
    ] = "named",
) -> dict:
    """Reduce a compound quantity to SI base units, a compact prefix, or a named derived unit."""
    ureg = _ureg()
    try:
        q = ureg.Quantity(expression)
    except (pint.UndefinedUnitError, pint.errors.DefinitionSyntaxError, ValueError, TypeError,
            AttributeError, SyntaxError, TokenError) as e:
        raise ToolError("invalid_input", f"cannot parse {expression!r}: {e}") from None
    if not isinstance(q, pint.Quantity):
        q = ureg.Quantity(q)
    if target == "base":
        out = q.to_base_units()
    elif target == "compact":
        out = q.to_compact()
    else:
        out = q.to_base_units()
        dims = out.dimensionality
        for name in ("newton", "joule", "watt", "pascal", "coulomb", "volt", "ohm", "farad",
                     "hertz", "tesla", "weber", "henry", "siemens"):
            if ureg.Unit(name).dimensionality == dims:
                out = out.to(name)
                break
    return {"value": _fmt(out.magnitude, None), "unit": str(out.units),
            "dimensionality": str(out.dimensionality)}


@tool("units.check_dimensions", rules=("units",))
def check_dimensions(
    unit_a: str,
    unit_b: str,
) -> dict:
    """Check whether two units measure the same physical dimension (and so can be converted)."""
    a, b = _unit(unit_a), _unit(unit_b)
    return {
        "compatible": a.dimensionality == b.dimensionality,
        "dimensionality_a": str(a.dimensionality),
        "dimensionality_b": str(b.dimensionality),
    }


# Exact definitions: international pound (1959) and international yard (1959); litre = dm^3.
POUND_KG = Fraction("0.45359237")
FOOT_M = Fraction("0.3048")
INCH_M = Fraction("0.0254")
LITRE_M3 = Fraction(1, 1000)

DensityUnit = Literal["kg/m3", "g/cm3", "g/mL", "kg/L", "lb/ft3", "lb/in3"]

# Size of one unit of each density, in kg/m3, as an exact rational.
DENSITY_KG_M3: dict[str, Fraction] = {
    "kg/m3": Fraction(1),
    "g/cm3": Fraction(1, 1000) / Fraction(1, 100) ** 3,
    "g/mL": Fraction(1, 1000) / (LITRE_M3 / 1000),
    "kg/L": 1 / LITRE_M3,
    "lb/ft3": POUND_KG / FOOT_M**3,
    "lb/in3": POUND_KG / INCH_M**3,
}
DENSITY_SIG_FIGS = 15
_MAX_EXPONENT = 1000


def _terminates(q: Fraction) -> bool:
    d = q.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    return d == 1


def _decimal_string(q: Fraction) -> tuple[str, bool]:
    """Exact decimal if q terminates, else 15 significant digits (round half even)."""
    exact = _terminates(q)
    digits = len(str(abs(q.numerator))) + len(str(q.denominator)) + 10
    ctx = Context(prec=digits if exact else DENSITY_SIG_FIGS, rounding=ROUND_HALF_EVEN,
                  Emax=10**6, Emin=-(10**6))
    with localcontext(ctx):
        v = Decimal(q.numerator) / Decimal(q.denominator)
        if exact or v == v.to_integral_value() and v.adjusted() >= DENSITY_SIG_FIGS:
            v = v.normalize()
    if v == 0:
        v = Decimal(0)
    return (format(v, "f") if -30 < v.adjusted() < 30 else str(v)), exact


@tool("units.convert_density")
def convert_density(
    value: Annotated[str, Field(max_length=200, description="Density as a decimal string, e.g. '8.96'")],
    from_unit: Annotated[DensityUnit, Field(description="kg/m3, g/cm3, g/mL, kg/L, lb/ft3 or lb/in3")],
    to_unit: DensityUnit,
) -> dict:
    """Convert a density (mass per volume) between kg/m3, g/cm3, g/mL, kg/L, lb/ft3 and lb/in3.

    Every factor is exact: international pound = 0.45359237 kg, inch = 0.0254 m, foot = 0.3048 m,
    litre = 1 dm3, so g/mL = g/cm3 = kg/L = 1000 kg/m3. The result is an exact decimal when it
    terminates (all metric paths) and is otherwise rounded to 15 significant digits (half even);
    `exact` says which. Specific gravity, weight density (N/m3) and temperature-dependent
    densities such as water at 4 C are out of scope.
    """
    try:
        d = Decimal(value.strip())
    except InvalidOperation:
        raise ToolError("invalid_input", f"not a decimal number: {value!r}") from None
    if not d.is_finite():
        raise ToolError("invalid_input", f"value must be finite: {value!r}")
    if d and abs(d.adjusted()) > _MAX_EXPONENT:
        raise ToolError("out_of_range", f"exponent magnitude must be <= {_MAX_EXPONENT}")
    factor = DENSITY_KG_M3[from_unit] / DENSITY_KG_M3[to_unit]
    result, exact = _decimal_string(Fraction(d) * factor)
    factor_text, factor_exact = _decimal_string(factor)
    return {
        "value": result,
        "unit": to_unit,
        "exact": exact,
        "factor": factor_text,
        "factor_exact": factor_exact,
    }
