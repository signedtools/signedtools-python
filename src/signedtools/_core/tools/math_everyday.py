# Copied from the SignedTools service by dev/sync_core.py: do not edit here.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Everyday calculator math: elementary functions (logs, exponentials, roots, trigonometry),
plain expressions, integer division with each language's remainder rule, and averages."""

from __future__ import annotations

from decimal import Context, Decimal, Inexact, InvalidOperation, localcontext
from fractions import Fraction
from typing import Annotated, Literal

from pydantic import Field

from signedtools._core import sandbox
from signedtools._core.errors import ToolError
from signedtools._core.lazy import lazy
from signedtools._core.registry import tool
from signedtools._core.tools.math import _ROUNDING, MAX_PRECISION, RoundingMode

mathwork = lazy("signedtools._core.mathwork")   # sympy loads only in the sandbox workers

SYM = ("sympy",)
Digits = Annotated[int, Field(ge=1, le=200, description="Significant digits of the decimal")]
AngleUnit = Literal["radians", "degrees"]
NumText = Annotated[str | int | float, Field(description="A number: '2.5', '1/3', 'sqrt(2)', "
                                             "'pi/4', '1e-3'")]


def _text(v: str | int | float | None, what: str) -> str | None:
    if v is None:
        return None
    if isinstance(v, bool):
        raise ToolError("invalid_input", f"{what} must be a number")
    s = repr(v) if isinstance(v, float) else str(v)
    if len(s) > 200:
        raise ToolError("out_of_range", f"{what} is limited to 200 characters")
    return s


NAMES = sorted("""ln log log2 log10 exp antilog power sqrt cbrt root square cube sin cos tan
    cot sec csc asin acos atan acot asec acsc atan2 sinh cosh tanh coth sech csch asinh acosh
    atanh abs sign floor ceil trunc frac reciprocal""".split())
ALIASES = {"arcsin": "asin", "arccos": "acos", "arctan": "atan", "ceiling": "ceil",
           "natural_log": "ln", "inverse": "reciprocal", "absolute": "abs", "pow": "power",
           "exponent": "power", "nthroot": "root", "nth_root": "root", "cube_root": "cbrt",
           "square_root": "sqrt", "truncate": "trunc", "lg": "log10", "lb": "log2"}


@tool("math.function", rules=SYM)
def function(
    function: Annotated[str, Field(max_length=20, description=(
        "ln, log (base 10, or 'second' as the base), log2, log10, exp, antilog, power, sqrt, "
        "cbrt, root, square, cube, sin, cos, tan, cot, sec, csc, asin, acos, atan, acot, asec, "
        "acsc, atan2, sinh, cosh, tanh, coth, sech, csch, asinh, acosh, atanh, abs, sign, "
        "floor, ceil, trunc, frac, reciprocal"))],
    x: NumText,
    second: Annotated[str | int | float | None, Field(description=(
        "log/antilog: the base; power: the exponent; root: the degree n; atan2: the "
        "horizontal coordinate (x is then the vertical one)"))] = None,
    angles: Annotated[AngleUnit, Field(description="Unit of trig inputs and of inverse "
                                           "trig results")] = "radians",
    digits: Digits = 30,
) -> dict:
    """Scientific calculator functions in one tool, with exact values: absolute value, sign,
    floor, ceiling, truncation and fractional part, reciprocal, and every function of
    math.logarithm, math.power_root and math.trigonometry (ln, log, exp, roots, powers, sin,
    cos, tan and inverses, hyperbolic). sin 30° gives exactly 1/2, log2 1024
    gives 10, sqrt 8 gives 2√2, each with a decimal to the digits asked; out-of-domain
    inputs (ln of a negative) are refused with the rule."""
    name = function.strip().lower().replace(" ", "_")
    name = ALIASES.get(name, name)
    if name not in NAMES:
        raise ToolError("invalid_input", f"unknown function {function!r}; choose one of "
                        + ", ".join(NAMES))
    return _run_function(name, x, second, angles, digits)


def _run_function(name, x, second, angles, digits):
    for v, what in ((x, "x"), (second, "second")):
        if isinstance(v, str) and not v.strip() and (what == "x" or v):
            raise ToolError("invalid_input", f"{what} is empty")
    return sandbox.run(mathwork.function, name, _text(x, "x"), _text(second, "second"),
                       digits, angles == "degrees")


@tool("math.logarithm", rules=SYM)
def logarithm(
    function: Literal["ln", "log", "log2", "log10", "exp", "antilog"],
    x: NumText,
    base: Annotated[str | int | float | None, Field(description="For log and antilog; "
                                                    "10 when left out")] = None,
    digits: Digits = 30,
) -> dict:
    """Logarithms and exponentials exactly: natural log ln x, log base 10, log base 2 or any
    base (change of base), e^x, and antilog (base to the power x). log2 1024 = 10 and
    log10 1000 = 3 exactly; ln 10 = 2.302585... to the digits asked. Refuses x <= 0."""
    if base is not None and function not in ("log", "antilog"):
        raise ToolError("invalid_input", f"{function} takes no base; use log or antilog")
    return _run_function(function, x, base, "radians", digits)


@tool("math.power_root", rules=SYM)
def power_root(
    function: Literal["power", "sqrt", "cbrt", "root", "square", "cube", "reciprocal"],
    x: NumText,
    exponent: Annotated[str | int | float | None, Field(description="For power: the "
                        "exponent; for root: the degree n (5 for a fifth root)")] = None,
    digits: Digits = 30,
) -> dict:
    """Powers and roots exactly: x to the power n (2^64 to every digit, fractional and
    negative exponents), square root, cube root and nth roots with simplified radicals
    (sqrt 8 = 2√2, cube root of -27 = -3), squares, cubes and reciprocals."""
    return _run_function(function, x, exponent, "radians", digits)


@tool("math.trigonometry", rules=SYM)
def trigonometry(
    function: Literal["sin", "cos", "tan", "cot", "sec", "csc", "asin", "acos", "atan",
                      "acot", "asec", "acsc", "atan2", "sinh", "cosh", "tanh", "coth",
                      "sech", "csch", "asinh", "acosh", "atanh"],
    x: Annotated[str | int | float, Field(description="The angle (sin, cos, tan...), or the "
                                          "ratio (asin, acos, atan...); for atan2 the y "
                                          "coordinate")],
    angles: Annotated[AngleUnit, Field(description="degrees or radians, for angles in "
                                           "and out")] = "degrees",
    atan2_x: Annotated[str | int | float | None, Field(description="atan2 only: the x "
                                                       "coordinate")] = None,
    digits: Digits = 30,
) -> dict:
    """Trig functions with exact values: sine, cosine, tangent, secant, cosecant, cotangent
    in degrees or radians (sin 30° = 1/2, cos 45° = √2/2, tan 60° = √3), inverse trig
    arcsin, arccos, arctan and atan2 with the angle in both units, and hyperbolic sinh,
    cosh, tanh and their inverses. tan 90° is refused as undefined."""
    if (function == "atan2") != (atan2_x is not None):
        raise ToolError("invalid_input", "atan2_x goes with atan2 only, and atan2 needs it")
    return _run_function(function, x, atan2_x, angles, digits)


@tool("math.calculate", rules=SYM)
def calculate(
    expression: Annotated[str, Field(min_length=1, max_length=2000, description=(
        "Numbers and operators, e.g. '3*(4+5)^2', '2^64', 'sqrt(2) + ln(10)', "
        "'sin(30)' with angles degrees"))],
    angles: Annotated[AngleUnit, Field(description="Unit for sin, cos, tan and the "
                                           "results of asin, acos, atan")] = "radians",
    digits: Digits = 30,
) -> dict:
    """Calculator: evaluate an arithmetic expression (plus, minus, times, divided by,
    powers) exactly, with no floating-point error, and give the decimal to many digits: 3*(4+5)^2 =
    243, 2^64 = 18446744073709551616,
    0.1 + 0.2 = 0.3, (1/3 + 1/6) = 1/2, sqrt(18) = 3√2. Handles powers, roots, logs, exp,
    factorials, trig in degrees or radians, pi and e."""
    if not expression.strip():
        raise ToolError("invalid_input", "the expression is empty")
    if "%" in expression:
        raise ToolError("invalid_input", "'%' is ambiguous (percent or remainder); use "
                        "math.percent or math.integer_division")
    return sandbox.run(mathwork.calculate, expression, digits, angles == "degrees")


Num = Annotated[Decimal, Field(description="A decimal number; pass as a string for exactness")]
_CONV = {
    "floored": "sign of the divisor: Python //, %, Excel MOD, Ruby, R %%",
    "truncated": "sign of the dividend: C, C++, Java, JavaScript %, Go, Rust, SQL MOD, "
                 "Excel QUOTIENT",
    "euclidean": "never negative (0 <= r < |divisor|): math convention",
}


@tool("math.integer_division")
def integer_division(dividend: Num, divisor: Num) -> dict:
    """Integer division: the quotient and remainder (modulo) of a / b, and how they differ
    between conventions for negative numbers: -7 mod 3 is 2 in Python and Excel MOD but -1
    in C, Java and JavaScript. Exact for decimals too (7.5 mod 2 = 1.5), with the
    divisibility check and a mixed number."""
    if divisor == 0:
        raise ToolError("division_by_zero", "cannot divide by zero")
    if not (dividend.is_finite() and divisor.is_finite()):
        raise ToolError("invalid_input", "give finite numbers")
    for v in (dividend, divisor):
        if v != 0 and not -10**6 <= v.adjusted() <= 10**6:
            raise ToolError("out_of_range", "numbers are limited to exponents of ±1e6")
    a, b = Fraction(dividend), Fraction(divisor)
    if abs(a / b) > 10**1000:
        raise ToolError("out_of_range", "the quotient is limited to 1000 digits")
    x = a / b
    fq = x.numerator // x.denominator                 # toward minus infinity
    cq = -((-x.numerator) // x.denominator)           # toward plus infinity
    tq = fq if x >= 0 else cq                         # toward zero
    eq = fq if b > 0 else cq                          # remainder never negative
    rows = {}
    for name, q in (("floored", fq), ("truncated", tq), ("euclidean", eq)):
        r = a - b * q
        rows[name] = {"quotient": str(int(q)), "remainder": _dec(r), "rule": _CONV[name]}
    exact = x
    whole = int(exact)
    frac = abs(exact - whole)
    out = {"dividend": _dec(a), "divisor": _dec(b), **rows,
           "divisible": exact.denominator == 1, "exact_quotient": _dec(exact)
           if _terminates(exact) else f"{exact.numerator}/{exact.denominator}",
           "same_for_all": len({(v["quotient"], v["remainder"]) for v in rows.values()}) == 1}
    if frac:
        out["mixed_number"] = (("-" if exact < 0 else "") + (f"{abs(whole)} " if whole else "")
                               + f"{frac.numerator}/{frac.denominator}")
    return out


def _terminates(f: Fraction) -> bool:
    d = f.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    return d == 1


def _dec(f: Fraction, digits: int = 40) -> str:
    """Exact decimal when it terminates, else rounded to `digits` significant digits."""
    if _terminates(f):
        n, d = f.numerator, f.denominator
        k = 0
        while d != 1:
            if d % 10 == 0:
                d //= 10
            elif d % 2 == 0:
                n *= 5
                d //= 2
            else:
                n *= 2
                d //= 5
            k += 1
        s = str(abs(n)).rjust(k + 1, "0")
        body = s if k == 0 else s[:-k] + "." + s[-k:]
        return ("-" if n < 0 else "") + body
    with localcontext(Context(prec=digits)):
        return format(Decimal(f.numerator) / Decimal(f.denominator), "f")


@tool("math.round_to_multiple")
def round_to_multiple(
    value: Num,
    multiple: Annotated[Decimal, Field(gt=0, description="Round to a multiple of this, e.g. "
                                       "5, 0.05 or 0.25")],
    rounding: Annotated[RoundingMode, Field(description=(
        "half_up: nearest, halves away from zero (Excel MROUND); floor: down toward minus "
        "infinity (Excel FLOOR.MATH); ceiling: up (CEILING.MATH); half_even: banker's"))]
    = "half_up",
) -> dict:
    """Round to the nearest multiple: nearest 5 or 10, nickel 0.05, quarter 0.25, quarter
    hour, or a lot size, like Excel MROUND, FLOOR and CEILING, exactly in decimal. For
    decimal places use math.round, for significant figures math.significant_figures."""
    if not (value.is_finite() and multiple.is_finite()):
        raise ToolError("invalid_input", "value and multiple must be finite numbers")
    with localcontext(Context(prec=MAX_PRECISION, Emax=10**6, Emin=-(10**6))):
        q = value / multiple
        if q and q.adjusted() > MAX_PRECISION - 5:
            raise ToolError("out_of_range", "value is too large for that multiple")
        k = q.quantize(Decimal(1), rounding=_ROUNDING[rounding])
        r = k * multiple
    return {"result": format(r.normalize() if r else Decimal(0), "f"),
            "multiples": format(k, "f"), "multiple": format(multiple, "f"),
            "rounding": rounding}


@tool("math.average")
def average(
    values: Annotated[list[Decimal], Field(min_length=1, max_length=100_000,
                                           description="The numbers")],
    weights: Annotated[list[Decimal] | None, Field(
        max_length=100_000, description="Weights for a weighted average (same length), "
        "e.g. credit hours or quantities")] = None,
    digits: Annotated[int, Field(ge=1, le=100, description="Significant digits for "
                                 "non-terminating results")] = 30,
) -> dict:
    """Average of a list of numbers, exactly: the arithmetic mean, weighted average (with
    weights such as credits or quantities), SUMPRODUCT, sum and count, and the geometric,
    harmonic and quadratic (RMS) means, median (the middle value) and midrange. Exact decimal arithmetic, so
    the average of 0.1, 0.2 and 0.3 is 0.2, not 0.20000000000000004."""
    if any(not v.is_finite() for v in values) or (weights and any(not w.is_finite() for w in weights)):
        raise ToolError("invalid_input", "values and weights must be finite numbers")
    for v in [*values, *(weights or [])]:
        if v != 0 and not -1000 <= v.adjusted() <= 1000:
            raise ToolError("out_of_range", "numbers are limited to exponents of ±1000")
    n = len(values)
    total = _exact_sum(values)
    s = sorted(values)
    lo, hi = Fraction(s[(n - 1) // 2]), Fraction(s[n // 2])
    mean = total / n
    out = {"count": n, "sum": _dec(total, digits),
           "mean": _dec(mean, digits), "median": _dec((lo + hi) / 2, digits),
           "midrange": _dec((Fraction(s[0]) + Fraction(s[-1])) / 2, digits),
           "min": format(s[0], "f"), "max": format(s[-1], "f")}
    if not _terminates(mean):
        out["mean_fraction"] = f"{mean.numerator}/{mean.denominator}"
    sq = _exact_sum(_exact_products(values))
    guard = digits + 10 + len(str(n))
    with localcontext(Context(prec=guard, Emax=10**15, Emin=-(10**15))):
        rms = (Decimal(sq.numerator) / Decimal(sq.denominator) / n).sqrt()
        out["quadratic_mean_rms"] = _round(rms, digits)
        if all(v > 0 for v in values):
            out["harmonic_mean"] = _round(n / sum(1 / v for v in values), digits)
            prod = Decimal(1)
            for v in values:          # rounded running product, one ln at the end
                prod *= v
            out["geometric_mean"] = _round((prod.ln() / n).exp(), digits)
        else:
            out["note"] = "geometric and harmonic means need all values positive"
    if weights is not None:
        if len(weights) != n:
            raise ToolError("invalid_input", f"weights has {len(weights)} entries for {n} "
                            "values")
        if any(w < 0 for w in weights):
            raise ToolError("invalid_input", "weights must not be negative")
        wsum = _exact_sum(weights)
        prod = _exact_sum(_exact_products(values, weights))
        out["sumproduct"] = _dec(prod, digits)
        out["weight_total"] = _dec(wsum, digits)
        if wsum == 0:
            raise ToolError("invalid_input", "the weights add up to zero")
        out["weighted_mean"] = _dec(prod / wsum, digits)
    return out


def _exact_sum(terms: list[Decimal]) -> Fraction:
    """Exact sum: Decimal addition at a precision wide enough for every digit, with the
    Inexact trap on as proof that nothing was rounded."""
    if not terms:
        return Fraction(0)
    nz = [t for t in terms if t]
    if not nz:
        return Fraction(0)
    top = max(t.adjusted() for t in nz)
    low = min(t.as_tuple().exponent for t in nz)
    prec = top - low + len(str(len(terms))) + 5
    ctx = Context(prec=prec, Emax=10**7, Emin=-(10**7), traps=[Inexact, InvalidOperation])
    with localcontext(ctx):
        return Fraction(sum(nz, Decimal(0)))


def _exact_products(a: list[Decimal], b: list[Decimal] | None = None) -> list[Decimal]:
    b = a if b is None else b
    with localcontext(Context(prec=5000, Emax=10**7, Emin=-(10**7), traps=[Inexact])):
        return [x * y for x, y in zip(a, b)]


def _round(d: Decimal, digits: int) -> str:
    with localcontext(Context(prec=digits)):
        r = +d
    t = format(r, "f")
    return t.rstrip("0").rstrip(".") if "." in t else t
