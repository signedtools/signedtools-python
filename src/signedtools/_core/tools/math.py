# Copied from the SignedTools service by dev/sync_core.py: do not edit here.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Exact arithmetic, fractions, bases, primes, combinatorics and Roman numerals."""

from __future__ import annotations

import math as _m
import re
from decimal import (
    ROUND_CEILING,
    ROUND_DOWN,
    ROUND_FLOOR,
    ROUND_HALF_EVEN,
    ROUND_HALF_UP,
    ROUND_UP,
    Context,
    Decimal,
    InvalidOperation,
    localcontext,
)
from fractions import Fraction
from typing import Annotated, Literal

from pydantic import Field

from signedtools._core.errors import ToolError
from signedtools._core.registry import tool

MAX_PRECISION = 1000
MAX_FACTORIAL = 5000
MAX_FACTOR_INPUT = 10**24

RoundingMode = Literal["half_even", "half_up", "down", "up", "floor", "ceiling"]
_ROUNDING = {
    "half_even": ROUND_HALF_EVEN,
    "half_up": ROUND_HALF_UP,
    "down": ROUND_DOWN,
    "up": ROUND_UP,
    "floor": ROUND_FLOOR,
    "ceiling": ROUND_CEILING,
}

Precision = Annotated[int, Field(ge=1, le=MAX_PRECISION, description="Significant digits")]


def _fraction(text: str) -> Fraction:
    try:
        return Fraction(text.strip())
    except (ValueError, ZeroDivisionError) as e:
        raise ToolError("invalid_input", f"not a fraction: {text!r} ({e})") from None


@tool("math.arithmetic")
def arithmetic(
    op: Literal["add", "subtract", "multiply", "divide", "power", "sqrt", "mod"],
    a: Annotated[Decimal, Field(description="First operand; pass as a string for exactness")],
    b: Annotated[Decimal | None, Field(description="Second operand (not used by sqrt)")] = None,
    precision: Precision = 50,
    rounding: RoundingMode = "half_even",
) -> dict:
    """Exact decimal arithmetic at a chosen precision (no binary floating-point error).

    0.1 + 0.2 returns exactly 0.3. Results are strings.
    """
    if op != "sqrt" and b is None:
        raise ToolError("invalid_input", f"{op} needs operand b")
    ctx = Context(prec=precision, rounding=_ROUNDING[rounding], Emax=10**6, Emin=-(10**6))
    try:
        with localcontext(ctx):
            match op:
                case "add":
                    r = a + b
                case "subtract":
                    r = a - b
                case "multiply":
                    r = a * b
                case "divide":
                    if b == 0:
                        raise ToolError("division_by_zero", "cannot divide by zero")
                    r = a / b
                case "mod":
                    if b == 0:
                        raise ToolError("division_by_zero", "cannot take modulo zero")
                    r = a % b
                case "power":
                    if abs(b) > 10_000:
                        raise ToolError("out_of_range", "exponent magnitude must be <= 10000")
                    r = a**b
                case "sqrt":
                    if a < 0:
                        raise ToolError("domain_error", "square root of a negative number")
                    r = a.sqrt()
    except InvalidOperation as e:
        raise ToolError("compute_error", f"invalid operation: {e}") from None
    exact = r.normalize() if r == r.to_integral_value() else r
    return {"result": format(exact, "f") if abs(exact.adjusted()) < 40 else str(exact)}


@tool("math.sum")
def sum_exact(
    values: Annotated[list[Decimal], Field(max_length=100_000)],
) -> dict:
    """Exact sum and count of a list of decimal numbers (no rounding at all)."""
    with localcontext(Context(prec=MAX_PRECISION)):
        total = sum(values, Decimal(0))
    return {"sum": format(total, "f"), "count": len(values)}


@tool("math.round")
def round_decimal(
    value: Decimal,
    places: Annotated[int, Field(ge=-20, le=100, description="Decimal places to keep")] = 2,
    rounding: RoundingMode = "half_even",
) -> dict:
    """Round to a number of decimal places with an explicit rule; truncate decimals with
    rounding down.

    half_even is banker's rounding (2.675 -> 2.68, 2.665 -> 2.66); half_up is school rounding.
    """
    if value.is_finite() and value and value.adjusted() + places >= MAX_PRECISION:
        raise ToolError("out_of_range", f"rounding keeps at most {MAX_PRECISION} digits")
    quantum = Decimal(1).scaleb(-places)
    with localcontext(Context(prec=MAX_PRECISION)):
        r = value.quantize(quantum, rounding=_ROUNDING[rounding])
    return {"result": format(r, "f")}


@tool("math.fraction")
def fraction(
    op: Literal["add", "subtract", "multiply", "divide", "simplify"],
    a: Annotated[str, Field(description="Fraction like '3/4', integer, or decimal like '0.75'")],
    b: str | None = None,
) -> dict:
    """Exact rational arithmetic: add, subtract, multiply or divide fractions such as 1/3 + 1/6.
    Returns the reduced fraction, mixed number and decimal."""
    x = _fraction(a)
    if op != "simplify":
        if b is None:
            raise ToolError("invalid_input", f"{op} needs operand b")
        y = _fraction(b)
        if op == "divide" and y == 0:
            raise ToolError("division_by_zero", "cannot divide by zero")
        x = {"add": x + y, "subtract": x - y, "multiply": x * y, "divide": x / y if y else x}[op]
    whole, rem = divmod(abs(x.numerator), x.denominator)
    sign = "-" if x < 0 else ""
    mixed = f"{sign}{whole} {rem}/{x.denominator}" if whole and rem else str(x)
    with localcontext(Context(prec=50)):
        dec = Decimal(x.numerator) / Decimal(x.denominator)
    return {
        "fraction": str(x),
        "numerator": x.numerator,
        "denominator": x.denominator,
        "mixed": mixed,
        "decimal": format(dec.normalize(), "f"),
    }


_DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"


@tool("math.base_convert")
def base_convert(
    value: Annotated[str, Field(max_length=10_000, description="Integer written in from_base")],
    from_base: Annotated[int, Field(ge=2, le=36)],
    to_base: Annotated[int, Field(ge=2, le=36)],
) -> dict:
    """Convert an integer between bases 2-36, such as decimal to hexadecimal, binary or octal
    (accepts 0x/0o/0b prefixes matching from_base)."""
    text = value.strip().lower().replace("_", "")
    prefixes = {16: "0x", 8: "0o", 2: "0b"}
    neg = text.startswith("-")
    text = text.lstrip("+-")
    if from_base in prefixes and text.startswith(prefixes[from_base]):
        text = text[2:]
    try:
        n = int(text, from_base)
    except ValueError:
        raise ToolError("invalid_input", f"{value!r} is not a base-{from_base} integer") from None
    out = ""
    m = n
    while True:
        m, d = divmod(m, to_base)
        out = _DIGITS[d] + out
        if m == 0:
            break
    return {"result": ("-" if neg and n else "") + out, "decimal": str(-n if neg else n)}


_ROMAN_TABLE = (
    ("M", 1000), ("CM", 900), ("D", 500), ("CD", 400), ("C", 100), ("XC", 90),
    ("L", 50), ("XL", 40), ("X", 10), ("IX", 9), ("V", 5), ("IV", 4), ("I", 1),
)
# Classical form, 1-3999: thousands, hundreds, tens, ones.
_ROMAN_RE = re.compile(r"M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})")
_INT_RE = re.compile(r"[+-]?[0-9]+")

RomanValue = Annotated[str, Field(
    max_length=100,
    description="Integer string for to_roman ('972'), numeral for from_roman ('CMLXXII')",
)]


@tool("math.convert_roman_numeral")
def convert_roman_numeral(
    direction: Literal["to_roman", "from_roman"],
    value: RomanValue,
) -> dict:
    """Exact conversion between integers 1-3999 and classical Roman numerals.

    to_roman uses the greedy subtractive table (1999 -> MCMXCIX). from_roman ignores surrounding
    whitespace and case but requires the classical form, so IIII and IC are rejected.
    Zero and values above 3999 are out of range.
    """
    text = value.strip()
    if direction == "to_roman":
        if not _INT_RE.fullmatch(text):
            raise ToolError("invalid_input", f"not an integer: {value!r}")
        n = int(text)
        if not 1 <= n <= 3999:
            raise ToolError("out_of_range", f"{n} is out of range (must be 1-3999)")
        out = []
        for numeral, amount in _ROMAN_TABLE:
            count, n = divmod(n, amount)
            out.append(numeral * count)
        return {"value": "".join(out)}
    # ASCII only: str.upper() maps the dotless i (U+0131) to 'I'.
    numeral = text.upper() if text.isascii() else ""
    if not numeral or not _ROMAN_RE.fullmatch(numeral):
        raise ToolError("invalid_numeral", f"invalid numeral: {value!r}")
    total, i = 0, 0
    for symbol, amount in _ROMAN_TABLE:
        while numeral.startswith(symbol, i):
            total += amount
            i += len(symbol)
    return {"value": str(total)}


def _is_probable_prime(n: int) -> bool:
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
    for p in small:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    # These bases are a deterministic test for every n < 3.3e24.
    for a in small:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _pollard_brent(n: int) -> int:
    if n % 2 == 0:
        return 2
    # Fixed starting constants keep the algorithm deterministic.
    for c in range(1, 200):
        y, r, q, g, x, ys = 2, 1, 1, 1, 2, 2
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(128, r - k)):
                    y = (y * y + c) % n
                    q = q * abs(x - y) % n
                g = _m.gcd(q, n)
                k += 128
            r *= 2
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = _m.gcd(abs(x - ys), n)
        if g != n:
            return g
    raise ToolError("compute_error", "factorization did not converge")


def _factor(n: int, out: list[int]) -> None:
    if n == 1:
        return
    if _is_probable_prime(n):
        out.append(n)
        return
    for p in (2, 3, 5, 7, 11, 13):
        if n % p == 0:
            out.append(p)
            _factor(n // p, out)
            return
    d = _pollard_brent(n)
    _factor(d, out)
    _factor(n // d, out)


@tool("math.prime")
def prime(
    n: Annotated[int, Field(ge=0, lt=MAX_FACTOR_INPUT)],
    factorize: bool = True,
) -> dict:
    """Primality test (deterministic below 3.3e24) and prime factorization."""
    result: dict = {"n": n, "is_prime": _is_probable_prime(n)}
    if factorize and n >= 2:
        factors: list[int] = []
        _factor(n, factors)
        factors.sort()
        counts: dict[int, int] = {}
        for f in factors:
            counts[f] = counts.get(f, 0) + 1
        result["factors"] = factors
        result["factorization"] = " Ã— ".join(
            f"{p}^{e}" if e > 1 else str(p) for p, e in counts.items()
        )
    return result


@tool("math.combinatorics")
def combinatorics(
    kind: Literal["combinations", "permutations", "factorial", "multiset_combinations"],
    n: Annotated[int, Field(ge=0, le=MAX_FACTORIAL)],
    k: Annotated[int | None, Field(ge=0, le=MAX_FACTORIAL)] = None,
) -> dict:
    """Exact nCr, nPr, n! and combinations with repetition (how many ways to choose or arrange
    items), as arbitrary-size integers."""
    if kind != "factorial" and k is None:
        raise ToolError("invalid_input", f"{kind} needs k")
    match kind:
        case "factorial":
            r = _m.factorial(n)
        case "combinations":
            r = _m.comb(n, k)
        case "permutations":
            r = _m.perm(n, k)
        case "multiset_combinations":
            r = _m.comb(n + k - 1, k) if n else int(k == 0)
    return {"result": str(r), "digits": len(str(r))}


@tool("math.gcd_lcm")
def gcd_lcm(
    numbers: Annotated[list[int], Field(min_length=1, max_length=10_000)],
) -> dict:
    """Greatest common divisor (the largest number that divides them all) and least common multiple
    (the smallest number they all go into) of a list of integers."""
    return {"gcd": _m.gcd(*numbers), "lcm": str(_m.lcm(*numbers))}
