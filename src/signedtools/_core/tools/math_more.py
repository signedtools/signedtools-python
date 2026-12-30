# Copied from the SignedTools service by dev/sync_core.py: do not edit here.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""More exact mathematics: matrix algebra over the rationals (determinant, inverse, product,
rank, linear systems), number theory (modular arithmetic, divisors, totient, factorials,
Fibonacci, base-free integer facts), quadratics and polynomials, significant figures and
number words. Matrices use Python Fractions, so results are exact."""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Annotated, Literal

from pydantic import Field

from signedtools._core.errors import ToolError
from signedtools._core.registry import tool
from signedtools._core.tools._finance import _ctx, _finite, _s

Matrix = Annotated[list[list[str | int | float]], Field(min_length=1, max_length=50,
                   description="Rows of numbers; pass strings like '1/3' or '0.25' for "
                   "exactness")]
BigInt = Annotated[int, Field(ge=-(10 ** 1000), le=10 ** 1000)]


def _frac(x) -> Fraction:
    try:
        f = Fraction(str(x).strip())
    except (ValueError, ZeroDivisionError):
        raise ToolError("invalid_input", f"not a number: {x!r}") from None
    return f


def _mat(rows) -> list[list[Fraction]]:
    m = [[_frac(x) for x in r] for r in rows]
    if not m or not m[0] or any(len(r) != len(m[0]) for r in m):
        raise ToolError("invalid_input", "rows must be non-empty and the same length")
    if len(m[0]) > 50:
        raise ToolError("out_of_range", "at most 50 columns")
    return m


def _fs(f: Fraction) -> str:
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def _out(m) -> list[list[str]]:
    return [[_fs(x) for x in r] for r in m]


def _rref(m: list[list[Fraction]]) -> tuple[list[list[Fraction]], list[int], Fraction]:
    """Reduced row echelon form, pivot columns, and the determinant factor (square only)."""
    a = [r[:] for r in m]
    rows, cols = len(a), len(a[0])
    pivots, det, r = [], Fraction(1), 0
    for c in range(cols):
        p = next((i for i in range(r, rows) if a[i][c] != 0), None)
        if p is None:
            det = Fraction(0)
            continue
        if p != r:
            a[r], a[p] = a[p], a[r]
            det = -det
        pv = a[r][c]
        det *= pv
        a[r] = [x / pv for x in a[r]]
        for i in range(rows):
            if i != r and a[i][c] != 0:
                f = a[i][c]
                a[i] = [x - f * y for x, y in zip(a[i], a[r], strict=True)]
        pivots.append(c)
        r += 1
        if r == rows:
            break
    return a, pivots, det


@tool("math.matrix")
def matrix(
    operation: Annotated[Literal["determinant", "inverse", "transpose", "rank", "rref",
                                 "multiply", "add", "subtract", "trace", "power"], Field()],
    a: Matrix,
    b: Annotated[list[list[str | int | float]] | None,
                 Field(max_length=50, description="Second matrix for multiply/add/subtract")]
    = None,
    exponent: Annotated[int, Field(ge=-20, le=64, description="For power")] = 2,
) -> dict:
    """Exact matrix algebra over the rationals: determinant, inverse, transpose, rank, reduced
    row echelon form, trace, product, sum, difference and integer powers. Results are exact
    fractions like '1/3'."""
    m = _mat(a)
    n_rows, n_cols = len(m), len(m[0])
    if operation in ("determinant", "inverse", "trace", "power") and n_rows != n_cols:
        raise ToolError("invalid_input", f"{operation} needs a square matrix")
    if operation == "determinant":
        return {"determinant": _fs(_rref(m)[2] if n_rows == n_cols else 0)}
    if operation == "trace":
        return {"trace": _fs(sum((m[i][i] for i in range(n_rows)), Fraction(0)))}
    if operation == "transpose":
        return {"matrix": _out([list(c) for c in zip(*m, strict=True)])}
    if operation in ("rank", "rref"):
        red, piv, _ = _rref(m)
        return {"rank": len(piv), "rref": _out(red), "pivot_columns": piv}
    if operation in ("inverse", "power"):
        def inv(x):
            n = len(x)
            aug = [r + [Fraction(int(i == j)) for j in range(n)] for i, r in enumerate(x)]
            red, piv, det = _rref(aug)
            if det == 0 or piv[:n] != list(range(n)):
                raise ToolError("no_solution", "the matrix is singular (determinant 0)")
            return [r[n:] for r in red]

        if operation == "inverse":
            return {"matrix": _out(inv(m)), "determinant": _fs(_rref(m)[2])}
        base = inv(m) if exponent < 0 else m
        res = [[Fraction(int(i == j)) for j in range(n_rows)] for i in range(n_rows)]
        for _ in range(abs(exponent)):
            res = _mul(res, base)
        return {"matrix": _out(res)}
    if b is None:
        raise ToolError("invalid_input", f"{operation} needs b")
    mb = _mat(b)
    if operation == "multiply":
        if n_cols != len(mb):
            raise ToolError("invalid_input", "columns of a must equal rows of b")
        return {"matrix": _out(_mul(m, mb))}
    if (len(mb), len(mb[0])) != (n_rows, n_cols):
        raise ToolError("invalid_input", "matrices must be the same shape")
    sign = 1 if operation == "add" else -1
    return {"matrix": _out([[x + sign * y for x, y in zip(r, s, strict=True)]
                            for r, s in zip(m, mb, strict=True)])}


def _mul(x, y):
    return [[sum((x[i][k] * y[k][j] for k in range(len(y))), Fraction(0))
             for j in range(len(y[0]))] for i in range(len(x))]


@tool("math.solve_linear_system")
def solve_linear_system(
    coefficients: Matrix,
    constants: Annotated[list[str | int | float], Field(min_length=1, max_length=50)],
) -> dict:
    """Solve a system of linear equations A·x = b exactly (Gauss-Jordan over the rationals).
    Reports a unique solution, no solution, or infinitely many (with one particular solution
    and the free variables)."""
    m = _mat(coefficients)
    if len(constants) != len(m):
        raise ToolError("invalid_input", "one constant per equation")
    aug = [r + [_frac(c)] for r, c in zip(m, constants, strict=True)]
    red, piv, _ = _rref(aug)
    n = len(m[0])
    if n in piv:
        return {"status": "no_solution", "solution": None}
    x = [Fraction(0)] * n
    for row, c in zip(red, piv, strict=False):
        x[c] = row[n]
    free = [i for i in range(n) if i not in piv]
    return {"status": "unique" if not free else "infinitely_many",
            "solution": [_fs(v) for v in x],
            "solution_decimal": [_s(Decimal(v.numerator) / Decimal(v.denominator)) for v in x],
            "free_variables": free}


@tool("math.number_theory")
def number_theory(
    operation: Annotated[Literal["mod_pow", "mod_inverse", "divisors", "totient",
                                 "factorial", "binomial", "fibonacci", "digit_sum",
                                 "is_perfect", "collatz", "isqrt", "perfect_power"], Field(
        description="mod_pow: a^b mod m. mod_inverse: a^-1 mod m. divisors/totient/"
        "is_perfect/digit_sum/collatz/isqrt/perfect_power: of n. factorial: n!. binomial: "
        "C(n, k). fibonacci: F(n)")],
    n: Annotated[BigInt | None, Field(description="The number (or base a for mod_pow / "
                                      "mod_inverse)")] = None,
    k: Annotated[BigInt | None, Field(description="Exponent for mod_pow, k for binomial")]
    = None,
    modulus: Annotated[int | None, Field(ge=1, le=10 ** 1000)] = None,
) -> dict:
    """Exact integer number theory: modular exponentiation and inverse, divisors, Euler's
    totient, perfect numbers, factorials, binomial coefficients, Fibonacci numbers, digit sums,
    Collatz sequences, integer square roots and perfect powers."""
    if n is None:
        raise ToolError("invalid_input", "n is required")
    if operation == "mod_pow":
        if k is None or modulus is None:
            raise ToolError("invalid_input", "mod_pow needs n (base), k (exponent), modulus")
        try:
            return {"result": str(pow(n, k, modulus))}
        except ValueError:
            raise ToolError("no_solution", "base has no inverse for a negative exponent") \
                from None
    if operation == "mod_inverse":
        if modulus is None:
            raise ToolError("invalid_input", "mod_inverse needs modulus")
        try:
            return {"result": str(pow(n, -1, modulus))}
        except ValueError:
            raise ToolError("no_solution", f"{n} has no inverse mod {modulus} "
                            f"(gcd {math.gcd(n, modulus)})") from None
    if operation == "binomial":
        if k is None or not 0 <= n <= 100_000:
            raise ToolError("invalid_input", "binomial needs 0 <= n <= 100000 and k")
        return {"result": str(math.comb(n, k)) if 0 <= k <= n else "0"}
    if operation == "factorial":
        if not 0 <= n <= 20_000:
            raise ToolError("out_of_range", "n must be 0-20000")
        f = math.factorial(n)
        return {"result": str(f), "digits": len(str(f))}
    if operation == "fibonacci":
        if not 0 <= n <= 100_000:
            raise ToolError("out_of_range", "n must be 0-100000")
        a, b = 0, 1
        for _ in range(n):
            a, b = b, a + b
        return {"result": str(a)}
    if operation == "digit_sum":
        s = sum(int(c) for c in str(abs(n)))
        root = 0 if n == 0 else 1 + (abs(n) - 1) % 9
        return {"digit_sum": s, "digital_root": root}
    if operation == "isqrt":
        if n < 0:
            raise ToolError("invalid_input", "n must be non-negative")
        r = math.isqrt(n)
        return {"isqrt": str(r), "is_perfect_square": r * r == n}
    if n < 1 or n > 10 ** 15:
        raise ToolError("out_of_range", "n must be 1 to 10^15 for this operation")
    if operation == "collatz":
        seq, x = [n], n
        while x != 1 and len(seq) < 10_000:
            x = x // 2 if x % 2 == 0 else 3 * x + 1
            seq.append(x)
        return {"steps": len(seq) - 1, "peak": max(seq), "sequence": seq[:200],
                "truncated": len(seq) > 200}
    if operation == "perfect_power":
        found = []
        for e in range(2, n.bit_length() + 1):
            r = round(n ** (1 / e))
            for c in (r - 1, r, r + 1):
                if c > 1 and c ** e == n:
                    found.append({"base": c, "exponent": e})
        return {"is_perfect_power": bool(found), "forms": found}
    # factor by trial division (n <= 1e15, sqrt <= ~3.2e7 worst case: cap work)
    fac, x, p = {}, n, 2
    while p * p <= x:
        while x % p == 0:
            fac[p] = fac.get(p, 0) + 1
            x //= p
        p += 1 if p == 2 else 2
        if p > 2_000_000:
            raise ToolError("out_of_range", "n has a large prime factor; use math.prime")
    if x > 1:
        fac[x] = fac.get(x, 0) + 1
    if operation == "totient":
        t = n
        for q in fac:
            t = t // q * (q - 1)
        return {"totient": t}
    divs = [1]
    for q, e in fac.items():
        divs = [d * q ** i for d in divs for i in range(e + 1)]
    divs.sort()
    if operation == "divisors":
        return {"divisors": divs[:5000], "count": len(divs), "sum": sum(divs),
                "truncated": len(divs) > 5000}
    s = sum(divs) - n
    return {"is_perfect": s == n, "aliquot_sum": s,
            "classification": "perfect" if s == n else "abundant" if s > n else "deficient"}


@tool("math.quadratic")
def quadratic(a: Annotated[str, Field(description="Coefficient of x²")],
              b: Annotated[str, Field(description="Coefficient of x")],
              c: Annotated[str, Field(description="Constant")]) -> dict:
    """Solve the quadratic equation ax² + bx + c = 0: discriminant, exact roots when they are
    rational, decimal roots (complex when the discriminant is negative), vertex and factored
    form."""
    fa, fb, fc = _frac(a), _frac(b), _frac(c)
    if fa == 0:
        if fb == 0:
            raise ToolError("no_solution", "not an equation in x")
        return {"type": "linear", "roots": [_fs(-fc / fb)]}
    disc = fb * fb - 4 * fa * fc
    vertex = (-fb / (2 * fa), fc - fb * fb / (4 * fa))
    out = {"discriminant": _fs(disc), "vertex": [_fs(vertex[0]), _fs(vertex[1])]}
    num, den = disc.numerator, disc.denominator
    rn, rd = math.isqrt(abs(num)), math.isqrt(den)
    rational = disc >= 0 and rn * rn == num and rd * rd == den
    with localcontext(_ctx()):
        dd = Decimal(disc.numerator) / Decimal(disc.denominator)
        two_a = 2 * Decimal(fa.numerator) / Decimal(fa.denominator)
        mb = -Decimal(fb.numerator) / Decimal(fb.denominator)
        if disc >= 0:
            sq = dd.sqrt()
            roots = sorted({(mb - sq) / two_a, (mb + sq) / two_a})
            out["roots_decimal"] = [_s(r) for r in roots]
            out["type"] = "two real roots" if disc > 0 else "one repeated root"
        else:
            sq = (-dd).sqrt()
            re_, im = mb / two_a, abs(sq / two_a)
            out["roots_decimal"] = [f"{_s(re_)} - {_s(im)}i", f"{_s(re_)} + {_s(im)}i"]
            out["type"] = "two complex roots"
    if rational:
        s = Fraction(rn, rd)
        rs = sorted({(-fb - s) / (2 * fa), (-fb + s) / (2 * fa)})
        out["roots_exact"] = [_fs(r) for r in rs]
        out["factored"] = (f"{_fs(fa)}" if fa != 1 else "") + "".join(
            f"(x {'-' if r >= 0 else '+'} {_fs(abs(r))})" for r in
            (rs if len(rs) == 2 else rs * 2))
    return out


@tool("math.polynomial")
def polynomial(
    coefficients: Annotated[list[str | int | float], Field(min_length=1, max_length=50,
                            description="Highest power first: [1, -3, 2] is x² - 3x + 2")],
    operation: Annotated[Literal["evaluate", "derivative", "integral", "roots"], Field()],
    x: Annotated[str | None, Field(description="Point for evaluate")] = None,
) -> dict:
    """Polynomials with exact rational coefficients: evaluate at a point (Horner), derivative,
    antiderivative (constant 0), and real roots (exact rational roots found by the rational
    root theorem, others to 15 digits)."""
    cs = [_frac(c) for c in coefficients]
    while len(cs) > 1 and cs[0] == 0:
        cs.pop(0)
    deg = len(cs) - 1
    if operation == "evaluate":
        if x is None:
            raise ToolError("invalid_input", "evaluate needs x")
        xv, acc = _frac(x), Fraction(0)
        for c in cs:
            acc = acc * xv + c
        return {"value": _fs(acc), "value_decimal": _s(Decimal(acc.numerator)
                                                       / Decimal(acc.denominator))}
    if operation == "derivative":
        d = [c * (deg - i) for i, c in enumerate(cs[:-1])] or [Fraction(0)]
        return {"coefficients": [_fs(c) for c in d]}
    if operation == "integral":
        return {"coefficients": [_fs(c / (deg - i + 1)) for i, c in enumerate(cs)] + ["0"]}
    if deg == 0:
        return {"roots": [], "note": "constant polynomial"}
    import numpy as np

    roots_exact = []
    poly = cs[:]
    lcm = math.lcm(*(c.denominator for c in poly))
    ints = [int(c * lcm) for c in poly]
    # rational root theorem on the integer-scaled polynomial
    while len(ints) > 1 and ints[-1] == 0:
        roots_exact.append(Fraction(0))
        ints.pop()

    def divisors(v):
        v = abs(v)
        if v > 10 ** 12:
            return [1]
        return [d for d in range(1, math.isqrt(v) + 1) if v % d == 0] + \
            [v // d for d in range(1, math.isqrt(v) + 1) if v % d == 0]

    changed = True
    while changed and len(ints) > 1:
        changed = False
        for p in sorted(set(divisors(ints[-1]))):
            for q in sorted(set(divisors(ints[0]))):
                for cand in (Fraction(p, q), Fraction(-p, q)):
                    acc = Fraction(0)
                    for c in ints:
                        acc = acc * cand + c
                    if acc == 0:
                        roots_exact.append(cand)
                        new, carry = [], Fraction(0)
                        for c in ints[:-1]:
                            carry = carry * cand + c
                            new.append(carry)
                        lcm2 = math.lcm(*(f.denominator for f in new))
                        ints = [int(f * lcm2) for f in new]
                        changed = True
                        break
                if changed:
                    break
            if changed:
                break
    others = []
    if len(ints) > 1:
        for r in np.roots([float(v) for v in ints]):
            if abs(r.imag) < 1e-9:
                others.append(float(f"{r.real:.15g}"))
    return {"degree": deg, "rational_roots": sorted({_fs(r) for r in roots_exact},
                                                    key=lambda s: float(Fraction(s))),
            "other_real_roots": sorted(others),
            "complex_roots_omitted": len(roots_exact) + len(others) < deg}


@tool("math.significant_figures")
def significant_figures(
    value: Annotated[Decimal, Field(description="Number as a string, e.g. '0.004560'")],
    figures: Annotated[int | None, Field(ge=1, le=50, description="Round to this many")]
    = None,
) -> dict:
    """Count the significant figures in a written number (trailing zeros after a decimal point
    count; in a whole number like '1500' they are ambiguous), or round to n significant
    figures (half-up) in plain and scientific notation."""
    _finite(value)
    t = value.as_tuple()
    digits, exp = list(t.digits), t.exponent
    if value == 0:
        out: dict = {"significant_figures": 1, "ambiguous_trailing_zeros": False}
    elif exp >= 0 and digits[-1] == 0:
        # A whole number ending in zeros, e.g. 1500: 2 to 4 significant figures.
        core = len("".join(map(str, digits)).rstrip("0"))
        out = {"significant_figures": core, "significant_figures_max": len(digits) + exp,
               "ambiguous_trailing_zeros": True}
    else:
        out = {"significant_figures": len(digits), "ambiguous_trailing_zeros": False}
    if figures is not None:
        if value == 0:
            out.update({"rounded": "0", "scientific": "0"})
        else:
            q = Decimal(1).scaleb(value.adjusted() - figures + 1)
            r = value.quantize(q, rounding="ROUND_HALF_UP")
            if r.adjusted() != value.adjusted():  # rounding carried (9.99 -> 10.0)
                r = value.quantize(q.scaleb(1), rounding="ROUND_HALF_UP")
            sci = f"{r:.{figures - 1}E}"
            out.update({"rounded": format(r, "f"), "scientific": sci})
    return out


_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
         "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
         "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_SCALES = ["", "thousand", "million", "billion", "trillion", "quadrillion", "quintillion",
           "sextillion", "septillion", "octillion", "nonillion", "decillion"]


def _words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("-" + _ONES[n % 10] if n % 10 else "")
    if n < 1000:
        return _ONES[n // 100] + " hundred" + (" " + _words(n % 100) if n % 100 else "")
    parts, i = [], 0
    while n:
        n, chunk = divmod(n, 1000)
        if chunk:
            parts.append(_words(chunk) + (" " + _SCALES[i] if _SCALES[i] else ""))
        i += 1
    return " ".join(reversed(parts))


@tool("math.number_to_words")
def number_to_words(
    value: Annotated[Decimal, Field(description="Number, e.g. '1234.56'")],
    style: Annotated[Literal["cardinal", "ordinal", "cheque"], Field(
        description="cardinal: one thousand two hundred; ordinal: twenty-first; cheque: "
        "'one hundred twenty-three and 45/100'")] = "cardinal",
) -> dict:
    """Write a number in English words (US short scale up to decillions): cardinal, ordinal,
    or cheque style with cents as /100."""
    _finite(value)
    if abs(value) >= Decimal(10) ** 36:
        raise ToolError("out_of_range", "at most 10^36")
    neg = value < 0
    v = abs(value)
    whole = int(v)
    frac = v - whole
    if style == "ordinal":
        if frac or neg:
            raise ToolError("invalid_input", "ordinals need a non-negative whole number")
        w = _words(whole)
        irregular = {"one": "first", "two": "second", "three": "third", "five": "fifth",
                     "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}
        head, sep, last = w.rpartition(" ") if " " in w else ("", "", w)
        h2, dash, last2 = last.rpartition("-")
        base = last2
        ordw = (irregular.get(base) or (base[:-1] + "ieth" if base.endswith("y")
                                        else base + "th"))
        word = (head + sep + (h2 + dash if dash else "") + ordw)
        suffix = "th" if 11 <= whole % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(
            whole % 10, "th")
        return {"words": word, "short": f"{whole}{suffix}"}
    if style == "cheque":
        cents = int((frac * 100).to_integral_value(rounding="ROUND_HALF_UP"))
        if cents == 100:
            whole, cents = whole + 1, 0
        text = _words(whole).capitalize() + f" and {cents:02d}/100"
        return {"words": ("Minus " if neg else "") + text}
    text = _words(whole)
    if frac:
        digits = format(frac, "f").split(".")[1].rstrip("0")
        text += " point " + " ".join(_ONES[int(d)] for d in digits)
    return {"words": ("minus " if neg else "") + text}
