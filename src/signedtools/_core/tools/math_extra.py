# Copied from the SignedTools service by dev/sync_core.py: do not edit here.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""More exact integer and rational math: the Chinese remainder theorem, linear congruences,
continued fractions, Egyptian fractions, partitions, Pythagorean triples, modular order and
primitive roots, Jacobi symbols, digits of constants, sequence identification, named number
sequences, exact comparison of numbers, repeating decimals and number properties."""

from __future__ import annotations

import math as _m
import re
from fractions import Fraction
from typing import Annotated, Literal

from pydantic import Field

from signedtools._core.errors import ToolError
from signedtools._core.registry import tool
from signedtools._core.tools.math_more import _fs

Int = Annotated[int, Field(ge=-(10 ** 300), le=10 ** 300)]
PosInt = Annotated[int, Field(ge=1, le=10 ** 300)]
NumText = Annotated[str | int | float, Field(description="A number: integer, decimal, "
                                             "fraction '3/8', or scientific '1.5e3'")]


def _q(x) -> Fraction:
    s = str(x).strip().replace(",", "").replace("_", "")
    pct = s.endswith("%")
    if pct:
        s = s[:-1]
    try:
        f = Fraction(s)
    except (ValueError, ZeroDivisionError):
        raise ToolError("invalid_input", f"not a number: {x!r}") from None
    return f / 100 if pct else f


def _dec_str(f: Fraction, places: int = 15) -> str:
    sign = "-" if f < 0 else ""
    f = abs(f)
    whole, rem = divmod(f.numerator, f.denominator)
    if rem == 0:
        return f"{sign}{whole}"
    digits = []
    for _ in range(places):
        rem *= 10
        d, rem = divmod(rem, f.denominator)
        digits.append(str(d))
        if rem == 0:
            break
    return f"{sign}{whole}." + "".join(digits).rstrip("0") + ("…" if rem else "")


@tool("math.chinese_remainder")
def chinese_remainder(
    remainders: Annotated[list[Int], Field(min_length=1, max_length=50)],
    moduli: Annotated[list[PosInt], Field(min_length=1, max_length=50)],
) -> dict:
    """Chinese remainder theorem: the smallest x >= 0 with x ≡ r_i (mod m_i) for every i,
    and the modulus of all solutions. Moduli need not be coprime; reports when the system
    has no solution."""
    if len(remainders) != len(moduli):
        raise ToolError("length_mismatch", "give one remainder per modulus")
    x, m = 0, 1
    for r, n in zip(remainders, moduli, strict=True):
        g = _m.gcd(m, n)
        if (r - x) % g:
            raise ToolError("no_solution", f"x ≡ {x} (mod {m}) and x ≡ {r} (mod {n}) conflict")
        lcm = m // g * n
        t = ((r - x) // g * pow(m // g, -1, n // g)) % (n // g) if n // g > 1 else 0
        x = (x + m * t) % lcm
        m = lcm
    return {"x": x, "modulus": m, "all_solutions": f"x = {x} + {m}k"}


@tool("math.linear_congruence")
def linear_congruence(a: Int, b: Int, modulus: PosInt) -> dict:
    """Solve a·x ≡ b (mod m): every solution in 0..m-1, or none when gcd(a, m) does not
    divide b."""
    g = _m.gcd(a, modulus)
    if b % g:
        return {"solutions": [], "count": 0, "gcd": g,
                "reason": f"gcd({a}, {modulus}) = {g} does not divide {b}"}
    m2 = modulus // g
    x0 = (b // g) * pow(a // g, -1, m2) % m2 if m2 > 1 else 0
    if g > 1000:
        return {"solutions": None, "count": g, "first": x0, "step": m2, "gcd": g}
    return {"solutions": [x0 + k * m2 for k in range(g)], "count": g, "gcd": g,
            "general": f"x = {x0} + {m2}k"}


_CONSTS = ("pi", "e", "phi", "sqrt2", "sqrt3", "ln2", "euler_gamma", "catalan", "apery",
           "pi_squared")


def _mp_const(name: str, dps: int):
    from mpmath.ctx_mp import MPContext

    c = MPContext()
    c.dps = dps
    if name.startswith("sqrt(") and name.endswith(")"):
        inner = name[5:-1]
        if not inner.isdigit() or int(inner) > 10 ** 12:
            raise ToolError("invalid_input", "sqrt(n) needs a whole number n")
        return c, c.sqrt(int(inner))
    table = {"pi": lambda: +c.pi, "e": lambda: +c.e, "phi": lambda: +c.phi,
             "sqrt2": lambda: c.sqrt(2), "sqrt3": lambda: c.sqrt(3), "ln2": lambda: +c.ln2,
             "euler_gamma": lambda: +c.euler, "catalan": lambda: +c.catalan,
             "apery": lambda: c.zeta(3), "pi_squared": lambda: c.pi ** 2}
    if name not in table:
        raise ToolError("invalid_input", f"unknown constant; use one of {', '.join(_CONSTS)} "
                        "or sqrt(n)")
    return c, table[name]()


@tool("math.continued_fraction", rules=("mpmath",))
def continued_fraction(
    value: Annotated[str, Field(max_length=200, description="A fraction or decimal ('415/93', "
                                "'3.245'), a constant (pi, e, phi, sqrt2) or sqrt(n)")],
    terms: Annotated[int, Field(ge=1, le=200)] = 20,
) -> dict:
    """Continued fraction expansion [a0; a1, a2, ...] and its convergents (best rational
    approximations: 22/7 and 355/113 for pi). Exact for rationals; constants use 400-digit
    arithmetic."""
    v = value.strip().lower()
    out_terms, exact = [], True
    if re.fullmatch(r"[-+]?[\d./eE+-]+", v):
        f = _q(v)
        while len(out_terms) < terms:
            a = f.numerator // f.denominator
            out_terms.append(a)
            f -= a
            if f == 0:
                break
            f = 1 / f
    else:
        exact = False
        c, x = _mp_const(v, 400)
        for _ in range(terms):
            a = int(c.floor(x))
            out_terms.append(a)
            x -= a
            if x == 0:
                break
            x = 1 / x
    convergents, (h0, h1, k0, k1) = [], (1, out_terms[0], 0, 1)
    convergents.append(str(h1))
    for a in out_terms[1:]:
        h0, h1 = h1, a * h1 + h0
        k0, k1 = k1, a * k1 + k0
        convergents.append(f"{h1}/{k1}")
    return {"terms": out_terms, "notation": f"[{out_terms[0]}; " +
            ", ".join(map(str, out_terms[1:])) + "]", "convergents": convergents,
            "exact_input": exact}


@tool("math.egyptian_fraction")
def egyptian_fraction(fraction: Annotated[str, Field(max_length=100, description="e.g. "
                                                     "'4/13'")]) -> dict:
    """Write a fraction as a sum of distinct unit fractions (1/a + 1/b + ...) by the greedy
    Fibonacci-Sylvester algorithm; a whole part is kept separate."""
    f = _q(fraction)
    if f <= 0:
        raise ToolError("invalid_input", "the fraction must be positive")
    whole = f.numerator // f.denominator
    f -= whole
    parts = []
    while f > 0:
        if len(parts) >= 40 or f.denominator > 10 ** 400:
            raise ToolError("out_of_range", "the expansion grows too large")
        d = -(-f.denominator // f.numerator)
        parts.append(d)
        f -= Fraction(1, d)
    return {"whole": whole, "denominators": parts,
            "sum": " + ".join(([str(whole)] if whole else []) + [f"1/{d}" for d in parts])}


@tool("math.integer_partitions")
def integer_partitions(
    n: Annotated[int, Field(ge=0, le=20000)],
    max_part: Annotated[int | None, Field(ge=1, le=20000, description="Only parts up to "
                                          "this size")] = None,
    list_them: Annotated[bool, Field(description="Also list the partitions (n <= 40)")]
    = False,
) -> dict:
    """Number of integer partitions p(n): the ways to write n as a sum of positive integers
    regardless of order (p(5) = 7), optionally with a largest-part limit, and the list for
    small n."""
    k = min(max_part or n, n) if n else 0
    ways = [1] + [0] * n
    for part in range(1, k + 1):
        for s in range(part, n + 1):
            ways[s] += ways[s - part]
    out = {"n": n, "max_part": max_part, "count": ways[n]}
    if list_them:
        if n > 40:
            raise ToolError("out_of_range", "listing is limited to n <= 40")
        res = []

        def gen(rem, mx, cur):
            if rem == 0:
                res.append(list(cur))
                return
            for p in range(min(rem, mx), 0, -1):
                cur.append(p)
                gen(rem - p, p, cur)
                cur.pop()
        gen(n, k or 1, [])
        out["partitions"] = res if n else [[]]
    return out


@tool("math.pythagorean_triples")
def pythagorean_triples(
    max_hypotenuse: Annotated[int, Field(ge=5, le=100000)] = 100,
    primitive_only: bool = False,
    leg: Annotated[int | None, Field(ge=1, le=10 ** 9, description="Only triples with this "
                                     "leg")] = None,
) -> dict:
    """Pythagorean triples a² + b² = c² (a < b < c) with c up to a limit, by Euclid's
    formula; or every triple containing a given leg."""
    found = set()
    if leg is not None:
        a = leg
        for d in range(1, a + 1):
            if (a * a) % d == 0:
                e = a * a // d
                if d < e and (d + e) % 2 == 0:
                    b, c = (e - d) // 2, (e + d) // 2
                    if b > 0:
                        t = tuple(sorted((a, b))) + (c,)
                        if not primitive_only or _m.gcd(_m.gcd(t[0], t[1]), c) == 1:
                            found.add(t)
            if d * d > a * a:
                break
    else:
        m = 2
        while m * m + 1 <= max_hypotenuse:
            for n in range(1, m):
                if (m - n) % 2 and _m.gcd(m, n) == 1:
                    a, b, c = m * m - n * n, 2 * m * n, m * m + n * n
                    k = 1
                    while k * c <= max_hypotenuse:
                        found.add(tuple(sorted((k * a, k * b))) + (k * c,))
                        if primitive_only:
                            break
                        k += 1
            m += 1
    rows = sorted(found, key=lambda t: (t[2], t[0]))
    if len(rows) > 5000:
        raise ToolError("out_of_range", "more than 5000 triples; lower max_hypotenuse")
    return {"triples": [list(t) for t in rows], "count": len(rows)}


def _factor_small(n: int) -> dict[int, int]:
    f, d = {}, 2
    while d * d <= n:
        while n % d == 0:
            f[d] = f.get(d, 0) + 1
            n //= d
        d += 1 if d == 2 else 2
        if d > 10 ** 7:
            raise ToolError("out_of_range", "the modulus is too hard to factor")
    if n > 1:
        f[n] = f.get(n, 0) + 1
    return f


def _phi(n: int, f: dict[int, int]) -> int:
    r = n
    for p in f:
        r = r // p * (p - 1)
    return r


@tool("math.modular_order")
def modular_order(modulus: Annotated[int, Field(ge=2, le=10 ** 14)],
                  a: Annotated[int | None, Field(description="Find the order of this "
                                                 "number")] = None) -> dict:
    """Multiplicative order of a modulo n (the least k with a^k ≡ 1), Euler's totient, and
    the smallest primitive root of n when one exists (n = 1, 2, 4, p^k or 2p^k)."""
    n = modulus
    phi = _phi(n, _factor_small(n))
    pf = list(_factor_small(phi))

    def order(x: int) -> int | None:
        if _m.gcd(x, n) != 1:
            return None
        k = phi
        for p in pf:
            while k % p == 0 and pow(x, k // p, n) == 1:
                k //= p
        return k
    nf = _factor_small(n)
    odd = [p for p in nf if p != 2]
    has_root = n in (2, 4) or (len(odd) == 1 and nf.get(2, 0) <= 1)
    root = None
    if has_root:
        for g in range(1, n):
            if order(g) == phi:
                root = g
                break
    out = {"modulus": n, "totient": phi, "has_primitive_root": has_root,
           "smallest_primitive_root": root}
    if a is not None:
        o = order(a % n)
        out["a"] = a
        out["order"] = o
        if o is None:
            out["note"] = f"gcd({a}, {n}) > 1, so a has no multiplicative order"
        else:
            out["is_primitive_root"] = o == phi
    return out


@tool("math.jacobi_symbol")
def jacobi_symbol(a: Int, n: Annotated[int, Field(ge=1, le=10 ** 300, description="Odd "
                                                  "positive number")]) -> dict:
    """Jacobi symbol (a/n), which is the Legendre symbol when n is an odd prime: 1 if a is a
    nonzero quadratic residue mod p, -1 if not, 0 if p divides a."""
    if n % 2 == 0:
        raise ToolError("invalid_input", "n must be odd")
    a, m, r = a % n, n, 1
    while a:
        while a % 2 == 0:
            a //= 2
            if m % 8 in (3, 5):
                r = -r
        a, m = m, a
        if a % 4 == 3 and m % 4 == 3:
            r = -r
        a %= m
    return {"symbol": r if m == 1 else 0}


@tool("math.constant_digits", rules=("mpmath",))
def constant_digits(
    constant: Annotated[str, Field(max_length=30, description="pi, e, phi (golden ratio), "
                                   "sqrt2, sqrt3, ln2, euler_gamma, catalan, apery, "
                                   "pi_squared, or sqrt(n)")],
    digits: Annotated[int, Field(ge=1, le=10000, description="Digits after the decimal "
                                 "point")] = 50,
) -> dict:
    """The first N digits of a mathematical constant, correctly truncated (not rounded): pi, e, the golden
    ratio, square roots, ln 2, Euler-Mascheroni gamma, Catalan's and Apéry's constants."""
    c, x = _mp_const(constant.strip().lower(), digits + 20)
    whole = int(c.floor(x))
    frac = int(c.floor((x - whole) * c.mpf(10) ** digits))
    s = f"{whole}." + str(frac).rjust(digits, "0")
    return {"constant": constant, "digits": digits, "value": s,
            "nth_digit": int(s[-1])}


def _diff_table(seq):
    rows = [seq]
    while len(rows[-1]) > 1 and any(rows[-1]):
        r = rows[-1]
        rows.append([r[i + 1] - r[i] for i in range(len(r) - 1)])
    return rows


@tool("math.sequence")
def sequence(
    terms: Annotated[list[NumText], Field(min_length=3, max_length=100,
                                          description="Known terms in order")],
    next_count: Annotated[int, Field(ge=1, le=50)] = 3,
    nth: Annotated[int | None, Field(ge=1, le=10 ** 6, description="Also compute term "
                                     "number n (the first term is n = 1)")] = None,
) -> dict:
    """Identify a number sequence and say what comes next: arithmetic, geometric, polynomial (found by
    finite differences, e.g. squares or triangular numbers) or a linear recurrence like
    Fibonacci. Gives the rule, the next terms, the n-th term and the sum of the given
    terms. Exact."""
    s = [_q(t) for t in terms]
    k = len(s)
    kind, rule, gen = None, None, None
    d = [s[i + 1] - s[i] for i in range(k - 1)]
    if len(set(d)) == 1:
        kind = "arithmetic"
        rule = f"a(n) = {_fs(s[0])} + {_fs(d[0])}(n - 1)"
        gen = lambda n: s[0] + d[0] * (n - 1)  # noqa: E731
    elif all(x != 0 for x in s) and len({s[i + 1] / s[i] for i in range(k - 1)}) == 1:
        q = s[1] / s[0]
        kind = "geometric"
        rule = f"a(n) = {_fs(s[0])} · ({_fs(q)})^(n - 1)"
        gen = lambda n: s[0] * q ** (n - 1)  # noqa: E731
    else:
        rows = _diff_table(s)
        if not any(rows[-1]) and len(rows) - 2 <= k - 2 and len(rows) >= 3:
            deg = len(rows) - 2
            kind = f"polynomial of degree {deg}"
            pts = list(range(1, deg + 2))

            def gen(n, pts=pts):
                tot = Fraction(0)
                for i, xi in enumerate(pts):
                    term = s[xi - 1]
                    for j, xj in enumerate(pts):
                        if i != j:
                            term *= Fraction(n - xj, xi - xj)
                    tot += term
                return tot
            import sympy as sp

            nn = sp.Symbol("n")
            poly = sp.interpolate([(x, sp.Rational(str(s[x - 1]))) for x in pts], nn)
            rule = f"a(n) = {sp.expand(poly)}"
        elif k >= 5:
            # a(n) = p a(n-1) + q a(n-2), solved from the first equations, checked on the rest
            a0, a1, a2, a3 = s[0], s[1], s[2], s[3]
            det = a1 * a1 - a0 * a2
            if det != 0:
                p = (a2 * a1 - a0 * a3) / det
                qq = (a1 * a3 - a2 * a2) / det
                if all(s[i] == p * s[i - 1] + qq * s[i - 2] for i in range(2, k)):
                    kind = "linear recurrence"
                    rule = f"a(n) = {_fs(p)}·a(n-1) + {_fs(qq)}·a(n-2)"

                    def gen(n, p=p, qq=qq):
                        x, y = s[0], s[1]
                        if n == 1:
                            return x
                        for _ in range(n - 2):
                            x, y = y, p * y + qq * x
                        return y
    if gen is None:
        return {"identified": False, "differences": [_fs(x) for x in d],
                "note": "not arithmetic, geometric, polynomial or a 2-term linear recurrence"}
    nxt = [_fs(gen(i)) for i in range(k + 1, k + 1 + next_count)]
    out = {"identified": True, "kind": kind, "rule": rule, "next": nxt,
           "sum_of_given": _fs(sum(s, Fraction(0)))}
    if nth is not None:
        if kind == "linear recurrence" and nth > 20000:
            raise ToolError("out_of_range", "nth is limited to 20000 for recurrences")
        out["nth"] = {"n": nth, "value": _fs(gen(nth))}
    return out


_SEQS = ("catalan", "bell", "lucas", "fibonacci", "triangular", "pentagonal", "harmonic",
         "bernoulli", "derangements", "motzkin", "stirling2", "stirling1", "euler_zigzag",
         "tetrahedral", "pell")


@tool("math.special_numbers")
def special_numbers(
    kind: Annotated[Literal[_SEQS], Field(description="stirling1/stirling2 need k; "
                                          "harmonic and bernoulli are exact fractions")],
    n: Annotated[int, Field(ge=0, le=2000)],
    k: Annotated[int | None, Field(ge=0, le=2000)] = None,
) -> dict:
    """Named integer sequences, exactly: Catalan, Bell, Lucas, Fibonacci, triangular,
    pentagonal, tetrahedral and Pell numbers, harmonic numbers H(n), Bernoulli numbers B(n),
    derangements !n, Motzkin numbers, Euler zigzag numbers and Stirling numbers of both kinds
    S(n, k) and s(n, k)."""
    import sympy as sp

    if kind in ("stirling1", "stirling2"):
        if k is None:
            raise ToolError("invalid_input", "Stirling numbers need k")
        v = sp.functions.combinatorial.numbers.stirling(n, k, kind=1 if kind == "stirling1"
                                                        else 2, signed=kind == "stirling1")
    else:
        fn = {
            "catalan": lambda: sp.catalan(n), "bell": lambda: sp.bell(n),
            "lucas": lambda: sp.lucas(n), "fibonacci": lambda: sp.fibonacci(n),
            "triangular": lambda: n * (n + 1) // 2, "pentagonal": lambda: n * (3 * n - 1) // 2,
            "tetrahedral": lambda: n * (n + 1) * (n + 2) // 6,
            "harmonic": lambda: sp.harmonic(n), "bernoulli": lambda: sp.bernoulli(n),
            "derangements": lambda: sp.subfactorial(n), "motzkin": lambda: sp.motzkin(n),
            "euler_zigzag": lambda: sp.functions.combinatorial.numbers.andre(n),
            "pell": lambda: _pell(n),
        }[kind]
        v = fn()
    v = sp.Rational(v)
    s = str(v.p) if v.q == 1 else f"{v.p}/{v.q}"
    return {"kind": kind, "n": n, **({"k": k} if k is not None else {}), "value": s,
            "digits": len(str(abs(v.p)))}


def _pell(n: int) -> int:
    a, b = 0, 1
    for _ in range(n):
        a, b = b, 2 * b + a
    return a


@tool("math.compare_numbers")
def compare_numbers(values: Annotated[list[NumText], Field(min_length=2, max_length=1000,
                                                           description="e.g. ['9.11', "
                                                           "'9.9'] or ['3/7', '0.43', "
                                                           "'42%']")]) -> dict:
    """Compare and order numbers exactly, mixing decimals, fractions, percentages and
    scientific notation: which is bigger or larger (9.9 > 9.11), the sorted order, the smallest and
    largest, and for two values their difference and ratio."""
    qs = [_q(v) for v in values]
    order = sorted(range(len(qs)), key=lambda i: (qs[i], i))
    out = {"ascending": [str(values[i]) for i in order],
           "descending": [str(values[i]) for i in reversed(order)],
           "smallest": str(values[order[0]]), "largest": str(values[order[-1]]),
           "all_equal": len(set(qs)) == 1}
    if len(qs) == 2:
        a, b = qs
        out["relation"] = f"{values[0]} {'<' if a < b else '>' if a > b else '='} {values[1]}"
        out["difference"] = _dec_str(a - b)
        out["difference_exact"] = _fs(a - b)
        if b != 0:
            out["ratio"] = _dec_str(a / b)
    return out


@tool("math.repeating_decimal")
def repeating_decimal(
    value: Annotated[str, Field(max_length=200, description="A fraction '7/12', or a "
                                "repeating decimal with the repeat in brackets '0.58(3)' "
                                "or as '0.583...' is not accepted")],
) -> dict:
    """Convert between fractions and repeating decimals exactly: 7/12 = 0.58(3), and
    0.(142857) = 1/7. Gives the repeating block and its length."""
    v = value.strip()
    m = re.fullmatch(r"([-+]?)(\d*)\.(\d*)\((\d+)\)", v)
    if m:
        sign, whole, pre, rep = m.groups()
        whole = whole or "0"
        a = Fraction(int(whole + pre + rep) - int(whole + pre), 10 ** len(pre) *
                     (10 ** len(rep) - 1))
        f = -a if sign == "-" else a
        return {"fraction": _fs(f), "decimal": v}
    f = _q(v)
    sign = "-" if f < 0 else ""
    f = abs(f)
    whole, rem = divmod(f.numerator, f.denominator)
    seen, digits = {}, []
    while rem and rem not in seen:
        if len(digits) > 100000:
            raise ToolError("out_of_range", "the period is too long")
        seen[rem] = len(digits)
        rem *= 10
        d, rem = divmod(rem, f.denominator)
        digits.append(str(d))
    if not rem:
        return {"fraction": _fs(f if not sign else -f),
                "decimal": f"{sign}{whole}" + ("." + "".join(digits) if digits else ""),
                "terminating": True, "period": 0}
    i = seen[rem]
    pre, rep = "".join(digits[:i]), "".join(digits[i:])
    return {"fraction": _fs(f if not sign else -f), "decimal": f"{sign}{whole}.{pre}({rep})",
            "terminating": False, "repeating_block": rep, "period": len(rep),
            "non_repeating": pre}


@tool("math.number_properties")
def number_properties(n: Annotated[int, Field(ge=-(10 ** 18), le=10 ** 18)]) -> dict:
    """Properties of an integer at a glance: even or odd, prime, perfect square or cube,
    triangular, Fibonacci, palindrome, digit count and sum, number of divisors, and whether
    it is perfect, abundant or deficient."""
    a = abs(n)
    sq, cb = _m.isqrt(a), round(a ** (1 / 3)) if a else 0
    while cb ** 3 > a:
        cb -= 1
    while (cb + 1) ** 3 <= a:
        cb += 1
    out = {"n": n, "even": n % 2 == 0, "digits": len(str(a)),
           "digit_sum": sum(map(int, str(a))), "palindrome": str(a) == str(a)[::-1],
           "perfect_square": n >= 0 and sq * sq == a, "perfect_cube": cb ** 3 == a,
           "triangular": n >= 0 and _m.isqrt(8 * a + 1) ** 2 == 8 * a + 1,
           "fibonacci": n >= 0 and any(_m.isqrt(5 * a * a + s) ** 2 == 5 * a * a + s
                                       for s in (4, -4) if 5 * a * a + s >= 0)}
    if a >= 1 and a <= 10 ** 14:
        f = _factor_small(a) if a > 1 else {}
        out["prime"] = a > 1 and len(f) == 1 and list(f.values())[0] == 1 and n > 0
        out["factorization"] = " × ".join(f"{p}^{e}" if e > 1 else str(p)
                                          for p, e in sorted(f.items())) or "1"
        nd, sd = 1, 1
        for p, e in f.items():
            nd *= e + 1
            sd *= (p ** (e + 1) - 1) // (p - 1)
        out["divisor_count"] = nd
        proper = sd - a
        out["classification"] = ("perfect" if proper == a else "abundant" if proper > a
                                 else "deficient") if n > 0 else None
    return out
