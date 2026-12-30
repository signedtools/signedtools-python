# Copied from the SignedTools service by dev/sync_core.py: do not edit here.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Calculator work that runs inside sandbox workers: elementary functions and plain numeric
expressions, exact where sympy finds a closed form, with a decimal to many digits.

Like symwork, this must not import signedtools._core.tools.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from typing import Any

import sympy as sp

from signedtools._core import symparse
from signedtools._core.errors import ToolError
from signedtools._core.symparse import parse

_FWD = ("sin", "cos", "tan", "cot", "sec", "csc")
_INV = {"asin": sp.asin, "acos": sp.acos, "atan": sp.atan, "acot": sp.acot,
        "arcsin": sp.asin, "arccos": sp.acos, "arctan": sp.atan}
_DEG = sp.pi / 180


@contextmanager
def _degrees(on: bool):
    """Parse with trig functions taking and returning degrees. Workers run one call at a
    time, so swapping the table for the length of one parse is safe."""
    if not on:
        yield
        return
    saved = dict(symparse.FUNCS)
    try:
        for n in _FWD:
            f = saved[n]
            symparse.FUNCS[n] = lambda x, f=f: f(x * _DEG)
        for n, f in _INV.items():
            symparse.FUNCS[n] = lambda x, f=f: f(x) / _DEG
        symparse.FUNCS["atan2"] = lambda y, x: sp.atan2(y, x) / _DEG
        yield
    finally:
        symparse.FUNCS.clear()
        symparse.FUNCS.update(saved)


MAX_SHOWN = 4000      # digits of an integer result written out in full


def _number(e: Any, digits: int) -> dict:
    try:
        return _number_inner(e, digits)
    except (OverflowError, ValueError) as x:
        raise ToolError("out_of_range", "the result is too large or too small to compute "
                        f"({str(x)[:80]})") from None


def _number_inner(e: Any, digits: int) -> dict:
    if e.free_symbols:
        raise ToolError("invalid_input", "the expression has variables ("
                        + ", ".join(sorted(s.name for s in e.free_symbols))
                        + "); give numbers only, or use algebra.evaluate to substitute values")
    if e.has(sp.zoo, sp.nan) or e in (sp.oo, -sp.oo):
        raise ToolError("undefined", "the result is undefined or infinite (e.g. a division "
                        "by zero, or tan of 90 degrees)")
    v = sp.N(e, digits)
    re_, im_ = v.as_real_imag()
    if im_ != 0 and abs(im_) > abs(re_) * sp.Float(10) ** (-digits - 5):
        sign = "-" if im_ < 0 else "+"
        out = {"real": False, "decimal": f"{_plain(re_, digits)} {sign} {_plain(abs(im_), digits)}i",
               "note": "the result is a complex number (e.g. the square root or log of a "
                       "negative number)"}
    else:
        out = {"real": True, "decimal": _plain(sp.N(re_, digits), digits)}
    if e.is_Integer and abs(int(e)).bit_length() > MAX_SHOWN * 3.3219:
        m = abs(int(e))
        k = int((m.bit_length() - 1) * 0.30102999566398)   # 10^k <= m, maybe one short
        n = k + 2 if m >= 10 ** (k + 1) else k + 1
        out["digit_count"] = n
        out["scientific"] = _plain(sp.N(e, digits), digits)
        out["note"] = f"an integer of {n} digits; shown in scientific notation"
        return out
    text = str(e)
    if e.is_Integer:
        out["decimal"] = text              # every digit of an integer, never a rounding
        if len(text.lstrip("-")) > digits:
            out["digit_count"] = len(text.lstrip("-"))
            out["scientific"] = _plain(sp.N(e, digits), digits)
    elif len(text) <= 300 and not isinstance(e, sp.Float) and text != out["decimal"]:
        out["exact"] = text
    return out


def _plain(v: Any, digits: int) -> str:
    """mpmath-style text without a trailing run of zeros, scientific only when huge or tiny."""
    s = sp.Float(v, digits)
    m = re.fullmatch(r"(-?)(\d+)\.?(\d*)e?([-+]?\d+)?", str(s).replace("*10**", "e"))
    if not m:
        return str(s)
    t = str(s)
    if "e" in t:
        mant, exp = t.split("e")
        mant = mant.rstrip("0").rstrip(".") if "." in mant else mant
        return f"{mant}e{int(exp)}"
    return t.rstrip("0").rstrip(".") if "." in t else t


def calculate(expression: str, digits: int, degrees: bool) -> dict:
    expression = re.sub(r"(?<![\w.])(\d+)\s*!(?!=)", r"factorial(\1)", expression)
    with _degrees(degrees):
        e = parse(expression)
    big = e.is_Integer and abs(int(e)).bit_length() > 1000
    shown = expression.strip() if big else str(e)
    out = {"expression": shown if len(shown) < 300 else expression.strip(), **_number(e, digits),
           "digits": digits}
    if re.search(r"(?<![\w.])log\s*\((?:[^(),]|\([^()]*\))*\)", expression):
        out["log_note"] = ("log(x) with one argument is the natural log (base e); write "
                           "log10(x) or log(x, 10) for base 10")
    if re.search(r"\b(a?(sin|cos|tan|cot|sec|csc)|arc\w+)\s*\(", expression):
        out["angle_unit"] = "degrees" if degrees else "radians"
    return out


_ONE = {
    "ln": lambda x: sp.log(x), "log10": lambda x: sp.log(x, 10), "log2": lambda x: sp.log(x, 2),
    "exp": sp.exp, "sqrt": sp.sqrt, "square": lambda x: x ** 2, "cube": lambda x: x ** 3,
    "abs": sp.Abs, "sign": sp.sign, "floor": sp.floor, "ceil": sp.ceiling,
    "trunc": lambda x: sp.sign(x) * sp.floor(sp.Abs(x)),
    "frac": lambda x: x - sp.sign(x) * sp.floor(sp.Abs(x)),
    "reciprocal": lambda x: 1 / x,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh, "asinh": sp.asinh, "acosh": sp.acosh,
    "atanh": sp.atanh, "coth": sp.coth, "sech": sp.sech, "csch": sp.csch,
}
_TRIG = {"sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "cot": sp.cot, "sec": sp.sec,
         "csc": sp.csc}
_ATRIG = {"asin": sp.asin, "acos": sp.acos, "atan": sp.atan, "acot": sp.acot,
          "asec": sp.asec, "acsc": sp.acsc}
# Real domains, checked before evaluating so errors name the rule.
_DOMAIN = {
    "ln": (lambda x: x > 0, "x > 0"), "log10": (lambda x: x > 0, "x > 0"),
    "log2": (lambda x: x > 0, "x > 0"), "log": (lambda x: x > 0, "x > 0"),
    "sqrt": (lambda x: x >= 0, "x >= 0 (the square root of a negative number is imaginary)"),
    "asin": (lambda x: -1 <= x <= 1, "-1 <= x <= 1"), "acos": (lambda x: -1 <= x <= 1, "-1 <= x <= 1"),
    "asec": (lambda x: abs(x) >= 1, "|x| >= 1"), "acsc": (lambda x: abs(x) >= 1, "|x| >= 1"),
    "acosh": (lambda x: x >= 1, "x >= 1"), "atanh": (lambda x: -1 < x < 1, "-1 < x < 1"),
    "reciprocal": (lambda x: x != 0, "x != 0"),
}


def function(name: str, x: str, y: str | None, digits: int, degrees: bool) -> dict:
    xv = parse(x)
    if xv.free_symbols:
        raise ToolError("invalid_input", "x must be a number, like 2.5, 1/3, sqrt(2) or pi/4")
    yv = None
    if y is not None:
        yv = parse(y)
        if yv.free_symbols:
            raise ToolError("invalid_input", "the second value must be a number")
    if not xv.is_real:
        raise ToolError("invalid_input", "x must be a real number")
    xn = float(sp.N(xv, 30)) if abs(sp.N(xv, 30)) < 1e300 else float(sp.sign(xv)) * 1e300
    if name in _DOMAIN and not _DOMAIN[name][0](xn):
        raise ToolError("domain_error", f"{name} is defined for real numbers only when "
                        f"{_DOMAIN[name][1]}")
    note = None
    if name in _ONE:
        r = _ONE[name](xv)
    elif name in _TRIG:
        arg = xv * _DEG if degrees else xv
        r = _TRIG[name](arg)
    elif name in _ATRIG:
        rad = _ATRIG[name](xv)
        r = rad / _DEG if degrees else rad
    elif name == "atan2":
        if yv is None:
            raise ToolError("invalid_input", "atan2 takes y as x and the horizontal value as "
                            "'second' (atan2(y, x), the angle of the point (x, y))")
        if xv == 0 and yv == 0:
            raise ToolError("undefined", "atan2(0, 0) is undefined")
        rad = sp.atan2(xv, yv)
        r = rad / _DEG if degrees else rad
    elif name == "log":
        b = yv if yv is not None else sp.Integer(10)
        if not (b.is_positive and b != 1):
            raise ToolError("domain_error", "the log base must be positive and not 1")
        r = sp.log(xv, b)
        note = f"log base {b}"
    elif name == "antilog":
        b = yv if yv is not None else sp.Integer(10)
        r = b ** xv
        note = f"{b} to the power x (the inverse of log base {b})"
    elif name == "power":
        if yv is None:
            raise ToolError("invalid_input", "power needs the exponent as 'second'")
        if xv == 0 and yv.is_negative:
            raise ToolError("division_by_zero", "0 to a negative power is undefined")
        if xv.is_Rational and yv.is_number and xv not in (0, 1, -1):
            size = abs(float(sp.N(yv))) * (len(str(abs(xv.p))) + len(str(xv.q)))
            if size > symparse.MAX_DIGITS:
                if xv.is_Integer and yv.is_Integer:
                    raise ToolError("out_of_range", "that power has too many digits to "
                                    "compute")
                xv = sp.Float(xv, digits + 15)      # exact form too large: go decimal
        r = symparse._power(xv, yv)
        if xv.is_negative and not yv.is_integer:
            q = sp.nsimplify(yv)
            if q.is_Rational and q.q % 2 == 1:
                r = sp.sign(xv) ** q.p * sp.Abs(xv) ** q
                note = "real root of a negative base (odd denominator)"
    elif name in ("cbrt", "root"):
        n = sp.Integer(3) if name == "cbrt" else yv
        if n is None or not (n.is_integer and n != 0):
            raise ToolError("invalid_input", "root needs a whole-number degree n as 'second'")
        if xv.is_negative and n % 2 == 0:
            raise ToolError("domain_error", "an even root of a negative number is not real")
        r = sp.real_root(xv, n)
    else:
        raise ToolError("invalid_input", f"unknown function {name!r}")
    out = {"function": name, "x": str(xv), **_number(r, digits), "digits": digits}
    if yv is not None:
        out["second"] = str(yv)
    if name in _TRIG or name in _ATRIG or name == "atan2":
        out["angle_unit"] = "degrees" if degrees else "radians"
        if name in _ATRIG or name == "atan2":
            out["radians_exact"] = str(rad)
            out["degrees_decimal"] = _plain(sp.N(rad / _DEG, digits), digits)
    if note:
        out["note"] = note
    return out


_REC_LHS = re.compile(r"^\s*([A-Za-z]\w{0,15})\s*\(\s*n\s*\)\s*=(?!=)\s*(.+)$", re.S)
_REC_BITS = 40_000            # about 12,000 digits


def _rec_text(v: Any) -> dict:
    """A term as exact text when it is reasonably short, else a decimal and a digit count."""
    from fractions import Fraction
    if isinstance(v, int):
        v = Fraction(v)
    if isinstance(v, Fraction):
        if v.denominator == 1:
            n = v.numerator
            if n.bit_length() <= 13_000:
                return {"value": str(n)}
            a = abs(n)
            e = int((a.bit_length() - 1) * 0.30102999566398120)
            while 10 ** (e + 1) <= a:
                e += 1
            while 10 ** e > a:
                e -= 1
            head = str(a // 10 ** (e - 19))          # 20 significant digits, no long str()
            mant = (head[0] + "." + head[1:]).rstrip("0").rstrip(".")
            return {"value": None, "digits": e + 1,
                    "decimal": f"{'-' if n < 0 else ''}{mant}e{e}"}
        if v.numerator.bit_length() + v.denominator.bit_length() <= 6000:
            return {"value": f"{v.numerator}/{v.denominator}",
                    "decimal": _plain(sp.Rational(v.numerator, v.denominator), 20)}
        return {"value": None, "decimal": _plain(sp.Rational(v.numerator, v.denominator), 20)}
    text = str(v)
    out = {"value": text if len(text) <= 4000 else None}
    if not v.is_Integer:
        out["decimal"] = _plain(sp.N(v, 20), 20)
    return out


def _rec_stepper(rhs, n, prev: dict):
    """Exact Fraction stepping when the recurrence is linear in the earlier terms with
    coefficients that are polynomials in n; None otherwise."""
    from fractions import Fraction
    syms = [prev[k] for k in sorted(prev)]
    try:
        poly = sp.Poly(sp.expand(rhs), *syms)
    except sp.PolynomialError:
        return None
    if poly.total_degree() > 1:
        return None
    parts = []
    for monom, coeff in poly.terms():
        try:
            cp = sp.Poly(coeff, n)
        except sp.PolynomialError:
            return None
        cs = []
        for c in cp.all_coeffs():
            if not c.is_Rational:
                return None
            cs.append(Fraction(int(c.p), int(c.q)))
        k = next((sorted(prev)[j] for j, e in enumerate(monom) if e), None)
        parts.append((k, cs))
    integral = all(x.denominator == 1 for _, cs in parts for x in cs)
    if integral:
        parts = [(k, [int(x) for x in cs]) for k, cs in parts]

    def step(i: int, vals: dict):
        total = 0 if integral else Fraction(0)
        for k, cs in parts:
            c = 0
            for x in cs:
                c = c * i + x
            if c:
                total += c if k is None else c * vals[i - k]
        return total
    step.integral = integral
    step.width = max(1, len(parts))
    return step


def recurrence(equation: str, initial: dict[str, str], terms: int, nth: int | None) -> dict:
    from fractions import Fraction
    m = _REC_LHS.match(equation)
    if not m:
        raise ToolError("invalid_input", "write the recurrence as a(n) = ... using a(n-1), "
                        "a(n-2), ...")
    name, rhs_text = m.group(1), m.group(2)
    pat = re.compile(rf"\b{re.escape(name)}\s*\(\s*n\s*-\s*(\d+)\s*\)")
    ks = sorted({int(k) for k in pat.findall(rhs_text)})
    if not ks or ks[0] == 0:
        raise ToolError("invalid_input", f"the right side must use {name}(n-1), {name}(n-2), ...")
    order = ks[-1]
    if order > 20:
        raise ToolError("out_of_range", "recurrences up to order 20")
    body = pat.sub(lambda mm: f"Tprev{mm.group(1)}", rhs_text)
    if re.search(rf"\b{re.escape(name)}\s*\(", body):
        raise ToolError("invalid_input", f"use {name}(n-k) with a whole number k only")
    rhs = parse(body)
    n = next((s for s in rhs.free_symbols if s.name == "n"), sp.Symbol("n"))
    found = {s.name: s for s in rhs.free_symbols}
    prev = {k: found.get(f"Tprev{k}", sp.Symbol(f"Tprev{k}")) for k in ks}
    extra = set(found) - {"n"} - {f"Tprev{k}" for k in ks}
    if extra:
        raise ToolError("invalid_input", "unknown names in the recurrence: " + ", ".join(sorted(extra)))
    try:
        init = {int(k): parse(v) for k, v in initial.items()}
    except ValueError:
        raise ToolError("invalid_input", "initial keys must be whole-number indices") from None
    if not init:
        raise ToolError("invalid_input", f"give {order} initial value(s)")
    start = min(init)
    need = list(range(start, start + order))
    missing = [i for i in need if i not in init]
    if missing:
        raise ToolError("invalid_input", f"an order-{order} recurrence needs initial values "
                        f"at {need}; missing {missing}")
    last = start + terms - 1
    target = max(last, nth if nth is not None else last)
    if nth is not None and nth < start:
        raise ToolError("invalid_input", f"nth must be at least {start}")
    fast = _rec_stepper(rhs, n, prev) if all(init[i].is_Rational for i in need) else None
    limit = 100_000 if fast else 5000
    if target > limit:
        raise ToolError("out_of_range", f"terms up to n = {limit} for this recurrence")
    vals: dict = {}
    ints = False
    if fast:
        ints = fast.integral and all(init[i].is_Integer for i in need)
        for i in need:
            vals[i] = int(init[i]) if ints else Fraction(int(init[i].p), int(init[i].q))
        step = fast
    else:
        vals = {i: init[i] for i in need}
        fn = sp.lambdify([n] + [prev[k] for k in ks], rhs, modules="sympy")

        def step(i, v):
            return sp.nsimplify(fn(sp.Integer(i), *[v[i - k] for k in ks]))
    work = 0                    # bit operations: a fixed budget keeps answers reproducible
    for i in range(start + order, target + 1):
        x = step(i, vals)
        if fast:
            if not ints and not isinstance(x, Fraction):
                x = Fraction(x)
            num = x if ints else x.numerator
            den_bits = 0 if ints else x.denominator.bit_length()
            bits = max(abs(num).bit_length(), den_bits)
            if bits > _REC_BITS:
                raise ToolError("out_of_range", f"term {i} has more than 12,000 digits; ask "
                                "for fewer terms or a smaller nth")
            work += fast.width * (bits + 64) * (1 if ints else 12)
            if work > 2_000_000_000:
                raise ToolError("out_of_range", f"the terms grow too large to reach n = "
                                f"{target} (stopped at n = {i}); ask for a smaller nth")
        elif x.is_Rational and (abs(x.p).bit_length() > _REC_BITS or x.q.bit_length() > _REC_BITS):
            raise ToolError("out_of_range", f"term {i} has more than 12,000 digits")
        vals[i] = x
        if i - order - 1 > last:
            del vals[i - order - 1]     # past the listed terms only the last few are needed
    out = {"recurrence": f"{name}(n) = {rhs_text.strip()}", "order": order,
           "method": "exact iteration" if fast else "symbolic iteration",
           "terms": [{"n": i, **_rec_text(vals[i])} for i in range(start, last + 1)]}
    f = sp.Function(name)
    closed = None
    try:
        sol = sp.rsolve(f(n) - rhs.subs({prev[k]: f(n - k) for k in ks}), f(n),
                        {f(i): init[i] for i in need})
        if sol is not None:
            closed = sp.simplify(sol)
    except (ValueError, NotImplementedError, TypeError, AttributeError, sp.PolynomialError):
        closed = None

    def as_sym(v):
        if isinstance(v, int):
            return sp.Integer(v)
        return sp.Rational(v.numerator, v.denominator) if isinstance(v, Fraction) else v
    if closed is not None:
        ok = all(sp.simplify(closed.subs(n, i) - as_sym(vals[i])) == 0
                 for i in range(start, min(last, start + 12) + 1))
        if ok:
            out["closed_form"] = str(closed)
            out["closed_form_latex"] = sp.latex(closed)
        else:
            closed = None
    if closed is None:
        out["closed_form"] = None
        out["note"] = "no closed form found (sympy rsolve handles linear recurrences with " \
                      "constant or polynomial coefficients); the terms are exact"
    if nth is not None:
        out["nth"] = {"n": nth, **_rec_text(vals[nth])}
    return out
