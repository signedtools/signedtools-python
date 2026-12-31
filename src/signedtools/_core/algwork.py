# Copied from the SignedTools service by dev/sync_core.py: do not edit here.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""More exact algebra, run inside sandbox workers like symwork: complex numbers, function
analysis and operations, binomial expansion, conic sections, polynomial root facts and
polynomials from roots, and exact vector spaces (null space, Gram-Schmidt, Cramer's rule).

Takes and returns plain JSON-able values; parses with symparse, never with eval. Must not
import signedtools._core.tools.
"""

from __future__ import annotations

import inspect
import math
import re
from collections import Counter
from typing import Any

import sympy as sp

from signedtools._core.errors import ToolError
from signedtools._core.symparse import parse, parse_equation, pick_variable
from signedtools._core.symwork import _dec, _matrix, _noting_constants, _sorted


def _s(e: Any) -> str:
    return str(e)


def _num(text: str, what: str) -> Any:
    """An exact number; i and j may stand for the imaginary unit."""
    e = _imag_units(parse(text))
    if e.free_symbols:
        raise ToolError("invalid_input", f"the {what} must be a number, not contain "
                        + ", ".join(sorted(s.name for s in e.free_symbols)))
    return e


def _imag_units(e: Any) -> Any:
    return e.subs({s: sp.I for s in e.free_symbols if s.name in ("i", "j")})


def _simp(e: Any) -> Any:
    try:
        return sp.simplify(e)
    except (TypeError, ValueError, NotImplementedError):
        return e


# ------------------------------------------------------------------------------ complex

def _rect(z: Any) -> tuple[Any, Any]:
    z = sp.expand_complex(z)
    return _simp(sp.re(z)), _simp(sp.im(z))


def _a_bi(a: Any, b: Any) -> str:
    if b == 0:
        return _s(a)
    bs = "" if b == 1 else "-" if b == -1 else f"({b})*" if b.is_Add else f"{b}*"
    if a == 0:
        return f"{bs}i"
    if b.could_extract_minus_sign():
        nb = -b
        nbs = "" if nb == 1 else f"({nb})*" if nb.is_Add else f"{nb}*"
        return f"{a} - {nbs}i"
    return f"{a} + {bs}i"


def _polar(z: Any) -> dict:
    a, b = _rect(z)
    r = _simp(sp.sqrt(a ** 2 + b ** 2))
    theta = _simp(sp.atan2(b, a)) if z != 0 else sp.S.Zero
    deg = _simp(theta * 180 / sp.pi)
    rs = "" if r == 1 else f"{r}*"
    th = f"({theta})" if theta.is_Add else f"{theta}"
    return {"modulus": _s(r), "modulus_decimal": _dec(r), "argument": _s(theta),
            "argument_decimal": _dec(theta), "argument_degrees": _s(deg),
            "argument_degrees_decimal": _dec(deg),
            "polar_form": f"{rs}(cos({theta}) + i*sin({theta}))",
            "exponential_form": f"{rs}exp(i*{th})" if theta != 0 else _s(r)}


def _cnum(z: Any) -> dict:
    a, b = _rect(z)
    out = {"standard_form": _a_bi(a, b), "real": _s(a), "imaginary": _s(b)}
    if not (a.is_Integer and b.is_Integer) and a.is_number and b.is_number:
        da, db = sp.N(a, 15), sp.N(b, 15)
        out["decimal"] = _a_bi(sp.S.Zero if a == 0 else da, sp.S.Zero if b == 0 else db)
    return out


def complex_number(expression: str, nth_roots: int | None, power: str | None) -> dict:
    z = _num(expression, "expression")
    if not z.is_finite:
        raise ToolError("invalid_input", "the number is not finite")
    a, b = _rect(z)
    out = {"input": _s(z), **_cnum(z), **_polar(z),
           "conjugate": _a_bi(a, -b) if b != 0 else _s(a)}
    if z != 0:
        inv = sp.expand_complex(1 / z)
        out["reciprocal"] = _cnum(inv)["standard_form"]
    if power is not None:
        p = _num(power, "power")
        zp = sp.expand_complex(_simp(z ** p))
        out["power"] = {"exponent": _s(p), **_cnum(zp), "modulus": _s(_simp(sp.Abs(zp)))}
    if nth_roots is not None:
        if z == 0:
            out["roots"] = [{"k": 0, "standard_form": "0", "polar_form": "0"}]
        else:
            r = _simp(sp.sqrt(a ** 2 + b ** 2))
            theta = _simp(sp.atan2(b, a))
            n = nth_roots
            roots = []
            for k in range(n):
                ang = _simp((theta + 2 * sp.pi * k) / n)
                w = sp.expand_complex(sp.root(r, n) * (sp.cos(ang) + sp.I * sp.sin(ang)))
                rr = _simp(sp.root(r, n))
                rrs = "" if rr == 1 else f"{rr}*"
                roots.append({"k": k, **_cnum(w),
                              "polar_form": f"{rrs}(cos({ang}) + i*sin({ang}))"})
            out["roots"] = roots
            out["roots_note"] = (f"the {n} roots w with w^{n} = z, evenly spaced around a circle "
                                 f"of radius |z|^(1/{n}), at angles (arg z + 2*pi*k)/{n}")
    return out


# --------------------------------------------------------------------- function analysis

def _real_parse(text: str) -> Any:
    return parse(text, real=True)


def _points(s: Any) -> list | None:
    if isinstance(s, sp.FiniteSet):
        return _sorted(s)
    if s is sp.S.EmptySet:
        return []
    return None


def _symmetry(f: Any, x: Any) -> str:
    g = f.subs(x, -x)
    if _simp(g - f) == 0:
        return "even"
    if _simp(g + f) == 0:
        return "odd"
    return "neither"


def _reaches(dom: Any, p: Any, side: str) -> bool:
    """Whether the domain comes right up to p from the left or the right."""
    try:
        if side == "left":
            part = dom.intersect(sp.Interval.open(-sp.oo, p))
            return part is not sp.S.EmptySet and part.sup == p
        part = dom.intersect(sp.Interval.open(p, sp.oo))
        return part is not sp.S.EmptySet and part.inf == p
    except (NotImplementedError, TypeError, AttributeError):
        return True


def function_analysis(expression: str, variable: str | None) -> dict:
    f = _real_parse(expression)
    x = pick_variable(f, variable)
    if f.free_symbols - {x}:
        raise ToolError("invalid_input", "the function may have only one variable; give the "
                        "others values first (algebra.evaluate)")
    out: dict[str, Any] = {"function": _s(f), "variable": x.name}
    undetermined: list[str] = []
    try:
        dom = sp.calculus.util.continuous_domain(f, x, sp.S.Reals)
        out["domain"] = _s(dom)
    except (NotImplementedError, ValueError, TypeError):
        dom = sp.S.Reals
        undetermined.append("domain")
    try:
        rng = sp.calculus.util.function_range(f, x, dom)
        out["range"] = _s(rng)
    except (NotImplementedError, ValueError, TypeError):
        undetermined.append("range")
    try:
        zeros = _points(sp.solveset(f, x, dom))
        if zeros is None:
            out["x_intercepts"] = _s(sp.solveset(f, x, dom))
        else:
            out["x_intercepts"] = [_s(z) for z in zeros]
            out["x_intercepts_decimal"] = [_dec(z) for z in zeros]
    except (NotImplementedError, ValueError, TypeError):
        undetermined.append("x_intercepts")
    if dom.contains(0) is sp.true:
        y0 = _simp(f.subs(x, 0))
        out["y_intercept"] = _s(y0)
    else:
        out["y_intercept"] = None
    # vertical asymptotes and holes: finite boundary points of the domain, and singularities
    cands: set = set()
    try:
        b = dom.boundary
        if isinstance(b, sp.FiniteSet):
            cands |= {p for p in b if p.is_finite}
    except (NotImplementedError, TypeError, AttributeError):
        pass
    try:
        sing = sp.singularities(f, x, sp.S.Reals)
        if isinstance(sing, sp.FiniteSet):
            cands |= set(sing)
    except (NotImplementedError, ValueError, TypeError):
        pass
    vert, holes, families = [], [], []
    # repeating gaps in the domain, such as tan x at pi/2 + n*pi
    if isinstance(dom, sp.Complement) and dom.args[0] == sp.S.Reals:
        gaps = dom.args[1]
        for part in (gaps.args if isinstance(gaps, sp.Union) else (gaps,)):
            if isinstance(part, sp.ImageSet):
                lam = part.lamda
                n = lam.variables[0]
                p0 = lam.expr.subs(n, 0)
                try:
                    lims = (sp.limit(f, x, p0, "-"), sp.limit(f, x, p0, "+"))
                except (NotImplementedError, ValueError, TypeError):
                    continue
                if any(v in (sp.oo, -sp.oo) for v in lims):
                    k = sp.Symbol("n", integer=True)
                    families.append(f"x = {lam.expr.subs(n, k)} for every integer n")
    for p in _sorted(cands):
        left, right = _reaches(dom, p, "left"), _reaches(dom, p, "right")
        try:
            lo = sp.limit(f, x, p, "-") if left else None
            hi = sp.limit(f, x, p, "+") if right else None
        except (NotImplementedError, ValueError, TypeError):
            continue
        infinite = [v for v in (lo, hi) if v in (sp.oo, -sp.oo)]
        if infinite:
            vert.append({"x": _s(p), "left_limit": None if lo is None else _s(lo),
                         "right_limit": None if hi is None else _s(hi)})
        elif lo is not None and lo == hi and lo.is_finite and dom.contains(p) is not sp.true:
            # a real limit from both sides at a point the function skips
            if lo.is_real:
                holes.append({"x": _s(p), "y": _s(lo)})
    out["vertical_asymptotes"] = [f"x = {v['x']}" for v in vert] + families
    out["vertical_asymptote_limits"] = vert
    out["holes"] = holes
    horiz, slant = [], []
    for inf in (sp.oo, -sp.oo):
        try:
            unbounded = (dom.sup == sp.oo) if inf == sp.oo else (dom.inf == -sp.oo)
        except (AttributeError, TypeError, NotImplementedError):
            unbounded = True
        if not unbounded:
            continue
        try:
            lim = sp.limit(f, x, inf)
        except (NotImplementedError, ValueError, TypeError):
            undetermined.append(f"asymptote as x -> {inf}")
            continue
        key = f"limit_as_x_to_{'plus' if inf == sp.oo else 'minus'}_infinity"
        if isinstance(lim, sp.AccumBounds):
            out[key] = f"none: oscillates between {lim.min} and {lim.max}"
            continue
        out[key] = _s(lim)
        if lim.is_finite and lim.is_real:
            line = f"y = {lim}"
            if line not in horiz:
                horiz.append(line)
            continue
        try:
            m = sp.limit(f / x, x, inf)
            if m.is_finite and m != 0:
                c = sp.limit(f - m * x, x, inf)
                if c.is_finite:
                    line = f"y = {_simp(m * x + c)}"
                    if line not in slant:
                        slant.append(line)
        except (NotImplementedError, ValueError, TypeError):
            pass
    out["horizontal_asymptotes"] = horiz
    out["slant_asymptotes"] = slant
    out["symmetry"] = _symmetry(f, x)
    try:
        per = sp.periodicity(f, x)
        out["period"] = _s(per) if per is not None else None
    except (NotImplementedError, ValueError, TypeError):
        out["period"] = None
    if undetermined:
        out["undetermined"] = undetermined
    return out


# -------------------------------------------------------------------- function operations

def _inverse(f: Any, x: Any) -> dict:
    y = sp.Dummy("y", real=True)
    try:
        sols = sp.solve(sp.Eq(f, y), x)
    except (NotImplementedError, ValueError, TypeError):
        sols = []
    branches = []
    for s in sols:
        s = _simp(s.subs(y, x))
        if s.has(sp.I):
            continue
        branches.append(s)
    if not branches:
        return {"inverse": None, "note": "no inverse in closed form was found"}
    if len(branches) == 1:
        g = branches[0]
        check = _simp(f.subs(x, g) - x) == 0
        return {"inverse": _s(g), "latex": sp.latex(g), "one_to_one": True,
                "check": "f(inverse(x)) = x" if check else "could not confirm f(inverse(x)) = x"}
    return {"inverse": None, "branches": [_s(b) for b in branches], "one_to_one": False,
            "note": "f is not one-to-one, so it has no single inverse; each branch is the "
                    "inverse on a part of the domain where f is one-to-one (restrict the "
                    "domain to pick one)"}


def function_operations(f: str, g: str | None, operation: str, at: str | None,
                        variable: str | None) -> dict:
    F = _real_parse(f)
    G = _real_parse(g) if g is not None else None
    x = pick_variable(F + (G if G is not None else 0), variable)
    if operation in ("compose", "combine") and G is None:
        raise ToolError("invalid_input", f"{operation} needs a second function g")
    out: dict[str, Any] = {"f": _s(F), "variable": x.name}
    if G is not None:
        out["g"] = _s(G)
    res: dict[str, Any] = {}
    if operation in ("all", "inverse"):
        inv = _inverse(F, x)
        out["inverse_of_f"] = inv
        if inv.get("inverse"):
            res["inverse_of_f"] = parse(inv["inverse"], real=True).subs(
                {s: x for s in parse(inv["inverse"], real=True).free_symbols if s.name == x.name})
    if operation in ("all", "compose") and G is not None:
        res["f(g(x))"] = _simp(F.subs(x, G))
        res["g(f(x))"] = _simp(G.subs(x, F))
        res["f(f(x))"] = _simp(F.subs(x, F))
    if operation in ("all", "difference_quotient"):
        h = sp.Symbol("h", real=True)
        dq = sp.factor(sp.cancel(sp.expand(F.subs(x, x + h) - F) / h))
        out["difference_quotient"] = {"formula": "(f(x + h) - f(x))/h", "result": _s(dq),
                                      "latex": sp.latex(dq),
                                      "as_h_to_0": _s(_simp(dq.subs(h, 0))) if dq.subs(h, 0)
                                      .is_finite is not False else None}
    if operation in ("all", "combine") and G is not None:
        res["f + g"] = _simp(F + G)
        res["f - g"] = _simp(F - G)
        res["f * g"] = sp.expand(F * G)
        res["f / g"] = _simp(sp.cancel(F / G))
    for k, v in res.items():
        if k != "inverse_of_f":
            out[k] = _s(v)
    if at is not None:
        a = parse(at)
        vals = {}
        for k, v in res.items():
            val = _simp(v.subs(x, a))
            vals[k] = {"value": _s(val), "decimal": _dec(val)}
        vals["f"] = {"value": _s(_simp(F.subs(x, a))), "decimal": _dec(_simp(F.subs(x, a)))}
        if G is not None:
            vals["g"] = {"value": _s(_simp(G.subs(x, a))), "decimal": _dec(_simp(G.subs(x, a)))}
        out["at"] = _s(a)
        out["values"] = vals
    return out


# ------------------------------------------------------------------------- binomial terms

_POW = re.compile(r"^\s*\((?P<base>.*)\)\s*(?:\^|\*\*)\s*\(?\s*(?P<n>\d+)\s*\)?\s*$", re.S)


def _split_binomial(text: str) -> tuple[str, str] | None:
    """Split 'a + b' or 'a - b' at its one top-level + or -, keeping the order written."""
    depth, cuts = 0, []
    t = text.strip()
    for i, ch in enumerate(t):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch in "+-" and depth == 0 and i > 0:
            prev = t[:i].rstrip()
            if prev and prev[-1] not in "*/^(+-" and not re.search(r"\d[eE]$", prev):
                cuts.append(i)
    if len(cuts) != 1:
        return None
    i = cuts[0]
    first, second = t[:i].strip(), t[i:].strip()
    if second.startswith("+"):
        second = second[1:].strip()
    return first, second


def binomial_expansion(expression: str, variable: str | None, power: int | None,
                       term: int | None) -> dict:
    m = _POW.match(expression)
    parts = _split_binomial(m.group("base")) if m else None
    if not m or not parts:
        e = parse(expression)
        if not (e.is_Pow and e.exp.is_Integer and e.base.is_Add and len(e.base.args) == 2):
            raise ToolError("invalid_input", "give a binomial raised to a whole-number power, "
                            "like (2x - 1)^7 or (x + 1/x)^6")
        a, b = e.base.args
        n = int(e.exp)
    else:
        a, b = parse(parts[0]), parse(parts[1])
        n = int(m.group("n"))
    if n > 2000:
        raise ToolError("out_of_range", "the power may be at most 2000")
    if n < 0:
        raise ToolError("invalid_input", "the power must be a whole number 0 or more")
    base = a + b
    written = f"{a} - {-b}" if b.could_extract_minus_sign() else f"{a} + {b}"
    out: dict[str, Any] = {"expression": f"({written})^{n}", "first": _s(a), "second": _s(b),
                           "n": n, "number_of_terms": n + 1,
                           "general_term": f"T(r+1) = binomial({n}, r)*({a})^({n} - r)*({b})^r",
                           "coefficients_binomial": [_s(sp.binomial(n, k)) for k in range(n + 1)]
                           if n <= 20 else None}

    def t(k: int) -> Any:
        return sp.expand(sp.binomial(n, k) * a ** (n - k) * b ** k)

    syms = sorted(base.free_symbols, key=lambda s: s.name)
    x = None
    if variable or len(syms) == 1:
        x = pick_variable(base, variable)
    if n <= 40:
        ex = sp.expand(base ** n)
        out["expansion"] = _s(ex)
        out["latex"] = sp.latex(ex)
    else:
        out["expansion"] = None
        out["note"] = "the full expansion is left out above power 40; ask for a term or power"
    out["sum_of_coefficients"] = _s(_simp(base.subs({s: 1 for s in syms})) ** n) if syms \
        else _s(base ** n)
    mids = [n // 2] if n % 2 == 0 else [n // 2, n // 2 + 1]
    out["middle_terms"] = [{"term": k + 1, "value": _s(t(k))} for k in mids]
    if term is not None:
        if not 1 <= term <= n + 1:
            raise ToolError("out_of_range", f"there are {n + 1} terms; term must be 1 to {n + 1}")
        v = t(term - 1)
        out["term"] = {"term": term, "r": term - 1, "value": _s(v), "latex": sp.latex(v),
                       "binomial_coefficient": _s(sp.binomial(n, term - 1))}
        if x is not None:
            c, d = v.as_coeff_exponent(x)
            out["term"]["coefficient"] = _s(c)
            out["term"]["power_of_" + x.name] = _s(d)
    if power is not None:
        if x is None:
            raise ToolError("invalid_input", "the expression has several variables ("
                            + ", ".join(s.name for s in syms) + "); say which one the power "
                            "is of with 'variable'")
        hits, total = [], sp.S.Zero
        for k in range(n + 1):
            v = t(k)
            for part in sp.Add.make_args(v):
                c, d = part.as_independent(x, as_Add=False)
                d_exp = sp.degree(d, x) if d.is_polynomial(x) and d != 1 else None
                if d == 1:
                    d_exp = 0
                if d_exp is None:
                    d_exp = d.as_base_exp()[1] if d.as_base_exp()[0] == x else None
                if d_exp is not None and sp.simplify(d_exp - power) == 0:
                    hits.append(k + 1)
                    total += c
        out["coefficient_of_power"] = {
            "power": f"{x.name}^{power}" if power else "constant term",
            "coefficient": _s(_simp(total)), "terms": sorted(set(hits)),
            "found": bool(hits),
        }
        if not hits:
            out["coefficient_of_power"]["note"] = f"no term has {x.name}^{power}, so its " \
                                                  "coefficient is 0"
    return out


# -------------------------------------------------------------------------- conic sections

def _conic_vars(e: Any, variables: list[str] | None) -> tuple[Any, Any]:
    syms = sorted(e.free_symbols, key=lambda s: s.name)
    if variables:
        if len(variables) != 2:
            raise ToolError("invalid_input", "give two variables, like ['x', 'y']")
        by = {s.name: s for s in syms}
        return (by.get(variables[0]) or sp.Symbol(variables[0]),
                by.get(variables[1]) or sp.Symbol(variables[1]))
    names = [s.name for s in syms]
    if set(names) == {"x", "y"}:
        by = {s.name: s for s in syms}
        return by["x"], by["y"]
    if len(syms) == 2:
        return syms[0], syms[1]
    if len(syms) == 1:
        other = "y" if syms[0].name == "x" else "x"
        return (syms[0], sp.Symbol(other)) if syms[0].name == "x" else (sp.Symbol(other), syms[0])
    raise ToolError("invalid_input", "a conic is an equation in two variables, like "
                    "x^2 + y^2 - 4x + 6y = 3")


def _shift(name: str, h: Any) -> str:
    """'x - 2', 'x + 3' or 'x' for x - h."""
    h = _simp(h)
    if h == 0:
        return name
    if h.could_extract_minus_sign():
        return f"{name} + {-h}"
    return f"{name} - {h}"


def _sq(name: str, h: Any) -> str:
    t = _shift(name, h)
    return f"{t}^2" if t == name else f"({t})^2"


def _over(t: str, d: Any) -> str:
    return t if d == 1 else f"{t}/{d}" if d.is_Atom else f"{t}/({d})"


def _line(expr: Any, x: Any, y: Any) -> str:
    """A linear expression = 0, written as y = ... or x = ..."""
    expr = sp.expand(expr)
    if expr.coeff(y) != 0:
        return f"{y.name} = {_simp(sp.solve(expr, y)[0])}"
    return f"{x.name} = {_simp(sp.solve(expr, x)[0])}"


def _coef(c: Any) -> str:
    return "" if c == 1 else "-" if c == -1 else f"({c})*" if c.is_Add else f"{c}*"


def _pt(p: tuple) -> list[str]:
    return [_s(_simp(sp.radsimp(c))) for c in p]


def _ptdec(p: tuple) -> list[str | None]:
    return [_dec(c) for c in p]


def conic_section(equation: str, variables: list[str] | None) -> dict:
    e = parse_equation(equation)
    pair = {"xy": ("x", "y"), "yx": ("x", "y")}
    by = {s.name: s for s in e.free_symbols}
    for joined, (u, v) in pair.items():
        if joined in by:
            e = e.subs(by[joined], by.get(u, sp.Symbol(u)) * by.get(v, sp.Symbol(v)))
    e = sp.expand(e)
    x, y = _conic_vars(e, variables)
    if e.free_symbols - {x, y}:
        raise ToolError("invalid_input", "the coefficients must be numbers; give the other "
                        "letters values first")
    try:
        p = sp.Poly(e, x, y)
    except sp.PolynomialError:
        raise ToolError("invalid_input", "a conic is a polynomial equation of degree 2 in x "
                        "and y") from None
    if p.total_degree() != 2:
        raise ToolError("invalid_input", f"a conic has degree 2; this equation has degree "
                        f"{p.total_degree()}")
    c = p.coeff_monomial
    A, B, C = c(x ** 2), c(x * y), c(y ** 2)
    D, E, F = c(x), c(y), c(1)
    if any(not v.is_real for v in (A, B, C, D, E, F)):
        raise ToolError("invalid_input", "the coefficients must be real numbers")
    disc = _simp(B ** 2 - 4 * A * C)
    M3 = sp.Matrix([[A, B / 2, D / 2], [B / 2, C, E / 2], [D / 2, E / 2, F]])
    delta = _simp(M3.det())
    out: dict[str, Any] = {
        "equation": f"{e} = 0", "variables": [x.name, y.name],
        "coefficients": {"A": _s(A), "B": _s(B), "C": _s(C), "D": _s(D), "E": _s(E),
                         "F": _s(F)},
        "general_form": "A x^2 + B xy + C y^2 + D x + E y + F = 0",
        "discriminant": _s(disc), "determinant": _s(delta),
    }
    # rotate so the xy term vanishes: x = c X - s Y, y = s X + c Y
    if B == 0:
        cs, sn = sp.S.One, sp.S.Zero
        out["rotation"] = None
    else:
        theta = sp.atan2(B, A - C) / 2
        cs, sn = _simp(sp.cos(theta)), _simp(sp.sin(theta))
        out["rotation"] = {"angle": _s(_simp(theta)), "angle_degrees": _s(_simp(theta * 180 / sp.pi)),
                           "angle_degrees_decimal": _dec(theta * 180 / sp.pi),
                           "formula": "tan(2 theta) = B/(A - C); X = x cos(theta) + y sin(theta), "
                                      "Y = -x sin(theta) + y cos(theta)"}
    X, Y = sp.Symbol("X"), sp.Symbol("Y")
    er = sp.expand(e.subs({x: cs * X - sn * Y, y: sn * X + cs * Y}, simultaneous=True))
    pr = sp.Poly(er, X, Y)
    a2, c2 = _simp(pr.coeff_monomial(X ** 2)), _simp(pr.coeff_monomial(Y ** 2))
    d1, e1 = _simp(pr.coeff_monomial(X)), _simp(pr.coeff_monomial(Y))
    f0 = _simp(pr.coeff_monomial(1))

    def back(px: Any, py: Any) -> tuple:
        return (_simp(cs * px - sn * py), _simp(sn * px + cs * py))

    def line_back(lhs_x: Any = None, lhs_y: Any = None) -> str:
        # a line X = k or Y = k in rotated coordinates, written in x and y
        Xs = cs * x + sn * y
        Ys = -sn * x + cs * y
        return _line((Xs - lhs_x) if lhs_x is not None else (Ys - lhs_y), x, y)

    if delta == 0:
        out["type"] = "degenerate"
        fac = sp.factor(e, extension=None)
        try:
            fac = sp.factor(e, extension=[sp.sqrt(abs(disc))] if disc != 0 and
                            sp.sqrt(abs(disc)).is_irrational else None)
        except (NotImplementedError, ValueError, TypeError):
            pass
        out["factored"] = _s(fac)
        if disc < 0:
            out["description"] = "a single point (a degenerate ellipse)"
            try:
                pt = sp.solve([sp.diff(e, x), sp.diff(e, y)], [x, y], dict=True)
                if pt:
                    out["point"] = [_s(pt[0][x]), _s(pt[0][y])]
            except (NotImplementedError, ValueError, TypeError):
                pass
        elif disc > 0:
            out["description"] = "two intersecting lines (a degenerate hyperbola)"
        else:
            out["description"] = "two parallel lines, one line, or no real points (a " \
                                 "degenerate parabola)"
        return out

    if disc < 0:
        h, k = -d1 / (2 * a2), -e1 / (2 * c2)
        R = _simp(a2 * h ** 2 + c2 * k ** 2 - f0)
        if (R / a2).is_positive is not True:
            out["type"] = "imaginary ellipse"
            out["description"] = "no real points: the equation has no real solutions"
            return out
        p2, q2 = _simp(R / a2), _simp(R / c2)   # (X-h)^2/p2 + (Y-k)^2/q2 = 1
        center = back(h, k)
        out["center"] = _pt(center)
        out["center_decimal"] = _ptdec(center)
        if p2 == q2 and B == 0:
            out["type"] = "circle"
            rad = _simp(sp.sqrt(p2))
            out["radius"] = _s(rad)
            out["radius_decimal"] = _dec(rad)
            out["standard_form"] = (f"{_sq(x.name, center[0])} + {_sq(y.name, center[1])} "
                                    f"= {p2}")
            out["area"] = _s(_simp(sp.pi * p2))
            out["circumference"] = _s(_simp(2 * sp.pi * rad))
            out["eccentricity"] = "0"
            return out
        out["type"] = "circle" if p2 == q2 else "ellipse"
        along_x = (p2 >= q2) is sp.true or bool(p2 >= q2)
        big, small = (p2, q2) if along_x else (q2, p2)
        a_, b_ = _simp(sp.sqrt(big)), _simp(sp.sqrt(small))
        cf = _simp(sp.sqrt(big - small))
        out["semi_major_axis"] = _s(a_)
        out["semi_minor_axis"] = _s(b_)
        out["semi_axes_decimal"] = [_dec(a_), _dec(b_)]
        out["eccentricity"] = _s(_simp(cf / a_))
        out["eccentricity_decimal"] = _dec(cf / a_)
        out["focal_distance"] = _s(cf)
        if along_x:
            foci = [back(h - cf, k), back(h + cf, k)]
            verts = [back(h - a_, k), back(h + a_, k)]
            co = [back(h, k - b_), back(h, k + b_)]
        else:
            foci = [back(h, k - cf), back(h, k + cf)]
            verts = [back(h, k - a_), back(h, k + a_)]
            co = [back(h - b_, k), back(h + b_, k)]
        out["foci"] = [_pt(f) for f in foci]
        out["vertices"] = [_pt(v) for v in verts]
        out["co_vertices"] = [_pt(v) for v in co]
        out["area"] = _s(_simp(sp.pi * a_ * b_))
        if B == 0:
            out["standard_form"] = (f"{_over(_sq(x.name, center[0]), p2)} + "
                                    f"{_over(_sq(y.name, center[1]), q2)} = 1")
            out["major_axis"] = "horizontal" if along_x else "vertical"
        else:
            out["standard_form_rotated"] = (f"{_over(_sq('X', h), p2)} + "
                                            f"{_over(_sq('Y', k), q2)} = 1")
        return out

    if disc > 0:
        h, k = -d1 / (2 * a2), -e1 / (2 * c2)
        R = _simp(a2 * h ** 2 + c2 * k ** 2 - f0)
        p2, q2 = _simp(R / a2), _simp(R / c2)   # (X-h)^2/p2 + (Y-k)^2/q2 = 1, signs differ
        out["type"] = "hyperbola"
        center = back(h, k)
        out["center"] = _pt(center)
        out["center_decimal"] = _ptdec(center)
        opens_x = bool(p2 > 0)
        A2, B2 = (p2, -q2) if opens_x else (q2, -p2)
        a_, b_ = _simp(sp.sqrt(A2)), _simp(sp.sqrt(B2))
        cf = _simp(sp.sqrt(A2 + B2))
        out["a"] = _s(a_)
        out["b"] = _s(b_)
        out["eccentricity"] = _s(_simp(cf / a_))
        out["eccentricity_decimal"] = _dec(cf / a_)
        out["focal_distance"] = _s(cf)
        if opens_x:
            foci = [back(h - cf, k), back(h + cf, k)]
            verts = [back(h - a_, k), back(h + a_, k)]
            slopes = (b_ / a_, -b_ / a_)
        else:
            foci = [back(h, k - cf), back(h, k + cf)]
            verts = [back(h, k - a_), back(h, k + a_)]
            slopes = (a_ / b_, -a_ / b_)
        out["foci"] = [_pt(f) for f in foci]
        out["vertices"] = [_pt(v) for v in verts]
        asym = []
        for m in slopes:
            # Y - k = m (X - h) in rotated coordinates
            Xs, Ys = cs * x + sn * y, -sn * x + cs * y
            asym.append(_line(Ys - k - m * (Xs - h), x, y))
        out["asymptotes"] = asym
        if B == 0:
            tx = _sq(x.name, center[0])
            ty = _sq(y.name, center[1])
            first, second = (tx, ty) if opens_x else (ty, tx)
            out["standard_form"] = f"{_over(first, A2)} - {_over(second, B2)} = 1"
            out["opens"] = "left and right" if opens_x else "up and down"
        else:
            tX, tY = _sq("X", h), _sq("Y", k)
            first, second = (tX, tY) if opens_x else (tY, tX)
            out["standard_form_rotated"] = f"{_over(first, A2)} - {_over(second, B2)} = 1"
        return out

    # parabola: one of a2, c2 is zero
    out["type"] = "parabola"
    if c2 == 0:
        # a2 X^2 + d1 X + e1 Y + f0 = 0  ->  (X - h)^2 = 4p (Y - k)
        h = -d1 / (2 * a2)
        k = _simp(-(a2 * h ** 2 + d1 * h + f0) / e1)
        p4 = _simp(-e1 / a2)
        pf = p4 / 4
        vertex, focus = back(h, k), back(h, k + pf)
        out["vertex"] = _pt(vertex)
        out["focus"] = _pt(focus)
        out["directrix"] = line_back(lhs_y=_simp(k - pf))
        out["axis_of_symmetry"] = line_back(lhs_x=_simp(h))
        out["opens"] = ("up" if pf > 0 else "down") if B == 0 else None
        if B == 0:
            out["standard_form"] = f"{_sq(x.name, h)} = {_coef(p4)}({_shift(y.name, k)})"
    else:
        h = -e1 / (2 * c2)
        k = _simp(-(c2 * h ** 2 + e1 * h + f0) / d1)    # here h is the Y of the vertex
        p4 = _simp(-d1 / c2)
        pf = p4 / 4
        vertex, focus = back(k, h), back(k + pf, h)
        out["vertex"] = _pt(vertex)
        out["focus"] = _pt(focus)
        out["directrix"] = line_back(lhs_x=_simp(k - pf))
        out["axis_of_symmetry"] = line_back(lhs_y=_simp(h))
        out["opens"] = ("right" if pf > 0 else "left") if B == 0 else None
        if B == 0:
            out["standard_form"] = f"{_sq(y.name, h)} = {_coef(p4)}({_shift(x.name, k)})"
    out["focal_length"] = _s(_simp(abs(pf)))
    out["latus_rectum"] = _s(_simp(abs(p4)))
    out["eccentricity"] = "1"
    return out


# ---------------------------------------------------------------------- polynomial facts

def _sign_changes(coeffs: list) -> int:
    signs = [1 if c > 0 else -1 for c in coeffs if c != 0]
    return sum(1 for a, b in zip(signs, signs[1:], strict=False) if a != b)


def _descartes(v: int) -> list[int]:
    return list(range(v, -1, -2))


def _divisors(n: int) -> list[int]:
    n = abs(n)
    small = [d for d in range(1, math.isqrt(n) + 1) if n % d == 0]
    return sorted(set(small + [n // d for d in small]))


def polynomial_analysis(expression: str, variable: str | None) -> dict:
    e = sp.expand(parse_equation(expression))
    x = pick_variable(e, variable)
    if e.free_symbols - {x}:
        raise ToolError("invalid_input", "the coefficients must be numbers")
    try:
        p = sp.Poly(e, x)
    except sp.PolynomialError:
        raise ToolError("invalid_input", "this is not a polynomial in " + x.name) from None
    n = p.degree()
    if n < 1:
        raise ToolError("invalid_input", "give a polynomial of degree 1 or more")
    coeffs = p.all_coeffs()
    lead = coeffs[0]
    real = all(c.is_real for c in coeffs)
    out: dict[str, Any] = {"polynomial": _s(p.as_expr()), "variable": x.name, "degree": n,
                           "leading_coefficient": _s(lead), "constant_term": _s(coeffs[-1]),
                           "coefficients": [_s(c) for c in coeffs]}
    # zero roots
    zero_mult = 0
    for c in reversed(coeffs):
        if c != 0:
            break
        zero_mult += 1
    if real:
        neg = [c * (-1) ** (n - i) for i, c in enumerate(coeffs)]
        vp, vn = _sign_changes(coeffs), _sign_changes(neg)
        out["descartes_rule_of_signs"] = {
            "sign_changes_f(x)": vp, "sign_changes_f(-x)": vn,
            "possible_positive_real_roots": _descartes(vp),
            "possible_negative_real_roots": _descartes(vn),
            "zero_roots": zero_mult,
            "note": "counts with multiplicity; each possible count drops by 2 because complex "
                    "roots come in conjugate pairs",
        }
    # rational root theorem
    if all(c.is_rational for c in coeffs):
        den = sp.ilcm(*[sp.fraction(c)[1] for c in coeffs])
        ints = [int(c * den) for c in coeffs]
        core = ints[:len(ints) - zero_mult]
        a0, an = core[-1], core[0]
        rr: dict[str, Any] = {"leading_integer_coefficient": an, "constant_integer_term": a0}
        if abs(a0) <= 10 ** 12 and abs(an) <= 10 ** 12:
            ps, qs = _divisors(a0), _divisors(an)
            cands = sorted({sp.Rational(s * pp, qq) for pp in ps for qq in qs for s in (1, -1)})
            rr["candidates_count"] = len(cands)
            rr["candidates"] = [_s(c) for c in cands[:400]]
            if len(cands) > 400:
                rr["candidates_note"] = "only the first 400 are listed"
            actual = [c for c in cands if p.eval(c) == 0]
            if zero_mult:
                actual = [sp.S.Zero] + actual
            rr["rational_roots"] = [_s(c) for c in sorted(actual)]
            rr["rule"] = "every rational root p/q has p dividing the constant term and q " \
                         "dividing the leading coefficient"
        else:
            rr["note"] = "coefficients too large to list the candidates"
        out["rational_root_theorem"] = rr
    # Vieta
    vieta = {}
    for k in range(1, n + 1):
        vieta[f"e{k}"] = _s(_simp((-1) ** k * coeffs[k] / lead))
    out["vieta"] = {"sum_of_roots": vieta["e1"],
                    "sum_of_pairwise_products": vieta.get("e2"),
                    "product_of_roots": vieta[f"e{n}"],
                    "elementary_symmetric": vieta,
                    "rule": "e_k = (-1)^k a_(n-k)/a_n; roots counted with multiplicity"}
    try:
        out["discriminant"] = _s(sp.discriminant(p))
    except (NotImplementedError, ValueError, TypeError):
        pass
    if real:
        try:
            rroots = sp.real_roots(p)
            out["real_roots_count"] = len(rroots)
            out["distinct_real_roots"] = len(set(rroots))
            out["nonreal_roots_count"] = n - len(rroots)
        except (NotImplementedError, ValueError, TypeError, sp.PolynomialError):
            pass
        bound = 1 + max(abs(c / lead) for c in coeffs[1:]) if n >= 1 else 0
        out["cauchy_root_bound"] = _s(bound)
        out["cauchy_note"] = "every root, real or complex, has |root| < this bound"
        pos = lead > 0
        right = "+oo" if pos else "-oo"
        left = right if n % 2 == 0 else ("-oo" if pos else "+oo")
        out["end_behavior"] = {"as_x_to_plus_infinity": right, "as_x_to_minus_infinity": left}
    return out


def _min_poly(r: Any, x: Any) -> Any:
    return sp.Poly(sp.minimal_polynomial(r, x), x)


def polynomial_from_roots(roots: list[str], leading: str | None, through: list[str] | None,
                          coefficients: str, variable: str) -> dict:
    x = sp.Symbol(variable)
    rs = [_num(r, "root") for r in roots]
    added: list[str] = []
    if coefficients == "real":
        cnt = Counter(rs)
        for r in list(cnt):
            if _simp(sp.im(r)) != 0:
                cj = _simp(sp.conjugate(r))
                need = cnt[r] - cnt.get(cj, 0)
                for _ in range(max(0, need)):
                    rs.append(cj)
                    added.append(_s(cj))
                cnt = Counter(rs)
    if coefficients in ("rational", "integer"):
        groups: dict[Any, int] = {}
        for r, k in Counter(rs).items():
            try:
                mp = _min_poly(r, x)
            except (NotImplementedError, ValueError, TypeError):
                raise ToolError("invalid_input", f"{r} is not an algebraic number with a "
                                "known minimal polynomial") from None
            key = mp.as_expr()
            groups[key] = max(groups.get(key, 0), k)
        P = sp.Integer(1)
        for mp, k in groups.items():
            P *= mp ** k
        P = sp.expand(P)
        if coefficients == "rational":
            P = sp.expand(P / sp.Poly(P, x).LC())
        all_roots = []
        for mp, k in groups.items():
            for rt in sp.roots(sp.Poly(mp, x), multiple=True) or []:
                all_roots += [rt] * k
        given = {_s(r) for r in rs}
        added += [_s(r) for r in all_roots if _s(r) not in given]
    else:
        P = sp.Integer(1)
        for r in rs:
            P *= (x - r)
        P = sp.expand(P)
    scale = sp.Integer(1)
    if through is not None:
        if len(through) != 2:
            raise ToolError("invalid_input", "through is one point [x, y]")
        x0, y0 = _num(through[0], "point"), _num(through[1], "point")
        v = P.subs(x, x0)
        if v == 0:
            raise ToolError("invalid_input", "the point's x is a root, so it cannot fix the "
                            "leading coefficient")
        scale = _simp(y0 / v)
    elif leading is not None:
        lead0 = sp.Poly(P, x).LC()
        scale = _simp(_num(leading, "leading coefficient") / lead0)
    P = sp.expand(scale * P)
    poly = sp.Poly(P, x)
    out: dict[str, Any] = {"polynomial": _s(P), "latex": sp.latex(P),
                           "factored": _s(sp.factor(P, extension=None) if all(
                               c.is_rational for c in poly.all_coeffs()) else
                               scale * sp.Mul(*[(x - r) for r in rs])),
                           "degree": poly.degree(), "leading_coefficient": _s(poly.LC()),
                           "coefficients": [_s(c) for c in poly.all_coeffs()],
                           "roots_given": [_s(r) for r in rs if _s(r) not in added]}
    if added:
        out["roots_added"] = added
        out["note"] = {"real": "complex roots of a polynomial with real coefficients come in "
                               "conjugate pairs, so their conjugates were added",
                       "rational": "a polynomial with rational coefficients that has an "
                                   "irrational or complex root also has its conjugates",
                       "integer": "a polynomial with rational coefficients that has an "
                                  "irrational or complex root also has its conjugates"
                       }.get(coefficients)
    out["check"] = all(_simp(P.subs(x, r)) == 0 for r in rs)
    return out


# ---------------------------------------------------------------------- vector spaces

def _mstr(m: Any) -> list[list[str]]:
    return [[_s(_simp(v)) for v in m.row(i)] for i in range(m.rows)]


def _vstr(v: Any) -> list[str]:
    return [_s(_simp(c)) for c in v]


def _combo(coeffs: list, name: str = "v") -> str:
    """c1*v1 + c2*v2 ..., with signs and ones tidied."""
    parts = []
    for i, c in enumerate(coeffs):
        c = sp.sympify(c)
        if c == 0:
            continue
        neg = c.could_extract_minus_sign()
        mag = -c if neg else c
        term = f"{name}{i + 1}" if mag == 1 else (f"({mag})*{name}{i + 1}" if mag.is_Add
                                                    else f"{mag}*{name}{i + 1}")
        parts.append(("- " if neg else "+ ") + term)
    if not parts:
        return "0"
    text = " ".join(parts)
    return text[2:] if text.startswith("+ ") else "-" + text[2:]


def _vectors(vs: list[list[str]] | None, what: str) -> list:
    if not vs:
        raise ToolError("invalid_input", f"{what} needs vectors: a list like "
                        "[[1, 0, 1], [0, 1, 1]]")
    if len({len(v) for v in vs}) != 1 or not vs[0]:
        raise ToolError("invalid_input", "the vectors must all have the same number of entries")
    return [sp.Matrix([parse(str(c)) for c in v]) for v in vs]


def vector_space(operation: str, matrix: list[list[str]] | None, vectors: list[list[str]] | None,
                 b: list | None) -> dict:
    if operation in ("independence", "gram_schmidt", "span", "orthogonal_complement"):
        vs = _vectors(vectors if vectors is not None else (
            [list(r) for r in matrix] if matrix else None), operation)
        A = sp.Matrix.hstack(*vs)
        rank = A.rank()
        if operation == "independence":
            out = {"vectors": len(vs), "dimension": A.rows, "rank": rank,
                   "independent": rank == len(vs), "span_dimension": rank}
            if rank < len(vs):
                rel = A.nullspace()[0]
                den = sp.ilcm(*[sp.fraction(sp.nsimplify(c))[1] for c in rel]) if all(
                    c.is_rational for c in rel) else 1
                rel = [_simp(c * den) for c in rel]
                out["dependency"] = _combo(rel) + " = 0"
                out["dependency_coefficients"] = [_s(c) for c in rel]
            basis = A.columnspace()
            out["basis_of_span"] = [_vstr(v) for v in basis]
            if rank == len(vs) == A.rows:
                out["note"] = "the vectors are a basis of the whole space"
            return out
        if operation == "orthogonal_complement":
            ns = A.T.nullspace()
            return {"vectors": len(vs), "complement_dimension": len(ns),
                    "orthogonal_complement_basis": [_vstr(v) for v in ns]}
        if operation == "span":
            if b is None:
                raise ToolError("invalid_input", "span needs b, the vector to test")
            bv = sp.Matrix([parse(str(c)) for c in b])
            if bv.rows != A.rows:
                raise ToolError("invalid_input", "b must have as many entries as each vector")
            cs = sp.symbols(f"c1:{len(vs) + 1}")
            sol = sp.solve(list(A * sp.Matrix(cs) - bv), cs, dict=True)
            if not sol:
                return {"in_span": False, "note": "b is not a combination of the vectors"}
            s = sol[0]
            coeffs = [_s(_simp(s.get(c, sp.S.Zero).subs({cc: 0 for cc in cs}))) for c in cs]
            return {"in_span": True, "coefficients": coeffs,
                    "combination": _combo(coeffs) + " = b",
                    "unique": len(s) == len(cs)}
        # gram_schmidt
        if rank < len(vs):
            raise ToolError("invalid_input", "the vectors are linearly dependent; Gram-Schmidt "
                            "needs independent vectors (check with operation independence)")
        orth = sp.GramSchmidt(vs, orthonormal=False)
        unit = [v / sp.sqrt(v.dot(v)) for v in orth]
        return {"orthogonal": [_vstr(v) for v in orth],
                "orthonormal": [_vstr(v.applyfunc(sp.radsimp)) for v in unit],
                "orthonormal_decimal": [[_dec(c) for c in v] for v in unit],
                "method": "classical Gram-Schmidt: u_k = v_k minus its projections onto "
                          "u_1 ... u_(k-1)"}
    if not matrix:
        raise ToolError("invalid_input", f"{operation} needs a matrix")
    m = _matrix([[str(v) for v in r] for r in matrix])
    if operation == "null_space":
        ns = m.nullspace()
        return {"rows": m.rows, "columns": m.cols, "rank": m.rank(), "nullity": len(ns),
                "null_space_basis": [_vstr(v) for v in ns],
                "rank_nullity": f"rank {m.rank()} + nullity {len(ns)} = {m.cols} columns"}
    if operation == "column_space":
        cs = m.columnspace()
        _, piv = m.rref()
        return {"rank": len(cs), "column_space_basis": [_vstr(v) for v in cs],
                "pivot_columns": [p + 1 for p in piv]}
    if operation == "row_space":
        rs = m.rowspace()
        red, _ = m.rref()
        return {"rank": len(rs), "row_space_basis": [_vstr(v) for v in rs],
                "rref_basis": [_vstr(red.row(i)) for i in range(len(rs))]}
    if operation == "left_null_space":
        ns = m.T.nullspace()
        return {"rank": m.rank(), "left_null_space_basis": [_vstr(v) for v in ns],
                "dimension": len(ns)}
    if operation == "cramer":
        if m.rows != m.cols:
            raise ToolError("invalid_input", "Cramer's rule needs a square matrix")
        if b is None:
            raise ToolError("invalid_input", "cramer needs b, the right-hand side")
        bv = sp.Matrix([parse(str(c)) for c in b])
        if bv.rows != m.rows:
            raise ToolError("invalid_input", "b must have one entry per row")
        d = _simp(m.det())
        if d == 0:
            raise ToolError("no_solution", "the determinant is 0, so Cramer's rule does not "
                            "apply (no solution or infinitely many)")
        dets, sol = [], []
        for i in range(m.cols):
            mi = m.copy()
            mi[:, i] = bv
            di = _simp(mi.det())
            dets.append(_s(di))
            sol.append(_simp(di / d))
        return {"determinant": _s(d), "column_determinants": dets,
                "solution": [_s(v) for v in sol], "decimal": [_dec(v) for v in sol],
                "rule": "x_i = det(A_i)/det(A), where A_i is A with column i replaced by b"}
    if operation == "kronecker":
        if not b:
            raise ToolError("invalid_input", "kronecker needs b, the second matrix")
        rows = b if isinstance(b[0], list) else [b]
        m2 = _matrix([[str(v) for v in r] for r in rows])
        k = sp.kronecker_product(m, m2)
        return {"rows": k.rows, "columns": k.cols, "kronecker_product": _mstr(k)}
    raise ToolError("invalid_input", f"unknown operation {operation!r}")


for _name, _fn in list(globals().items()):
    if not _name.startswith("_") and inspect.isfunction(_fn) and _fn.__module__ == __name__:
        globals()[_name] = _noting_constants(_fn)
