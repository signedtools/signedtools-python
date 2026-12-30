# Copied from the SignedTools service by dev/sync_core.py: do not edit here.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Symbolic and numeric work that runs inside sandbox workers (see sandbox.py).

Everything here takes and returns plain JSON-able values. Inputs are parsed with symparse,
never with sympy's eval-based parser. This module must not import signedtools._core.tools, so the
workers start without loading every tool.
"""

from __future__ import annotations

import functools
import inspect
import math
from typing import Any

import sympy as sp

from signedtools._core.errors import ToolError
from signedtools._core.symparse import (
    NAME_RE,
    constants_read,
    parse,
    parse_equation,
    parse_logic,
    parse_relation,
    pick_variable,
    variables,
)

DIGITS = 15


def _fnum(text: str, what: str = "value") -> float:
    """A finite real number from an expression with no variables (e.g. '1/3', 'pi/2')."""
    try:
        v = complex(parse(text).evalf())
    except (TypeError, ValueError, OverflowError):
        raise ToolError("invalid_input", f"the {what} must be a finite number, like 2.5 or "
                        "pi/2") from None
    if v.imag or not math.isfinite(v.real):
        raise ToolError("invalid_input", f"the {what} must be a finite real number")
    return v.real


def _dec(e: Any, digits: int = DIGITS) -> str | None:
    try:
        if e.is_number:
            v = sp.N(e, digits)
            if v.is_finite is False:
                return str(e)
            return str(v)
    except (TypeError, ValueError, AttributeError):
        pass
    return None


def _out(e: Any, key: str = "result") -> dict:
    out = {key: str(e), "latex": sp.latex(e)}
    d = None if getattr(e, "is_Integer", False) else _dec(e)
    if d is not None and d != str(e):
        out["decimal"] = d
    return out


def _sym(name: str, like: Any = None) -> sp.Symbol:
    if not NAME_RE.match(name or ""):
        raise ToolError("invalid_input", f"{name!r} is not a usable variable name")
    if like is not None:
        for s in like.free_symbols:
            if s.name == name:
                return s
    return sp.Symbol(name)


def _sort_key(e: Any):
    try:
        v = complex(sp.N(e, 30))
        return (0, v.real, v.imag, str(e))
    except (TypeError, ValueError):
        return (1, 0.0, 0.0, str(e))


def _sorted(values) -> list:
    return sorted(values, key=_sort_key)


# ----------------------------------------------------------------------------------- algebra

def simplify(expression: str) -> dict:
    e = parse(expression)
    return {"input": str(e), **_out(sp.simplify(e))}


def expand(expression: str) -> dict:
    e = parse(expression)
    return {"input": str(e), **_out(sp.expand(e))}


def factor(expression: str, gaussian: bool) -> dict:
    e = parse(expression)
    r = sp.factor(e, gaussian=True) if gaussian else sp.factor(e)
    return {"input": str(e), **_out(r)}


REWRITES = {
    "together": lambda e, x: sp.together(e),
    "cancel": lambda e, x: sp.cancel(e),
    "expand_log": lambda e, x: sp.expand_log(e, force=True),
    "combine_logs": lambda e, x: sp.logcombine(e, force=True),
    "expand_trig": lambda e, x: sp.expand_trig(e),
    "simplify_trig": lambda e, x: sp.trigsimp(e),
    "trig_to_exp": lambda e, x: e.rewrite(sp.exp),
    "exp_to_trig": lambda e, x: sp.simplify(e.rewrite(sp.cos)),
    "rationalize_denominator": lambda e, x: sp.radsimp(e),
    "combine_powers": lambda e, x: sp.powsimp(e, force=True),
    "collect": lambda e, x: sp.collect(sp.expand(e), x),
}


def rewrite(expression: str, form: str, variable: str | None) -> dict:
    e = parse(expression)
    x = pick_variable(e, variable) if form == "collect" else None
    return {"input": str(e), "form": form, **_out(REWRITES[form](e, x))}


def partial_fractions(expression: str, variable: str | None) -> dict:
    e = parse(expression)
    x = pick_variable(e, variable)
    r = sp.apart(sp.together(e), x)
    return {"input": str(e), "terms": [str(t) for t in sp.Add.make_args(r)], **_out(r)}


def _solution_set(s) -> dict:
    if isinstance(s, sp.FiniteSet):
        sols = _sorted(s)
        return {"solutions": [str(v) for v in sols],
                "decimal": [_dec(v) for v in sols], "count": len(sols)}
    if s is sp.S.EmptySet:
        return {"solutions": [], "decimal": [], "count": 0}
    return {"solution_set": str(s), "count": None}


def solve(equation: str, variable: str | None, domain: str) -> dict:
    eq = parse_equation(equation)
    x = pick_variable(eq, variable)
    dom = sp.S.Reals if domain == "real" else sp.S.Complexes
    s = sp.solveset(sp.Eq(eq, 0), x, domain=dom)
    return {"variable": x.name, "equation": f"{eq} = 0", "domain": domain, **_solution_set(s)}


def solve_system(equations: list[str], variables: list[str] | None) -> dict:
    eqs = [parse_equation(t) for t in equations]
    syms = sorted(set().union(*(e.free_symbols for e in eqs)), key=lambda s: s.name)
    if variables:
        by = {s.name: s for s in syms}
        syms = [by.get(v) or _sym(v) for v in variables]
    if not syms:
        raise ToolError("invalid_input", "the equations have no variables")
    sols = sp.solve(eqs, syms, dict=True)
    sols = sorted(sols, key=lambda d: [str(d.get(s, "")) for s in syms])
    rows = [{s.name: str(d[s]) for s in syms if s in d} for d in sols]
    dec = [{s.name: _dec(d[s]) for s in syms if s in d} for d in sols]
    free = [s.name for s in syms if sols and all(s not in d for d in sols)]
    return {"variables": [s.name for s in syms], "solutions": rows, "decimal": dec,
            "count": len(rows), "free_variables": free}


def solve_inequality(inequality: str, variable: str | None) -> dict:
    rel = parse_relation(inequality)
    x = pick_variable(rel, variable)
    s = sp.solve_univariate_inequality(rel, x, relational=False)
    r = sp.solve_univariate_inequality(rel, x, relational=True)
    return {"variable": x.name, "solution_set": str(s), "as_inequality": str(r),
            "latex": sp.latex(s)}


def evaluate(expression: str, values: dict[str, str]) -> dict:
    e = parse(expression)
    subs = {}
    for k, v in values.items():
        subs[_sym(k, e)] = parse(v)
    r = sp.simplify(e.subs(subs))
    return {"input": str(e), **_out(r),
            "unassigned": sorted(s.name for s in r.free_symbols)}


_PROBES = ["0.3713", "1.4142", "-2.2361", "0.7071", "2.718", "-0.5772", "3.1416"]


def equivalent(a: str, b: str) -> dict:
    ea, eb = parse_equation(a), parse_equation(b)
    diff = sp.simplify(ea - eb)
    if diff == 0:
        return {"equivalent": True, "method": "symbolic", "difference": "0"}
    syms = sorted(diff.free_symbols, key=lambda s: s.name)
    if not syms:
        return {"equivalent": False, "method": "symbolic", "difference": str(diff),
                "difference_decimal": _dec(diff)}
    worst = None
    for i in range(5):
        point = {s: sp.Rational(_PROBES[(i + j) % len(_PROBES)]) for j, s in enumerate(syms)}
        try:
            va, vb = complex(sp.N(ea.subs(point), 30)), complex(sp.N(eb.subs(point), 30))
        except (TypeError, ValueError):
            continue
        gap = abs(va - vb)
        scale = max(1.0, abs(va), abs(vb))
        if not math.isfinite(gap) or gap / scale > 1e-12:
            return {"equivalent": False, "method": "counterexample", "difference": str(diff),
                    "at": {s.name: str(v) for s, v in point.items()},
                    "a_value": _dec(ea.subs(point)), "b_value": _dec(eb.subs(point))}
        worst = gap
    if worst is None:
        return {"equivalent": None, "method": "undecided", "difference": str(diff)}
    return {"equivalent": True, "method": "numeric",
            "note": "sympy could not reduce the difference to 0, but the two agree to 12 digits "
                    "at 5 test points", "difference": str(diff)}


def _matrix(rows: list[list[str]]) -> sp.Matrix:
    if not rows or not all(rows) or len({len(r) for r in rows}) != 1:
        raise ToolError("invalid_input", "give a non-empty rectangular matrix")
    return sp.Matrix([[parse(str(v)) for v in r] for r in rows])


def eigen(matrix: list[list[str]]) -> dict:
    m = _matrix(matrix)
    if m.rows != m.cols:
        raise ToolError("invalid_input", "eigenvalues need a square matrix")
    lam = sp.Symbol("lambda")
    vects = []
    for val, mult, vs in sorted(m.eigenvects(), key=lambda t: _sort_key(t[0])):
        vects.append({"eigenvalue": str(val), "decimal": _dec(val), "algebraic_multiplicity":
                      mult, "eigenvectors": [[str(sp.simplify(c)) for c in v] for v in vs]})
    return {"eigen": vects, "characteristic_polynomial": str(m.charpoly(lam).as_expr()),
            "diagonalizable": m.is_diagonalizable(), "determinant": str(m.det()),
            "trace": str(m.trace())}


def complete_square(expression: str, variable: str | None) -> dict:
    e = sp.expand(parse(expression))
    x = pick_variable(e, variable)
    p = sp.Poly(e, x)
    if p.degree() != 2:
        raise ToolError("invalid_input", "completing the square needs a quadratic")
    a, b, c = p.all_coeffs()
    h = sp.simplify(-b / (2 * a))
    k = sp.simplify(c - b ** 2 / (4 * a))
    form = a * (x - h) ** 2 + k
    return {"result": str(form), "latex": sp.latex(form), "a": str(a), "h": str(h),
            "k": str(k), "vertex": [str(h), str(k)]}


def polynomial_division(dividend: str, divisor: str, variable: str | None) -> dict:
    a, b = parse(dividend), parse(divisor)
    x = pick_variable(a + b, variable)
    if sp.simplify(b) == 0:
        raise ToolError("division_by_zero", "the divisor is zero")
    q, r = sp.div(sp.expand(a), sp.expand(b), x)
    return {"quotient": str(q), "remainder": str(r), "check": f"({b})*({q}) + ({r})",
            "divides_evenly": r == 0}


def polynomial_gcd(a: str, b: str) -> dict:
    ea, eb = parse(a), parse(b)
    return {"gcd": str(sp.gcd(ea, eb)), "lcm": str(sp.factor(sp.lcm(ea, eb))),
            "a_factored": str(sp.factor(ea)), "b_factored": str(sp.factor(eb))}


# ---------------------------------------------------------------------------------- calculus

def derivative(expression: str, variable: str | None, order: int, at: str | None) -> dict:
    e = parse(expression)
    x = pick_variable(e, variable)
    d = sp.simplify(sp.diff(e, x, order))
    out = {"variable": x.name, "order": order, **_out(d, "derivative")}
    if at is not None:
        v = sp.simplify(d.subs(x, parse(at)))
        out["at"] = str(parse(at))
        out["value"] = str(v)
        out["value_decimal"] = _dec(v)
    return out


def integral(expression: str, variable: str | None, lower: str | None,
             upper: str | None) -> dict:
    e = parse(expression)
    x = pick_variable(e, variable)
    if (lower is None) != (upper is None):
        raise ToolError("invalid_input", "give both limits, or neither for an antiderivative")
    if lower is None:
        r = sp.integrate(e, x)
        if r.has(sp.Integral):
            return {"variable": x.name, "closed_form": False,
                    "note": "no antiderivative in elementary or known special functions"}
        return {"variable": x.name, "closed_form": True, **_out(r, "antiderivative"),
                "note": "add a constant of integration C"}
    a, b = parse(lower), parse(upper)
    r = sp.integrate(e, (x, a, b))
    if r.has(sp.Integral):
        n = sp.Integral(e, (x, a, b)).evalf(DIGITS)
        return {"variable": x.name, "closed_form": False, "value": str(n), "decimal": str(n),
                "note": "no closed form found; the value is numerical"}
    return {"variable": x.name, "closed_form": True, **_out(sp.simplify(r), "value")}


def limit(expression: str, variable: str | None, to: str, direction: str) -> dict:
    e = parse(expression)
    x = pick_variable(e, variable)
    t = parse(to)
    d = {"both": "+-", "left": "-", "right": "+"}[direction]
    if t in (sp.oo, -sp.oo):
        d = "+" if t == -sp.oo else "-"
    try:
        r = sp.limit(e, x, t, d)
    except ValueError:
        lo, hi = sp.limit(e, x, t, "-"), sp.limit(e, x, t, "+")
        return {"exists": False, "left": str(lo), "right": str(hi),
                "note": "the one-sided limits differ"}
    return {"exists": r.is_finite is not False and not r.has(sp.AccumBounds),
            **_out(r, "limit")}


def series(expression: str, variable: str | None, around: str, terms: int) -> dict:
    e = parse(expression)
    x = pick_variable(e, variable)
    a = parse(around)
    s = sp.series(e, x, a, terms)
    poly = s.removeO()
    return {"series": str(s), "polynomial": str(poly), "latex": sp.latex(poly),
            "around": str(a), "order": terms}


def ode(equation: str, function: str, variable: str, initial: dict[str, str]) -> dict:
    import re

    if not NAME_RE.match(function) or not NAME_RE.match(variable):
        raise ToolError("invalid_input", "function and variable must be simple names")
    x = sp.Symbol(variable)
    f = sp.Function(function)(x)
    marks = {}

    def repl(m):
        n = len(m.group(1))
        key = f"d{n}_{function}"
        marks[key] = f.diff(x, n)
        return key

    text = re.sub(rf"(?<![A-Za-z_]){re.escape(function)}('+)", repl, equation)
    text = re.sub(rf"(?<![A-Za-z_]){re.escape(function)}(?![A-Za-z0-9_(])", "F_" + function,
                  text)
    eq = parse_equation(text)
    subs = {sp.Symbol(k): v for k, v in marks.items()}
    subs[sp.Symbol("F_" + function)] = f
    subs.update({s: x for s in eq.free_symbols if s.name == variable})
    eq = eq.subs(subs)
    ics = {}
    for k, v in (initial or {}).items():
        m = re.fullmatch(rf"\s*{re.escape(function)}('*)\(\s*(.+?)\s*\)\s*", k)
        if not m:
            raise ToolError("invalid_input", f"initial conditions look like \"{function}(0)\" or "
                            f"\"{function}'(0)\", got {k!r}")
        point = parse(m.group(2))
        n = len(m.group(1))
        ics[f.diff(x, n).subs(x, point) if n else f.subs(x, point)] = parse(v)
    sol = sp.dsolve(sp.Eq(eq, 0), f, ics=ics or None)
    sols = sol if isinstance(sol, list) else [sol]
    return {"solutions": [str(sp.expand(s.rhs)) for s in sols], "latex": [sp.latex(s) for s in sols],
            "equation": f"{eq} = 0", "classification": list(sp.classify_ode(eq, f))[:3]}


def critical_points(expression: str, variable: str | None) -> dict:
    e = parse(expression, real=True)
    x = pick_variable(e, variable)
    d1 = sp.diff(e, x)
    d2 = sp.diff(e, x, 2)
    s = sp.solveset(d1, x, sp.S.Reals)
    if not isinstance(s, sp.FiniteSet):
        return {"derivative": str(d1), "critical_points": None, "solution_set": str(s)}
    pts = []
    for p in _sorted(s):
        c = sp.simplify(d2.subs(x, p))
        if c.is_positive:
            kind = "local minimum"
        elif c.is_negative:
            kind = "local maximum"
        else:
            left = d1.subs(x, p - sp.Rational(1, 10 ** 6))
            right = d1.subs(x, p + sp.Rational(1, 10 ** 6))
            if (left > 0) == (right > 0):
                kind = "neither (stationary inflection)"
            else:
                kind = "local minimum" if left < 0 else "local maximum"
        val = sp.simplify(e.subs(x, p))
        pts.append({"x": str(p), "x_decimal": _dec(p), "value": str(val),
                    "value_decimal": _dec(val), "type": kind})
    infl = sp.solveset(d2, x, sp.S.Reals)
    return {"derivative": str(d1), "second_derivative": str(d2), "critical_points": pts,
            "inflection_candidates": [str(v) for v in _sorted(infl)]
            if isinstance(infl, sp.FiniteSet) else str(infl)}


def tangent_line(expression: str, variable: str | None, at: str) -> dict:
    e = parse(expression)
    x = pick_variable(e, variable)
    a = parse(at)
    fa = sp.simplify(e.subs(x, a))
    m = sp.simplify(sp.diff(e, x).subs(x, a))
    tangent = sp.expand(m * (x - a) + fa)
    out = {"point": [str(a), str(fa)], "slope": str(m), "slope_decimal": _dec(m),
           "tangent": str(tangent)}
    if m != 0:
        out["normal"] = str(sp.expand(-(x - a) / m + fa))
    else:
        out["normal"] = f"{x.name} = {a}"
    return out


def gradient(expression: str, variables: list[str] | None, at: dict[str, str] | None) -> dict:
    e = parse(expression)
    syms = sorted(e.free_symbols, key=lambda s: s.name)
    if variables:
        syms = [_sym(v, e) for v in variables]
    grad = [sp.simplify(sp.diff(e, s)) for s in syms]
    hess = [[sp.simplify(sp.diff(e, a, b)) for b in syms] for a in syms]
    out = {"variables": [s.name for s in syms], "gradient": [str(g) for g in grad],
           "hessian": [[str(v) for v in row] for row in hess]}
    if at:
        pt = {_sym(k, e): parse(v) for k, v in at.items()}
        out["at"] = {s.name: str(v) for s, v in pt.items()}
        out["value"] = str(sp.simplify(e.subs(pt)))
        out["gradient_at"] = [str(sp.simplify(g.subs(pt))) for g in grad]
        out["hessian_at"] = [[str(sp.simplify(v.subs(pt))) for v in row] for row in hess]
    return out


def summation(expression: str, variable: str | None, lower: str, upper: str) -> dict:
    e = parse(expression)
    k = pick_variable(e, variable)
    a, b = parse(lower), parse(upper)
    if b.is_Integer and a.is_Integer and b - a > 10 ** 7 and not e.free_symbols - {k}:
        pass
    r = sp.summation(e, (k, a, b))
    if r.has(sp.Sum):
        n = sp.Sum(e, (k, a, b)).evalf(DIGITS)
        return {"closed_form": False, "value": str(n), "converges": n.is_finite}
    r = sp.simplify(r)
    return {"closed_form": True, **_out(r, "value"), "converges": r.is_finite}


def laplace(expression: str, inverse: bool, t: str, s: str) -> dict:
    e = parse(expression)
    ts, ss = _sym(t, e), _sym(s, e)
    ts = sp.Symbol(ts.name, positive=True)
    e = e.subs({v: ts for v in e.free_symbols if v.name == t})
    if inverse:
        r = sp.inverse_laplace_transform(e.subs({v: ss for v in e.free_symbols
                                                 if v.name == s}), ss, ts)
        return {"direction": "inverse", **_out(sp.simplify(r))}
    r = sp.laplace_transform(e, ts, ss, noconds=True)
    return {"direction": "forward", **_out(sp.simplify(r))}


def implicit_derivative(equation: str, dependent: str, independent: str) -> dict:
    eq = parse_equation(equation)
    y, x = _sym(dependent, eq), _sym(independent, eq)
    d = sp.simplify(sp.idiff(eq, y, x))
    return {"dy_dx": str(d), "latex": sp.latex(d)}


# --------------------------------------------------------------------------------- numerical

def _func(expression: str, names: list[str]):
    e = parse_equation(expression)
    syms = [_sym(n, e) for n in names]
    extra = sorted(s.name for s in e.free_symbols - set(syms))
    if extra:
        raise ToolError("invalid_input", f"unassigned variables: {', '.join(extra)}")
    return e, syms, sp.lambdify(syms, e, modules="math")


def find_root(expression: str, variable: str | None, guess: str | None,
              lower: str | None, upper: str | None) -> dict:
    e = parse_equation(expression)
    x = pick_variable(e, variable)
    if lower is not None and upper is not None:
        from scipy.optimize import brentq

        f = sp.lambdify([x], e, modules="math")
        a, b = _fnum(lower, "lower bound"), _fnum(upper, "upper bound")
        fa, fb = f(a), f(b)
        if fa == 0:
            return {"root": a, "method": "bracket", "residual": 0.0}
        if fb == 0:
            return {"root": b, "method": "bracket", "residual": 0.0}
        if (fa > 0) == (fb > 0):
            raise ToolError("no_solution", "the function has the same sign at both ends of "
                            "the bracket; pick a bracket where it changes sign")
        r = brentq(f, a, b, xtol=1e-15, rtol=1e-15, maxiter=500)
        return {"root": float(f"{r:.15g}"), "method": "brent (bracketed)",
                "residual": float(f"{f(r):.3g}")}
    start = parse(guess) if guess is not None else sp.Integer(1)
    r = sp.nsolve(e, x, start, prec=30)
    return {"root": str(sp.N(r, DIGITS)), "method": "secant/Newton from the guess",
            "residual": str(sp.N(e.subs(x, r), 3))}


def numeric_integrate(expression: str, variable: str | None, lower: str, upper: str,
                      digits: int) -> dict:
    e = parse(expression)
    x = pick_variable(e, variable)
    v = sp.Integral(e, (x, parse(lower), parse(upper))).evalf(digits)
    if not v.is_number:
        raise ToolError("invalid_input", "the integrand has other unassigned variables")
    return {"value": str(v), "digits": digits, "method": "tanh-sinh / Gauss-Legendre (mpmath)"}


def minimize(expression: str, variables: list[str] | None, start: list[str] | None,
             lower: str | None, upper: str | None, maximize: bool) -> dict:
    from scipy.optimize import minimize as sp_min
    from scipy.optimize import minimize_scalar

    e = parse(expression)
    syms = [_sym(v, e) for v in variables] if variables else sorted(e.free_symbols,
                                                                     key=lambda s: s.name)
    if not syms:
        raise ToolError("invalid_input", "the expression has no variables")
    sign = -1.0 if maximize else 1.0
    f = sp.lambdify(syms, e, modules="math")
    if len(syms) == 1 and lower is not None and upper is not None:
        lo, hi = _fnum(lower, "lower bound"), _fnum(upper, "upper bound")
        if lo >= hi:
            raise ToolError("invalid_input", "lower must be below upper")
        r = minimize_scalar(lambda t: sign * f(t), bounds=(lo, hi),
                            method="bounded", options={"xatol": 1e-12, "maxiter": 2000})
        xs, fv, ok = [float(r.x)], float(f(r.x)), bool(r.success)
        method = "bounded Brent"
    else:
        x0 = [_fnum(s, "start") for s in start] if start else [0.0] * len(syms)
        if len(x0) != len(syms):
            raise ToolError("invalid_input", "start needs one value per variable")
        r = sp_min(lambda v: sign * f(*v), x0, method="Nelder-Mead",
                   options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000})
        xs, fv, ok = [float(v) for v in r.x], float(f(*r.x)), bool(r.success)
        method = "Nelder-Mead (local)"
    return {"at": {s.name: float(f"{v:.12g}") for s, v in zip(syms, xs, strict=True)},
            "value": float(f"{fv:.12g}"), "converged": ok, "method": method,
            "goal": "maximum" if maximize else "minimum",
            "note": "a local optimum near the start; other optima may exist"}


def ode_numeric(equations: dict[str, str], initial: dict[str, str], t_start: str,
                t_end: str, points: int, variable: str) -> dict:
    import numpy as np
    from scipy.integrate import solve_ivp

    names = list(equations)
    if set(names) != set(initial):
        raise ToolError("invalid_input", "give an initial value for each function")
    t = sp.Symbol(variable)
    syms = [sp.Symbol(n) for n in names]
    rhs = []
    for n in names:
        e = parse(equations[n])
        e = e.subs({s: next(z for z in syms + [t] if z.name == s.name) for s in e.free_symbols
                    if s.name in names or s.name == variable})
        extra = sorted(s.name for s in e.free_symbols - set(syms) - {t})
        if extra:
            raise ToolError("invalid_input", f"unassigned variables: {', '.join(extra)}")
        rhs.append(e)
    f = sp.lambdify([t, syms], rhs, modules="math")
    t0, t1 = _fnum(t_start, "t_start"), _fnum(t_end, "t_end")
    if t0 == t1:
        raise ToolError("invalid_input", "t_end must differ from t_start")
    ts = np.linspace(t0, t1, points)
    y0 = [_fnum(initial[n], f"initial value of {n}") for n in names]
    sol = solve_ivp(lambda tt, y: f(tt, y), (t0, t1), y0, method="DOP853", t_eval=ts,
                    rtol=1e-10, atol=1e-12)
    if not sol.success:
        raise ToolError("compute_error", sol.message)
    return {variable: [float(f"{v:.12g}") for v in sol.t],
            **{n: [float(f"{v:.10g}") for v in sol.y[i]] for i, n in enumerate(names)},
            "method": "DOP853 (8th-order Runge-Kutta), rtol 1e-10"}


# ------------------------------------------------------------------------------------- logic

def _logic_vars(e) -> list:
    return sorted(e.free_symbols, key=lambda s: s.name)


def truth_table(expression: str) -> dict:
    e = parse_logic(expression)
    vs = _logic_vars(e)
    if len(vs) > 10:
        raise ToolError("out_of_range", "truth tables are limited to 10 variables")
    rows = []
    for i in range(2 ** len(vs)):
        vals = {v: bool((i >> (len(vs) - 1 - j)) & 1) for j, v in enumerate(vs)}
        rows.append({**{v.name: vals[v] for v in vs}, "result": bool(e.subs(vals))})
    trues = sum(r["result"] for r in rows)
    return {"variables": [v.name for v in vs], "expression": str(e), "rows": rows,
            "tautology": trues == len(rows), "contradiction": trues == 0,
            "true_rows": trues}


def logic_simplify(expression: str, form: str) -> dict:
    e = parse_logic(expression)
    if len(_logic_vars(e)) > 12:
        raise ToolError("out_of_range", "simplification is limited to 12 variables")
    r = sp.simplify_logic(e, form=None if form == "simplest" else form, force=True)
    return {"input": str(e), "result": str(r), "form": form, "latex": sp.latex(r)}


def logic_equivalent(a: str, b: str) -> dict:
    ea, eb = parse_logic(a), parse_logic(b)
    m = sp.satisfiable(sp.Xor(ea, eb))
    if m is False:
        return {"equivalent": True}
    return {"equivalent": False, "counterexample": {k.name: bool(v) for k, v in
                                                    sorted(m.items(), key=lambda t: t[0].name)},
            "a_value": bool(ea.subs(m)), "b_value": bool(eb.subs(m))}


def satisfiable(expression: str, max_models: int) -> dict:
    e = parse_logic(expression)
    models = []
    for m in sp.satisfiable(e, all_models=True):
        if m is False:
            break
        models.append({k.name: bool(v) for k, v in sorted(m.items(), key=lambda t: t[0].name)})
        if len(models) >= max_models:
            break
    models.sort(key=lambda d: [not v for v in d.values()])
    return {"satisfiable": bool(models), "models": models, "shown": len(models),
            "variables": [v.name for v in _logic_vars(e)]}


# Arguments that name variables: their names are read as variables even where they are also
# constants (e, E, I), so evaluate(..., values={"E": "200e9"}) uses the value given. Strings
# and lists give the names themselves, dicts their keys.
_NAME_ARGS = {"variable": str, "variables": list, "values": dict, "at": dict, "dependent": str,
              "independent": str, "t": str, "s": str, "function": str}


def _given_names(arguments: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    for arg, kind in _NAME_ARGS.items():
        v = arguments.get(arg)
        if kind is str and isinstance(v, str):
            names.add(v)
        elif kind is list and isinstance(v, list):
            names.update(x for x in v if isinstance(x, str))
        elif kind is dict and isinstance(v, dict):
            names.update(k for k in v if isinstance(k, str))
    return names


def _noting_constants(fn):
    """Run fn reading the variables it is given as variables, and add a 'constants' note to
    its answer when e, E or I was read as a constant."""
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with variables(_given_names(sig.bind(*args, **kwargs).arguments)) as seen:
            out = fn(*args, **kwargs)
        if seen and isinstance(out, dict):
            out = {**out, "constants": constants_read(seen)}
        return out

    return wrapper


for _name, _fn in list(globals().items()):
    if not _name.startswith("_") and inspect.isfunction(_fn) and _fn.__module__ == __name__:
        globals()[_name] = _noting_constants(_fn)
