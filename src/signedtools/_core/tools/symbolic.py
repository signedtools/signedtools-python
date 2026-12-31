# Copied from the SignedTools service by dev/sync_core.py: do not edit here.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Exact algebra, calculus, numerical methods and propositional logic, using sympy.

Expressions are plain math text: 2x^2 + 3x - 1, sin(x)^2, sqrt(2)/2, e^x, log(x, 2). Decimals
are exact (0.1 is 1/10). Every call runs in a sandboxed worker process with a time limit
(see signedtools._core.sandbox), and input is parsed without eval (see signedtools._core.symparse).
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from signedtools._core import sandbox
from signedtools._core.lazy import lazy
from signedtools._core.registry import tool

symwork = lazy("signedtools._core.symwork")

# The worker module (and sympy with it) loads only inside sandbox processes and on first
# use here; pickling symwork.fn hands the worker a reference to the real function.

# The keys of symwork.REWRITES, listed here so defining the tool does not import sympy
# (tests/test_lazy_imports.py checks the two stay equal).
REWRITE_FORMS = Literal["together", "cancel", "expand_log", "combine_logs", "expand_trig",
                        "simplify_trig", "trig_to_exp", "exp_to_trig",
                        "rationalize_denominator", "combine_powers", "collect"]

_CONSTS = ("; e, E and I are constants (2.718..., the imaginary unit) unless named as variables "
           "or given values")
Expr = Annotated[str, Field(min_length=1, max_length=2000, description="Math expression, e.g. "
                            "'x^2 - 5x + 6', 'sin(x)/x', 'e^(2t)'" + _CONSTS)]
Eqn = Annotated[str, Field(min_length=1, max_length=2000, description="Equation 'lhs = rhs', "
                           "e.g. 'x^2 = 2x + 3'; a bare expression means '= 0'" + _CONSTS)]
Var = Annotated[str | None, Field(max_length=24, description="Variable; may be left out when "
                                  "the expression has only one")]
Num = Annotated[str, Field(max_length=200, description="A number or exact expression, e.g. "
                           "'2', '1/3', 'pi/4', 'oo'")]
Logic = Annotated[str, Field(min_length=1, max_length=2000, description="Logic expression with "
                             "and/or/not/xor, -> (implies) and <-> (iff), e.g. "
                             "'(p -> q) and p -> q'")]
SYM = ("sympy",)
NUM = ("sympy", "stats")


# ----------------------------------------------------------------------------------- algebra

@tool("algebra.simplify", rules=SYM)
def simplify(expression: Expr) -> dict:
    """Simplify an algebraic or trigonometric expression exactly: combine terms, cancel
    fractions, apply identities (sin^2 + cos^2 = 1). Returns the result, its LaTeX and a
    decimal value when it is a number."""
    return sandbox.run(symwork.simplify, expression)


@tool("algebra.expand", rules=SYM)
def expand(expression: Expr) -> dict:
    """Expand products and powers: multiply out brackets, e.g. (x + 2)^3 to
    x^3 + 6x^2 + 12x + 8."""
    return sandbox.run(symwork.expand, expression)


@tool("algebra.factor", rules=SYM)
def factor(expression: Expr,
           gaussian: Annotated[bool, Field(description="Also factor over the Gaussian "
                                           "integers (x^2 + 1 = (x - i)(x + i))")] = False) -> dict:
    """Factor a polynomial or rational expression over the rationals, e.g. x^2 - 5x + 6 to
    (x - 2)(x - 3), or x^4 - 1 to (x - 1)(x + 1)(x^2 + 1). For integers use math.prime."""
    return sandbox.run(symwork.factor, expression, gaussian)


@tool("algebra.rewrite", rules=SYM)
def rewrite(expression: Expr,
            form: Annotated[REWRITE_FORMS, Field(
                description="together: one fraction; cancel: reduce a fraction; expand_log / "
                "combine_logs; expand_trig: sin(2x) to 2 sin x cos x; simplify_trig; "
                "trig_to_exp; exp_to_trig; rationalize_denominator; combine_powers; collect: "
                "group by powers of the variable")],
            variable: Var = None) -> dict:
    """Rewrite an expression into a chosen form: combine or split logarithms, expand or
    simplify trig, put over a common denominator, rationalize a denominator, collect terms."""
    return sandbox.run(symwork.rewrite, expression, form, variable)


@tool("algebra.partial_fractions", rules=SYM)
def partial_fractions(expression: Expr, variable: Var = None) -> dict:
    """Partial fraction decomposition of a rational function, e.g. 1/(x^2 - 1) to
    1/(2(x - 1)) - 1/(2(x + 1)), as used before integrating."""
    return sandbox.run(symwork.partial_fractions, expression, variable)


@tool("algebra.solve", rules=SYM)
def solve(equation: Eqn, variable: Var = None,
          domain: Annotated[Literal["real", "complex"], Field()] = "real") -> dict:
    """Solve an equation exactly for one variable: polynomial, rational, radical, exponential,
    logarithm equations (log2(x) + log2(x - 2) = 3) and trigonometric equations, or a
    formula for one of its letters (A = pi r^2 for r). With domain complex, finds all roots
    including the complex ones (x^4 + 1 = 0 has four). Returns exact solutions with decimals;
    periodic solutions come back as a set such as 2n·pi + pi/2."""
    return sandbox.run(symwork.solve, equation, variable, domain)


@tool("algebra.solve_system", rules=SYM)
def solve_system(
    equations: Annotated[list[Annotated[str, Field(max_length=1000)]],
                         Field(min_length=1, max_length=12, description="Equations, e.g. "
                               "['x + y = 10', 'x - y = 2']")],
    variables: Annotated[list[str] | None, Field(max_length=12, description="Variables to "
                                                 "solve for; all by default")] = None,
) -> dict:
    """Solve a system of equations exactly, linear or nonlinear (x + y = 10, xy = 21). Returns
    every solution; a system with infinitely many lists the free variables."""
    return sandbox.run(symwork.solve_system, equations, variables)


@tool("algebra.solve_inequality", rules=SYM)
def solve_inequality(
    inequality: Annotated[str, Field(min_length=1, max_length=1000, description="e.g. "
                                     "'x^2 - 4 > 0', '(x - 1)/(x + 2) <= 0', '|x - 3| < 2' "
                                     "as abs(x - 3) < 2")],
    variable: Var = None,
) -> dict:
    """Solve an inequality in one real variable exactly: the solution as intervals
    (Union(Interval.open(-oo, -2), Interval.open(2, oo))) and as an inequality
    ((x < -2) | (x > 2))."""
    return sandbox.run(symwork.solve_inequality, inequality, variable)


@tool("algebra.evaluate", rules=SYM)
def evaluate(expression: Expr,
             values: Annotated[dict[str, Annotated[str, Field(max_length=200)]], Field(
                 max_length=30, description="Values to substitute, e.g. {'r': '3', 'h': '2/3'}")]
             ) -> dict:
    """Evaluate a formula exactly by plugging in (substituting) values for its variables, with a decimal
    value too: pi r^2 h at r = 3 gives 9 pi h, then 6 pi at h = 2/3. Leaves unassigned
    variables symbolic."""
    return sandbox.run(symwork.evaluate, expression, values)


@tool("algebra.equivalent", rules=SYM)
def equivalent(a: Annotated[str, Field(min_length=1, max_length=2000)],
               b: Annotated[str, Field(min_length=1, max_length=2000)]) -> dict:
    """Check whether two expressions are mathematically equal, e.g. to grade an answer:
    (x + 1)^2 vs x^2 + 2x + 1, or sin(2x) vs 2 sin(x) cos(x). Gives a counterexample point
    when they differ."""
    return sandbox.run(symwork.equivalent, a, b)


@tool("algebra.eigenvalues", rules=SYM)
def eigenvalues(matrix: Annotated[list[list[str | int]], Field(
        min_length=1, max_length=8, description="Square matrix rows; entries may be exact "
        "like '1/2' or 'sqrt(2)'")]) -> dict:
    """Exact eigenvalues (with algebraic multiplicity) and eigenvectors of a square matrix, its
    characteristic polynomial, whether it is diagonalizable, its determinant and trace."""
    return sandbox.run(symwork.eigen, [[str(v) for v in r] for r in matrix])


@tool("algebra.complete_square", rules=SYM)
def complete_square(expression: Expr, variable: Var = None) -> dict:
    """Complete the square and find the vertex of a parabola y = ax^2 + bx + c: write it in
    vertex form a(x - h)^2 + k, with the vertex (h, k) (the axis of symmetry is x = h):
    x^2 + 6x + 5 = (x + 3)^2 - 4, vertex (-3, -4)."""
    return sandbox.run(symwork.complete_square, expression, variable)


@tool("algebra.polynomial_division", rules=SYM)
def polynomial_division(dividend: Expr, divisor: Expr, variable: Var = None) -> dict:
    """Polynomial long division: quotient and remainder of one polynomial by another, and
    whether it divides evenly (the factor theorem)."""
    return sandbox.run(symwork.polynomial_division, dividend, divisor, variable)


@tool("algebra.polynomial_gcd", rules=SYM)
def polynomial_gcd(a: Expr, b: Expr) -> dict:
    """GCD and LCM of two polynomials in x (or any variables), with both factored. For
    integers use math.gcd_lcm."""
    return sandbox.run(symwork.polynomial_gcd, a, b)


# ---------------------------------------------------------------------------------- calculus

@tool("calculus.derivative", rules=SYM)
def derivative(expression: Expr, variable: Var = None,
               order: Annotated[int, Field(ge=1, le=10)] = 1,
               at: Annotated[str | None, Field(max_length=200, description="Evaluate the "
                                               "derivative at this point")] = None) -> dict:
    """Differentiate exactly (the rate of change): first or higher derivatives by the chain,
    product and quotient
    rules, simplified, optionally evaluated at a point (the slope there)."""
    return sandbox.run(symwork.derivative, expression, variable, order, at)


@tool("calculus.integral", rules=SYM)
def integral(expression: Expr, variable: Var = None,
             lower: Annotated[str | None, Field(max_length=200, description="Lower limit; "
                                                "'-oo' for minus infinity")] = None,
             upper: Annotated[str | None, Field(max_length=200)] = None) -> dict:
    """Integrate exactly: an antiderivative (indefinite integral), or a definite integral
    between limits (the area under a curve), infinite limits included. When no closed form exists
    the definite value
    is computed numerically and says so."""
    return sandbox.run(symwork.integral, expression, variable, lower, upper)


@tool("calculus.limit", rules=SYM)
def limit(expression: Expr, to: Num, variable: Var = None,
          direction: Annotated[Literal["both", "left", "right"], Field()] = "both") -> dict:
    """Limit of an expression as the variable approaches a value or infinity, two-sided or
    one-sided: sin(x)/x as x -> 0 is 1; (1 + 1/n)^n as n -> oo is e."""
    return sandbox.run(symwork.limit, expression, variable, to, direction)


@tool("calculus.series", rules=SYM)
def series(expression: Expr, variable: Var = None,
           around: Annotated[str, Field(max_length=200)] = "0",
           terms: Annotated[int, Field(ge=1, le=30, description="Order of the remainder "
                                       "term O(x^n)")] = 6) -> dict:
    """Taylor or Maclaurin series expansion of a function around a point, up to a chosen
    order (Laurent and Puiseux terms included when needed)."""
    return sandbox.run(symwork.series, expression, variable, around, terms)


@tool("calculus.ode", rules=SYM)
def ode(equation: Annotated[str, Field(min_length=1, max_length=1000, description="Use "
                                       "primes for derivatives: \"y'' + 3y' + 2y = 0\", "
                                       "\"y' = x*y\"")],
        function: Annotated[str, Field(max_length=12)] = "y",
        variable: Annotated[str, Field(max_length=12)] = "x",
        initial: Annotated[dict[str, str] | None, Field(
            max_length=6, description="Initial conditions, e.g. {\"y(0)\": \"1\", "
            "\"y'(0)\": \"0\"}")] = None) -> dict:
    """Solve an ordinary differential equation exactly: the general solution with constants
    C1, C2, or the particular solution from initial conditions. Linear, separable, exact and
    Bernoulli equations and constant-coefficient higher orders."""
    return sandbox.run(symwork.ode, equation, function, variable, initial or {})


@tool("calculus.critical_points", rules=SYM)
def critical_points(expression: Expr, variable: Var = None) -> dict:
    """Critical (stationary) points of a function of one real variable, each classified as a
    local minimum, maximum or neither, with the function value; plus inflection candidates."""
    return sandbox.run(symwork.critical_points, expression, variable)


@tool("calculus.tangent_line", rules=SYM)
def tangent_line(expression: Expr, at: Num, variable: Var = None) -> dict:
    """Tangent line (and normal line) to y = f(x) at a point: the slope and the line's
    equation."""
    return sandbox.run(symwork.tangent_line, expression, variable, at)


@tool("calculus.gradient", rules=SYM)
def gradient(expression: Expr,
             variables: Annotated[list[str] | None, Field(max_length=8)] = None,
             at: Annotated[dict[str, str] | None, Field(max_length=8, description="Point to "
                                                        "evaluate at, e.g. {'x': '1', "
                                                        "'y': '2'}")] = None) -> dict:
    """Partial derivatives of a multivariable function: the gradient vector and the Hessian
    matrix, optionally evaluated at a point."""
    return sandbox.run(symwork.gradient, expression, variables, at)


@tool("calculus.summation", rules=SYM)
def summation(expression: Expr, lower: Num, upper: Num, variable: Var = None) -> dict:
    """Sum a series to infinity or to n in closed form: the sum of an arithmetic or geometric
    series (3 + 6 + 12 + ... for 10 terms is the sum of 3*2^k for k = 0..9), finite sums
    (sum of k^2 for k = 1..n is n(n+1)(2n+1)/6) and infinite series (sum of 1/k^2 is
    pi^2/6), with whether it converges."""
    return sandbox.run(symwork.summation, expression, variable, lower, upper)


@tool("calculus.laplace_transform", rules=SYM)
def laplace_transform(expression: Expr,
                      inverse: Annotated[bool, Field(description="Inverse transform, from s "
                                                     "back to t")] = False,
                      t: Annotated[str, Field(max_length=12)] = "t",
                      s: Annotated[str, Field(max_length=12)] = "s") -> dict:
    """Laplace transform of f(t) to F(s), or the inverse transform, as used for circuits,
    control systems and differential equations."""
    return sandbox.run(symwork.laplace, expression, inverse, t, s)


@tool("calculus.implicit_derivative", rules=SYM)
def implicit_derivative(equation: Eqn,
                        dependent: Annotated[str, Field(max_length=12)] = "y",
                        independent: Annotated[str, Field(max_length=12)] = "x") -> dict:
    """Implicit differentiation: dy/dx from an equation such as x^2 + y^2 = 25."""
    return sandbox.run(symwork.implicit_derivative, equation, dependent, independent)


# --------------------------------------------------------------------------------- numerical

@tool("numeric.find_root", rules=NUM)
def find_root(expression: Eqn, variable: Var = None,
              guess: Annotated[str | None, Field(max_length=100, description="Starting "
                                                 "point")] = None,
              lower: Annotated[str | None, Field(max_length=100, description="Bracket start: "
                                                 "the function changes sign between lower "
                                                 "and upper")] = None,
              upper: Annotated[str | None, Field(max_length=100)] = None) -> dict:
    """Numerically find a root of an equation with no algebraic solution (cos x = x,
    x e^x = 2): bracketed Brent's method when a sign-changing interval is given, else
    Newton/secant from a guess."""
    return sandbox.run(symwork.find_root, expression, variable, guess, lower, upper)


@tool("numeric.integrate", rules=NUM)
def numeric_integrate(expression: Expr, lower: Num, upper: Num, variable: Var = None,
                      digits: Annotated[int, Field(ge=5, le=50)] = 15) -> dict:
    """Numerical definite integral to a chosen number of digits (mpmath tanh-sinh
    quadrature), infinite limits allowed: the integral of e^(-x^2) from -oo to oo."""
    return sandbox.run(symwork.numeric_integrate, expression, variable, lower, upper, digits)


@tool("numeric.optimize", rules=NUM)
def optimize(expression: Expr,
             variables: Annotated[list[str] | None, Field(max_length=10)] = None,
             start: Annotated[list[str] | None, Field(max_length=10, description="Starting "
                                                      "point, one value per variable")] = None,
             lower: Annotated[str | None, Field(max_length=100, description="One variable: "
                                                "search between lower and upper")] = None,
             upper: Annotated[str | None, Field(max_length=100)] = None,
             maximize: bool = False) -> dict:
    """Numerically minimize or maximize a nonlinear function of one, two or more variables: bounded Brent
    search on an interval for one variable, Nelder-Mead from a starting point otherwise.
    Finds a local optimum."""
    return sandbox.run(symwork.minimize, expression, variables, start, lower, upper, maximize)


@tool("numeric.ode", rules=NUM)
def ode_numeric(
    equations: Annotated[dict[str, Annotated[str, Field(max_length=500)]], Field(
        min_length=1, max_length=8, description="dy/dt for each function, e.g. {'x': 'v', "
        "'v': '-x'} for a harmonic oscillator")],
    initial: Annotated[dict[str, str], Field(max_length=8, description="Value of each "
                                             "function at t_start")],
    t_end: Num,
    t_start: Num = "0",
    points: Annotated[int, Field(ge=2, le=1001, description="Output times, evenly "
                                 "spaced")] = 11,
    variable: Annotated[str, Field(max_length=12)] = "t",
) -> dict:
    """Numerically integrate a system of first-order ODEs dy/dt = f(t, y) (8th-order
    Runge-Kutta, tight tolerances): population models, oscillators, chemical kinetics.
    Write higher-order equations as systems."""
    return sandbox.run(symwork.ode_numeric, equations, initial, t_start, t_end, points,
                       variable)


# ------------------------------------------------------------------------------------- logic

@tool("logic.truth_table", rules=SYM)
def truth_table(expression: Logic) -> dict:
    """Truth table of a propositional logic formula (up to 10 variables), and whether it is a
    tautology or a contradiction."""
    return sandbox.run(symwork.truth_table, expression)


@tool("logic.simplify", rules=SYM)
def logic_simplify(expression: Logic,
                   form: Annotated[Literal["simplest", "dnf", "cnf"], Field(
                       description="dnf: OR of ANDs; cnf: AND of ORs")] = "simplest") -> dict:
    """Simplify a Boolean expression to its simplest form, disjunctive normal form (DNF) or
    conjunctive normal form (CNF), as for logic circuits or Karnaugh maps."""
    return sandbox.run(symwork.logic_simplify, expression, form)


@tool("logic.equivalent", rules=SYM)
def logic_equivalent(a: Logic, b: Logic) -> dict:
    """Check whether two logic formulas are equivalent (De Morgan, contrapositive), with an
    assignment where they differ if not."""
    return sandbox.run(symwork.logic_equivalent, a, b)


@tool("logic.satisfiable", rules=SYM)
def satisfiable(expression: Logic,
                max_models: Annotated[int, Field(ge=1, le=100)] = 10) -> dict:
    """SAT check: is there an assignment of true/false values that makes the formula true?
    Lists satisfying assignments."""
    return sandbox.run(symwork.satisfiable, expression, max_models)
