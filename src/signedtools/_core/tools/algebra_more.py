# Copied from the SignedTools service by dev/sync_core.py: do not edit here.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""More exact algebra: complex numbers, analysing and combining functions, binomial terms, conic
sections, facts about a polynomial's roots, polynomials from their roots, exact vector spaces
and permutations.

The sympy work runs in sandboxed workers (signedtools._core.algwork via signedtools._core.sandbox); permutations are
plain Python.
"""

from __future__ import annotations

import math
import re
from typing import Annotated, Literal

from pydantic import Field

from signedtools._core import sandbox
from signedtools._core.errors import ToolError
from signedtools._core.lazy import lazy
from signedtools._core.registry import tool
from signedtools._core.tools.symbolic import SYM, Expr, Var

algwork = lazy("signedtools._core.algwork")

Cell = str | int | float
Rows = Annotated[list[list[Cell]], Field(min_length=1, max_length=10, description=(
    "Matrix as a list of rows, e.g. [[1, 2], [3, 4]]; entries may be exact like '1/2' or "
    "'sqrt(2)'"))]
Vecs = Annotated[list[list[Cell]], Field(min_length=1, max_length=10, description=(
    "Vectors, each a list of entries, e.g. [[1, 0, 1], [0, 1, 1]]"))]
Point = Annotated[list[Cell], Field(min_length=2, max_length=2)]


@tool("algebra.complex_number", rules=SYM)
def complex_number(
    number: Annotated[str, Field(min_length=1, max_length=500, description=(
        "A complex number or arithmetic on them, with i (or j) as the imaginary unit: "
        "'3 + 4i', '(2 - 3i)(1 + i)', '(3 + 4i)/(1 - 2i)', '2*exp(i*pi/3)', "
        "'5*(cos(pi/6) + i*sin(pi/6))'"))],
    roots: Annotated[int | None, Field(ge=2, le=24, description=(
        "Also find the n complex nth roots, e.g. 3 for the cube roots"))] = None,
    power: Annotated[str | None, Field(max_length=50, description=(
        "Also raise the number to this power by De Moivre's theorem, e.g. '8'"))] = None,
) -> dict:
    """Complex number calculator: add, multiply and divide complex numbers (a + bi) exactly and
    give the result in standard form, with its modulus (absolute value), argument (angle, in
    radians and degrees), polar form r(cos θ + i sin θ), exponential form r e^(iθ), conjugate
    and reciprocal. Optionally the nth roots (roots of unity for 1) and powers by De Moivre's
    theorem: (1 + i)^8 = 16; the cube roots of 8 are 2 and -1 ± √3 i."""
    return sandbox.run(algwork.complex_number, number, roots, power)


@tool("algebra.function_analysis", rules=SYM)
def function_analysis(function: Expr, variable: Var = None) -> dict:
    """Analyse a function y = f(x) without plotting it: its domain and range, x-intercepts
    (zeros) and y-intercept, vertical asymptotes and holes (removable discontinuities),
    horizontal and slant (oblique) asymptotes, end behaviour (limits as x goes to ±infinity),
    whether it is even, odd or neither, and its period. For a rational function such as
    (2x^2 + 3)/(x^2 - 4): domain all x except ±2, asymptotes x = ±2 and y = 2."""
    return sandbox.run(algwork.function_analysis, function, variable)


@tool("algebra.function_operations", rules=SYM)
def function_operations(
    f: Annotated[str, Field(min_length=1, max_length=1000, description="f(x), e.g. '2x + 3'")],
    g: Annotated[str | None, Field(max_length=1000, description="g(x), for composition and "
                                   "combining, e.g. 'x^2'")] = None,
    operation: Annotated[Literal["all", "inverse", "compose", "difference_quotient", "combine"],
                         Field(description=(
                             "inverse: f^-1(x); compose: f(g(x)), g(f(x)) and f(f(x)); "
                             "difference_quotient: (f(x + h) - f(x))/h; combine: f + g, f - g, "
                             "f*g, f/g; all: every one that applies"))] = "all",
    at: Annotated[str | None, Field(max_length=200, description=(
        "Also evaluate each result at this x, e.g. '2' for f(g(2))"))] = None,
    variable: Var = None,
) -> dict:
    """Operations on functions: the inverse function f^-1(x) (solving y = f(x) for x, with
    a check, and the branches when f is not one-to-one), composition of functions f(g(x)) and
    g(f(x)), the difference quotient (f(x + h) - f(x))/h simplified, and the sum, difference,
    product and quotient of two functions, optionally evaluated at a point. The inverse of
    (2x + 1)/(x - 3) is (3x + 1)/(x - 2)."""
    return sandbox.run(algwork.function_operations, f, g, operation, at, variable)


@tool("algebra.binomial_expansion", rules=SYM)
def binomial_expansion(
    expression: Annotated[str, Field(min_length=3, max_length=500, description=(
        "A binomial to a whole-number power, e.g. '(2x - 1)^7', '(x + 1/x)^6', "
        "'(2a + 3b)^5'"))],
    coefficient_of_power: Annotated[int | None, Field(ge=-4000, le=4000, description=(
        "Find the coefficient of variable^k: 3 for the x^3 term, 0 for the constant term "
        "(the term independent of x)"))] = None,
    term: Annotated[int | None, Field(ge=1, le=2001, description=(
        "Find the kth term, counting from 1 (the (r + 1)th term has r = k - 1)"))] = None,
    variable: Var = None,
) -> dict:
    """Binomial theorem: expand (a + b)^n, and find one term without expanding: the coefficient
    of x^k, the constant term (term independent of x), the kth term, the middle term(s), the
    general term C(n, r) a^(n-r) b^r, Pascal's triangle row of binomial coefficients and the
    sum of coefficients. The coefficient of x^3 in (2x - 1)^7 is 280; the constant term of
    (x + 1/x)^6 is 20."""
    return sandbox.run(algwork.binomial_expansion, expression, variable, coefficient_of_power,
                       term)


@tool("algebra.conic_section", rules=SYM)
def conic_section(
    equation: Annotated[str, Field(min_length=3, max_length=1000, description=(
        "A quadratic equation in x and y, e.g. 'x^2 + y^2 - 4x + 6y = 3', "
        "'9x^2 + 4y^2 - 36x + 8y + 4 = 0', 'y = x^2 - 4x + 1', 'xy = 1'"))],
    variables: Annotated[list[str] | None, Field(max_length=2, description=(
        "The two variables, horizontal first; x and y by default"))] = None,
) -> dict:
    """Find the center and radius of a circle from its equation, and identify any conic section
    Ax^2 + Bxy + Cy^2 + Dx + Ey + F = 0: circle, ellipse, parabola or hyperbola (or
    degenerate), by the discriminant. Gives the standard form by completing the square, the
    vertices, foci, axes and eccentricity of an ellipse, the vertex, focus, directrix and axis of a
    parabola, the asymptotes of a hyperbola, and the rotation angle when there is an xy term.
    x^2 + y^2 - 4x + 6y = 3 is a circle with center (2, -3) and radius 4."""
    return sandbox.run(algwork.conic_section, equation, variables)


@tool("algebra.polynomial_analysis", rules=SYM)
def polynomial_analysis(polynomial: Expr, variable: Var = None) -> dict:
    """Facts about a polynomial's roots without solving it: Descartes' rule of signs (possible
    numbers of positive and negative real roots), the rational root theorem (every possible
    rational zero p/q and which are actual roots), Vieta's formulas (sum and product of the roots and the
    other symmetric sums), the discriminant, how many real and complex roots it has, a bound
    on the roots, and end behaviour. For 2x^3 - 3x^2 - 11x + 6: candidates ±1, ±2, ±3, ±6,
    ±1/2, ±3/2; rational roots -2, 1/2 and 3."""
    return sandbox.run(algwork.polynomial_analysis, polynomial, variable)


@tool("algebra.polynomial_from_roots", rules=SYM)
def polynomial_from_roots(
    roots: Annotated[list[Cell], Field(min_length=1, max_length=20, description=(
        "The zeros; repeat one for multiplicity. Exact values allowed: '1/2', 'sqrt(2)', "
        "'3 + 2i'"))],
    leading_coefficient: Annotated[str | None, Field(max_length=100, description=(
        "Leading coefficient; 1 by default"))] = None,
    through: Annotated[Point | None, Field(description=(
        "A point [x, y] on the curve, which fixes the leading coefficient"))]
    = None,
    coefficients: Annotated[Literal["any", "real", "rational", "integer"], Field(description=(
        "real: add the conjugate of each complex root; rational: add the conjugates of "
        "irrational and complex roots too (the smallest polynomial with rational "
        "coefficients); "
        "integer: as rational, scaled to whole-number coefficients"))] = "any",
    variable: Annotated[str, Field(max_length=24)] = "x",
) -> dict:
    """Write the polynomial that has the given roots (zeros): multiply out (x - r1)(x - r2)...,
    with multiplicities, a chosen leading coefficient or a point it passes through, and, if
    asked, the conjugate roots that real, rational or integer coefficients require. Roots 2
    and 3 + i with real coefficients give x^3 - 8x^2 + 22x - 20; roots 1/2 and -3 with integer
    coefficients give 2x^2 + 5x - 3."""
    return sandbox.run(algwork.polynomial_from_roots, [str(r) for r in roots],
                       leading_coefficient,
                       [str(v) for v in through] if through is not None else None,
                       coefficients, variable)


@tool("algebra.vector_space", rules=SYM)
def vector_space(
    operation: Annotated[Literal["null_space", "column_space", "row_space", "left_null_space",
                                 "independence", "span", "gram_schmidt",
                                 "orthogonal_complement", "cramer", "kronecker"], Field(
        description=(
            "null_space (kernel), column_space (range, image), row_space, left_null_space: "
            "of matrix; independence, span (is b a combination?), gram_schmidt, "
            "orthogonal_complement: of vectors; cramer: solve matrix x = b by Cramer's rule; "
            "kronecker: matrix ⊗ b"))],
    matrix: Annotated[Rows | None, Field(description=(
        "The matrix, for the matrix operations, cramer and kronecker"))] = None,
    vectors: Annotated[Vecs | None, Field(description=(
        "The vectors, for independence, span, gram_schmidt and orthogonal_complement"))] = None,
    b: Annotated[list[Cell] | list[list[Cell]] | None, Field(max_length=10, description=(
        "span: the vector to test; cramer: the right-hand side; kronecker: the second "
        "matrix"))] = None,
) -> dict:
    """Exact linear algebra on vector spaces, with fractions and square roots kept exact: a
    basis for the null space (kernel) of a matrix or linear map with the rank and nullity,
    the column space, row space and left null space; whether vectors are linearly
    independent (and the dependency if not); whether a vector is in their span and with
    what coefficients; Gram-Schmidt orthogonalization into an orthonormal basis; the
    orthogonal complement; Cramer's rule with each determinant; and the Kronecker (tensor)
    product. For decimals, SVD and QR use numeric.matrix_decompose."""
    return sandbox.run(algwork.vector_space, operation,
                       [[str(v) for v in r] for r in matrix] if matrix else None,
                       [[str(v) for v in r] for r in vectors] if vectors else None,
                       b)


# ------------------------------------------------------------------------------ permutations

def _read_perm(p: list[int] | str, size: int | None) -> tuple[list[int], int]:
    """A permutation as images of 0..n-1, and the base (0 or 1) it was written in."""
    if isinstance(p, str) and "(" in p:
        cycles = re.findall(r"\(([^()]*)\)", p)
        if re.sub(r"\(([^()]*)\)", "", p).strip(" ∘*·"):
            raise ToolError("invalid_input", "write cycles like '(1 2 3)(4 5)'")
        nums = [[int(t) for t in re.split(r"[\s,]+", c.strip()) if t] for c in cycles]
        flat = [v for c in nums for v in c]
        if len(flat) != len(set(flat)):
            raise ToolError("invalid_input", "a number appears in two cycles; compose them "
                            "with 'other' instead")
        base = 0 if 0 in flat else 1
        n = max([size or 0] + [v + 1 - base for v in flat] + [0])
        img = list(range(n))
        for c in nums:
            for i, v in enumerate(c):
                img[v - base] = c[(i + 1) % len(c)] - base
        return img, base
    if isinstance(p, str):
        p = [int(t) for t in re.split(r"[\s,\[\]]+", p) if t]
    if not p:
        raise ToolError("invalid_input", "the permutation is empty")
    base = 0 if 0 in p else 1
    img = [v - base for v in p]
    if sorted(img) != list(range(len(img))):
        raise ToolError("invalid_input", f"[{', '.join(map(str, p))}] is not a permutation: "
                        f"it must list each of {base}..{len(p) - 1 + base} once")
    if size and size > len(img):
        img += list(range(len(img), size))
    return img, base


def _cycles(img: list[int]) -> list[list[int]]:
    seen, out = set(), []
    for s in range(len(img)):
        if s in seen:
            continue
        c, i = [], s
        while i not in seen:
            seen.add(i)
            c.append(i)
            i = img[i]
        out.append(c)
    return out


def _cycle_text(cs: list[list[int]], base: int) -> str:
    text = "".join("(" + " ".join(str(v + base) for v in c) + ")" for c in cs if len(c) > 1)
    return text or "()"


def _describe(img: list[int], base: int) -> dict:
    n = len(img)
    cs = _cycles(img)
    inv = [0] * n
    for i, v in enumerate(img):
        inv[v] = i
    inversions = sum(1 for i in range(n) for j in range(i + 1, n) if img[i] > img[j])
    order = math.lcm(*[len(c) for c in cs]) if cs else 1
    transp = [(c[0] + base, c[k] + base) for c in cs if len(c) > 1
              for k in range(len(c) - 1, 0, -1)]
    # lexicographic rank via the Lehmer code
    rank, rest = 0, list(range(n))
    for i, v in enumerate(img):
        k = rest.index(v)
        rank += k * math.factorial(n - 1 - i)
        rest.pop(k)
    return {
        "one_line": [v + base for v in img],
        "cycles": _cycle_text(cs, base),
        "cycle_type": sorted((len(c) for c in cs), reverse=True),
        "order": order,
        "inversions": inversions,
        "parity": "even" if (n - len(cs)) % 2 == 0 else "odd",
        "sign": 1 if (n - len(cs)) % 2 == 0 else -1,
        "transpositions": "".join(f"({a} {b})" for a, b in transp) or "()",
        "transposition_count": len(transp),
        "fixed_points": [i + base for i in range(n) if img[i] == i],
        "inverse": {"one_line": [v + base for v in inv], "cycles": _cycle_text(_cycles(inv), base)},
        "lexicographic_rank": rank + 1,
        "derangement": all(img[i] != i for i in range(n)),
    }


@tool("algebra.permutation")
def permutation(
    permutation: Annotated[list[int] | str, Field(description=(
        "In one-line notation, the images of 1..n, e.g. [3, 1, 2]; or in cycle notation as "
        "text, e.g. '(1 3 2)(4 5)'. Numbers may start from 0 instead of 1"))],
    other: Annotated[list[int] | str | None, Field(description=(
        "A second permutation, to compose with the first"))] = None,
    power: Annotated[int | None, Field(ge=-10**9, le=10**9, description=(
        "Also raise the permutation to this power"))] = None,
    size: Annotated[int | None, Field(ge=1, le=1000, description=(
        "n, when cycle notation leaves out fixed points at the end"))] = None,
) -> dict:
    """Permutations in group theory: convert between one-line and cycle notation, and give
    the cycle type, order (the lcm of the cycle lengths), parity and sign (even or odd), the
    number of inversions, a product of transpositions, fixed points, the inverse, the rank in
    lexicographic order, the composition of two permutations (p∘q applies q first) and
    powers. (1 2 3)(4 5) has order 6 and is odd. Counting permutations (nPr) is
    math.combinatorics."""
    img, base = _read_perm(permutation, size)
    if len(img) > 1000:
        raise ToolError("out_of_range", "permutations of at most 1000 elements")
    out: dict = {"n": len(img), "starts_at": base, **_describe(img, base)}
    if other is not None:
        q, qbase = _read_perm(other, size)
        n = max(len(img), len(q))
        p_ = img + list(range(len(img), n))
        q_ = q + list(range(len(q), n))
        pq = [p_[q_[i]] for i in range(n)]
        qp = [q_[p_[i]] for i in range(n)]
        out["other"] = {"one_line": [v + base for v in q_], "cycles": _cycle_text(_cycles(q_), base)}
        out["p_after_q"] = {"rule": "(p∘q)(i) = p(q(i)): apply the other first",
                            **{k: v for k, v in _describe(pq, base).items()
                               if k in ("one_line", "cycles", "order", "parity")}}
        out["q_after_p"] = {"rule": "(q∘p)(i) = q(p(i)): apply this permutation first",
                            **{k: v for k, v in _describe(qp, base).items()
                               if k in ("one_line", "cycles", "order", "parity")}}
        out["commute"] = pq == qp
    if power is not None:
        res = list(range(len(img)))
        for c in _cycles(img):
            k = power % len(c)
            for i, v in enumerate(c):
                res[v] = c[(i + k) % len(c)]
        out["power"] = {"exponent": power, "one_line": [v + base for v in res],
                        "cycles": _cycle_text(_cycles(res), base)}
    return out
