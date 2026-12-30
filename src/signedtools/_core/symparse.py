# Copied from the SignedTools service by dev/sync_core.py: do not edit here.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Parse math and logic text into sympy objects without eval.

sympy's own parse_expr / sympify run eval() on the text, so they must never see user input.
This module reads the text with Python's ast module and builds sympy objects only from a short
whitelist of node types, names and functions. It also refuses numbers too large to compute
(9^9^9, 100000!) before sympy tries.

Accepted: + - * / ^ (or **) %, parentheses, decimals (exact: 0.1 is 1/10), implicit
multiplication after a number or closing bracket (2x, 3(x+1), (x+1)(x-1)), the constants pi,
e, I (imaginary unit) and oo (infinity), and the functions in FUNCS.

e, E and I are also common variable names (Young's modulus, current, moment of inertia). Inside
`with variables(names)` the names given are read as variables instead, and every time e, E or
I is read as a constant it is recorded, so the answer can say so (see constants_read).
"""

from __future__ import annotations

import ast
import keyword
import re
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import sympy as sp

from signedtools._core.errors import ToolError

MAX_LEN = 2000
MAX_DIGITS = 20_000      # largest integer result we allow a numeric power to make
MAX_FACTORIAL = 3000
NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,23}$")


def _log(x, base=None):
    return sp.log(x) if base is None else sp.log(x, base)


FUNCS: dict[str, Any] = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "cot": sp.cot, "sec": sp.sec, "csc": sp.csc,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan, "acot": sp.acot, "atan2": sp.atan2,
    "arcsin": sp.asin, "arccos": sp.acos, "arctan": sp.atan,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh, "asinh": sp.asinh, "acosh": sp.acosh,
    "atanh": sp.atanh, "exp": sp.exp, "log": _log, "ln": sp.log,
    "log10": lambda x: sp.log(x, 10), "log2": lambda x: sp.log(x, 2),
    "sqrt": sp.sqrt, "cbrt": sp.cbrt, "root": sp.root, "abs": sp.Abs, "Abs": sp.Abs,
    "sign": sp.sign, "floor": sp.floor, "ceil": sp.ceiling, "ceiling": sp.ceiling,
    "factorial": sp.factorial, "binomial": sp.binomial, "gamma": sp.gamma, "erf": sp.erf,
    "gcd": sp.gcd, "lcm": sp.lcm, "min": sp.Min, "max": sp.Max, "Min": sp.Min, "Max": sp.Max,
    "re": sp.re, "im": sp.im, "conjugate": sp.conjugate, "arg": sp.arg,
    "heaviside": sp.Heaviside, "Heaviside": sp.Heaviside,
}
CONSTS: dict[str, Any] = {"pi": sp.pi, "e": sp.E, "E": sp.E, "I": sp.I, "oo": sp.oo,
                          "inf": sp.oo, "infinity": sp.oo}
# Constants whose letters are often meant as ordinary variables.
AMBIGUOUS = {"e": "Euler's number (2.71828...)", "E": "Euler's number (2.71828...)",
             "I": "the imaginary unit (the square root of -1)"}

_as_variables: ContextVar[frozenset[str]] = ContextVar("_as_variables", default=frozenset())
_read_as_constant: ContextVar[set[str] | None] = ContextVar("_read_as_constant", default=None)


@contextmanager
def variables(names: Iterable[str]) -> Iterator[set[str]]:
    """Read the given names as variables even where they are constants (e, E, I), and collect
    the ambiguous names that were read as constants into the set this yields."""
    seen: set[str] = set()
    t1 = _as_variables.set(_as_variables.get() | {n for n in names if isinstance(n, str)})
    t2 = _read_as_constant.set(seen)
    try:
        yield seen
    finally:
        _as_variables.reset(t1)
        _read_as_constant.reset(t2)


def constants_read(seen: Iterable[str]) -> list[str]:
    """Notes for the answer: which of e, E and I were read as constants, and how to change it."""
    return [f"{n} was read as {AMBIGUOUS[n]}. If {n} is one of your variables, give it a value "
            f"or name it as a variable, or rename it (e.g. {n}1)." for n in sorted(seen)]

_BIN = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
        ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
        ast.Mod: lambda a, b: sp.Mod(a, b)}
_CMP = {ast.Lt: sp.Lt, ast.LtE: sp.Le, ast.Gt: sp.Gt, ast.GtE: sp.Ge, ast.Eq: sp.Eq,
        ast.NotEq: sp.Ne}


def _bad(msg: str) -> ToolError:
    return ToolError("parse_error", msg)


def _prepare(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise _bad("the expression is empty")
    if len(text) > MAX_LEN:
        raise ToolError("out_of_range", f"expressions are limited to {MAX_LEN} characters")
    t = text.strip()
    for a, b in (("^", "**"), ("×", "*"), ("·", "*"), ("÷", "/"), ("−", "-"), ("²", "**2"),
                 ("³", "**3"), ("π", "pi"), ("∞", "oo")):
        t = t.replace(a, b)
    t = re.sub(r"√\s*\(", "sqrt(", t)
    t = re.sub(r"√\s*([A-Za-z0-9_.]+)", r"sqrt(\1)", t)
    # Implicit multiplication: 2x, 2(x+1), 1.5pi; not 1e5 and not inside names like log10.
    t = re.sub(r"(?<![A-Za-z_\d.])(\d+(?:\.\d*)?)\s*(?![eE][+-]?\d)(?=[A-Za-z_(])", r"\1*", t)
    t = re.sub(r"\)\s*(?=[A-Za-z_\d(])", ")*", t)
    # Juxtaposition across a space: "pi r^2", "x sin(x)"; but "sin (x)" stays a call.
    def space(m):
        left = m.group(1)
        return left if left in FUNCS else left + "*"
    t = re.sub(r"([A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d*)?)\s+(?=[A-Za-z_(\d])", space, t)
    return t


class _Builder:
    def __init__(self, src: str, real: bool, logic: bool = False):
        self.src = src
        self.real = real
        self.logic = logic
        self.symbols: dict[str, sp.Symbol] = {}

    def symbol(self, name: str) -> sp.Symbol:
        if not NAME_RE.match(name) or keyword.iskeyword(name):
            raise _bad(f"{name!r} is not a usable variable name")
        if name not in self.symbols:
            self.symbols[name] = sp.Symbol(name, real=True) if self.real else sp.Symbol(name)
        return self.symbols[name]

    def build(self, node: ast.AST) -> Any:
        method = getattr(self, "n_" + type(node).__name__, None)
        if method is None:
            raise _bad(f"unsupported syntax: {type(node).__name__}")
        return method(node)

    def n_Expression(self, node):
        return self.build(node.body)

    def n_Constant(self, node):
        v = node.value
        if self.logic and isinstance(v, bool):
            return sp.true if v else sp.false
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise _bad(f"unsupported constant {v!r}; write the imaginary unit as I")
        if isinstance(v, int):
            if v.bit_length() > MAX_DIGITS * 3.33:
                raise ToolError("out_of_range", "number too large")
            return sp.Integer(v)
        seg = ast.get_source_segment(self.src, node) or repr(v)
        return sp.Rational(seg)

    def n_Name(self, node):
        name = node.id
        if self.logic:
            if name in ("True", "true"):
                return sp.true
            if name in ("False", "false"):
                return sp.false
            return self.symbol(name)
        if name in CONSTS and name not in _as_variables.get():
            seen = _read_as_constant.get()
            if seen is not None and name in AMBIGUOUS:
                seen.add(name)
            return CONSTS[name]
        if name in FUNCS:
            raise _bad(f"{name} is a function; write {name}(...)")
        return self.symbol(name)

    def n_UnaryOp(self, node):
        v = self.build(node.operand)
        if isinstance(node.op, ast.USub) and not self.logic:
            return -v
        if isinstance(node.op, ast.UAdd) and not self.logic:
            return v
        if isinstance(node.op, (ast.Not, ast.Invert)) and self.logic:
            return sp.Not(v)
        raise _bad(f"unsupported operator {type(node.op).__name__}")

    def n_BinOp(self, node):
        a, b = self.build(node.left), self.build(node.right)
        op = type(node.op)
        if self.logic:
            if op is ast.BitAnd:
                return sp.And(a, b)
            if op is ast.BitOr:
                return sp.Or(a, b)
            if op is ast.BitXor:
                return sp.Xor(a, b)
            if op is ast.RShift:
                return sp.Implies(a, b)
            raise _bad(f"unsupported logic operator {op.__name__}")
        if op is ast.Pow:
            return _power(a, b)
        if op in _BIN:
            return _BIN[op](a, b)
        raise _bad(f"unsupported operator {op.__name__}")

    def n_BoolOp(self, node):
        if not self.logic:
            raise _bad("and/or are only for logic expressions")
        vals = [self.build(v) for v in node.values]
        return sp.And(*vals) if isinstance(node.op, ast.And) else sp.Or(*vals)

    def n_Compare(self, node):
        if len(node.ops) != 1:
            raise _bad("use one comparison at a time")
        a, b = self.build(node.left), self.build(node.comparators[0])
        op = type(node.ops[0])
        if self.logic:
            if op is ast.Eq:
                return sp.Equivalent(a, b)
            if op is ast.NotEq:
                return sp.Xor(a, b)
            raise _bad("unsupported comparison in a logic expression")
        if op not in _CMP:
            raise _bad("unsupported comparison")
        return _CMP[op](a, b, evaluate=False) if op in (ast.Eq, ast.NotEq) else _CMP[op](a, b)

    def n_Call(self, node):
        if self.logic or not isinstance(node.func, ast.Name) or node.keywords:
            raise _bad("unsupported function call")
        name = node.func.id
        if name not in FUNCS:
            raise _bad(f"unknown function {name!r}; supported: {', '.join(sorted(FUNCS))}")
        args = [self.build(a) for a in node.args]
        if name == "factorial" and args and args[0].is_Integer and args[0] > MAX_FACTORIAL:
            raise ToolError("out_of_range", f"factorial is limited to n <= {MAX_FACTORIAL}")
        try:
            return FUNCS[name](*args)
        except TypeError:
            raise _bad(f"wrong number of arguments for {name}") from None


def _power(a, b):
    if a.is_Number and b.is_Number and b.is_Rational and abs(b) > 1:
        size = abs(b) * sp.log(abs(a), 10) if a not in (0, 1, -1) and a.is_finite else sp.Integer(0)
        if size.is_finite and size > MAX_DIGITS:
            raise ToolError("out_of_range", "that power has too many digits to compute")
    if a.is_Integer and a not in (0, 1, -1) and b.is_Number and b.is_Integer and abs(b) > \
            MAX_DIGITS * 4:
        raise ToolError("out_of_range", "exponent too large")
    return a ** b


def _parse(text: str, real: bool, logic: bool = False) -> tuple[Any, dict[str, sp.Symbol]]:
    src = _prepare(text)
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError as e:
        raise _bad(f"could not read the expression near character {e.offset}") from None
    b = _Builder(src, real, logic)
    return b.build(tree), b.symbols


def parse(text: str, real: bool = False) -> Any:
    """An expression (no '=')."""
    if re.search(r"(?<![<>!=])=(?!=)", text or ""):
        raise _bad("this takes an expression, not an equation")
    return _parse(text, real)[0]


def parse_equation(text: str, real: bool = False) -> Any:
    """'lhs = rhs' (or a bare expression meaning '= 0'), returned as lhs - rhs."""
    parts = re.split(r"(?<![<>!=])==?(?!=)", text or "")
    if len(parts) == 1:
        return parse(text, real)
    if len(parts) != 2:
        raise _bad("an equation has exactly one '='")
    return parse(parts[0], real) - parse(parts[1], real)


def parse_relation(text: str, real: bool = True) -> Any:
    rel = _parse(text, real)[0]
    if not isinstance(rel, sp.core.relational.Relational):
        raise _bad("expected an inequality such as 'x^2 - 4 > 0'")
    return rel


_LOGIC_TOKEN = re.compile(r"\s*(<->|<=>|->|=>|&&|\|\||[()~!&|^\u00ac\u2227\u2228\u2192\u2194\u2295]|"
                          r"[A-Za-z][A-Za-z0-9_]*)")
_LOGIC_OPS = {"not": "not", "~": "not", "!": "not", "\u00ac": "not",
              "and": "and", "&": "and", "&&": "and", "\u2227": "and",
              "xor": "xor", "^": "xor", "\u2295": "xor",
              "or": "or", "|": "or", "||": "or", "\u2228": "or",
              "implies": "imp", "->": "imp", "=>": "imp", "\u2192": "imp",
              "iff": "iff", "<->": "iff", "<=>": "iff", "\u2194": "iff"}
# binding power: iff < implies < or < xor < and < not
_LOGIC_BP = {"iff": 1, "imp": 2, "or": 3, "xor": 4, "and": 5}


def parse_logic(text: str) -> Any:
    """Propositional logic: not/~/!, and/&, xor/^, or/|, ->/implies, <->/iff, True, False.
    Precedence is not > and > xor > or > implies > iff; implies groups to the right."""
    if not isinstance(text, str) or not text.strip():
        raise _bad("the expression is empty")
    if len(text) > MAX_LEN:
        raise ToolError("out_of_range", f"expressions are limited to {MAX_LEN} characters")
    toks, pos, src = [], 0, text.rstrip()
    while pos < len(src):
        m = _LOGIC_TOKEN.match(src, pos)
        if not m:
            raise _bad(f"could not read the expression near character {pos + 1}")
        tok = m.group(1)
        toks.append(_LOGIC_OPS.get(tok.lower(), tok) if tok.lower() in _LOGIC_OPS else tok)
        pos = m.end()
    symbols: dict[str, sp.Symbol] = {}
    i = 0

    def peek():
        return toks[i] if i < len(toks) else None

    def atom():
        nonlocal i
        t = peek()
        if t is None:
            raise _bad("the expression ends too early")
        i += 1
        if t == "not":
            return sp.Not(atom())
        if t == "(":
            v = expr(0)
            if peek() != ")":
                raise _bad("missing ')'")
            i += 1
            return v
        if t in _LOGIC_BP or t == ")":
            raise _bad(f"unexpected {t!r}")
        if t.lower() == "true":
            return sp.true
        if t.lower() == "false":
            return sp.false
        if not NAME_RE.match(t) or keyword.iskeyword(t):
            raise _bad(f"{t!r} is not a usable variable name")
        return symbols.setdefault(t, sp.Symbol(t))

    def expr(min_bp):
        nonlocal i
        left = atom()
        while (op := peek()) in _LOGIC_BP and _LOGIC_BP[op] > min_bp:
            i += 1
            right = expr(_LOGIC_BP[op] - 1 if op == "imp" else _LOGIC_BP[op])
            left = {"and": sp.And, "or": sp.Or, "xor": sp.Xor, "imp": sp.Implies,
                    "iff": sp.Equivalent}[op](left, right)
        return left

    out = expr(0)
    if i != len(toks):
        raise _bad(f"unexpected {toks[i]!r}")
    return out


def pick_variable(expr: Any, variable: str | None) -> sp.Symbol:
    syms = sorted(expr.free_symbols, key=lambda s: s.name)
    if variable:
        if not NAME_RE.match(variable):
            raise _bad(f"{variable!r} is not a usable variable name")
        for s in syms:
            if s.name == variable:
                return s
        return sp.Symbol(variable, **({"real": True} if syms and syms[0].is_real else {}))
    if len(syms) == 1:
        return syms[0]
    if not syms:
        return sp.Symbol("x")
    raise ToolError("invalid_input", "the expression has several variables ("
                    + ", ".join(s.name for s in syms) + "); say which one with 'variable'")
