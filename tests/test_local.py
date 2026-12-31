"""Running tools locally: names, results, errors, and the e/E/I rule for formulas."""

import sys
from fractions import Fraction

import pytest

from signedtools import Client, local
from signedtools.errors import SignedToolsError


def test_local_tools_cover_maths_physics_algebra_and_calculus():
    names = local.tools()
    for prefix in ("math.", "physics.", "algebra.", "calculus.", "science.", "units."):
        assert any(n.startswith(prefix) for n in names), prefix
    assert len(names) >= 140


def test_rest_and_mcp_names_both_work():
    assert local.to_dotted("math_fraction") == "math.fraction"
    assert local.to_dotted("math_number_theory") == "math.number_theory"
    assert local.has("physics_projectile") and not local.has("finance.loan_payment")


def test_the_second_algebra_batch_runs_locally():
    names = local.tools()
    for n in ("algebra.complex_number", "algebra.conic_section", "algebra.function_analysis",
              "algebra.binomial_expansion", "algebra.polynomial_analysis",
              "algebra.polynomial_from_roots", "algebra.vector_space", "algebra.permutation"):
        assert n in names, n
    assert local.call("algebra.permutation", {"permutation": "(1 2 3)(4 5)"})["order"] == 6
    pytest.importorskip("sympy")
    circle = local.call("algebra.conic_section", {"equation": "x^2 + y^2 - 4x + 6y = 3"})
    assert circle["center"] == ["2", "-3"] and circle["radius"] == "4"
    z = local.call("algebra.complex_number", {"number": "(3 + 4i)/(1 - 2i)"})
    assert z["standard_form"] == "-1 + 2*i"


def test_local_call_returns_an_unsigned_result():
    r = Client(local=True).call("math.fraction", op="add", a="1/3", b="1/6")
    assert r["fraction"] == "1/2" and r.local and not r.signed and not r.verify()


def test_auto_uses_the_local_copy_without_network():
    r = Client("http://127.0.0.1:9", local="auto").call("math_gcd_lcm", numbers=[12, 18])
    assert r.tool == "math.gcd_lcm" and r.local


def test_bad_input_says_what_to_fix():
    with pytest.raises(SignedToolsError) as e:
        local.call("math.fraction", {"op": "add", "a": "1/3"})
    assert e.value.code == "invalid_input" and "b" in e.value.message


def test_other_spellings_are_read_and_noted():
    r = Client(local=True).call("math.fraction", {"Op": "add", "A": "1/3", "B": "1/6"})
    assert r["fraction"] == "1/2"
    assert "read 'Op' as 'op'" in r.notes and len(r.notes) == 3


def test_an_unknown_input_gets_a_suggestion():
    with pytest.raises(SignedToolsError) as e:
        local.call("math.gcd_lcm", {"number": [12, 18]})
    assert "did you mean 'numbers'" in e.value.message and " takes: " in e.value.message


def test_unknown_local_tool():
    with pytest.raises(SignedToolsError) as e:
        local.call("finance.loan_payment", {})
    assert e.value.code == "unknown_tool"


def test_many_term_formula_with_e_as_a_variable():
    out = local.call("algebra.evaluate", {
        "expression": "a*x^3 + b*x^2*y - c*x*y^2 + d*y^3 + e*x*z - f*y*z + g*z^2 + h*x + k*y"
                      " - m*z + 7",
        "values": {"a": "2.5", "b": "-1/3", "c": "4", "d": "0.125", "e": "6", "f": "-2",
                   "g": "3", "h": "-9", "k": "11", "m": "5", "x": "1.2", "y": "-0.7", "z": "3"}})
    assert Fraction(out["result"]) == Fraction(161289, 8000) and "constants" not in out


def test_constants_are_reported():
    out = local.call("algebra.solve", {"equation": "P = pi^2*E*I/(K*L)^2", "variable": "L"})
    assert any("E was read as Euler's number" in n for n in out["constants"])


def test_expand_a_many_term_polynomial():
    out = local.call("algebra.expand", {"expression": "(x + 2y - 3z + 1)^5"})
    assert out["result"].count("*") > 100 and "x**5" in out["result"]


def test_derivative_and_integral():
    assert local.call("calculus.derivative", {"expression": "x^3", "variable": "x"})[
        "derivative"] == "3*x**2"
    out = local.call("calculus.integral", {"expression": "2x", "variable": "x", "lower": "0",
                                           "upper": "3"})
    assert out["value"] == "9"


def test_missing_library_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "pint", None)
    with pytest.raises(SignedToolsError) as e:
        local.call("units.convert", {"value": "1", "from_unit": "mile", "to_unit": "km"})
    assert e.value.code == "missing_library" and "signedtools[units]" in e.value.message
