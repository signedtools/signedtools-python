"""Run the bundled maths and physics tools on this computer, with no network.

These are the hosted service's own tools, copied unchanged (see dev/sync_core.py), so they give
the same answers. Local answers are not signed: only the hosted service holds the signing key.

The base install covers arithmetic, number theory, matrices and most physics. Some tools need
an optional library, and say which extra to install when it's missing:

    pip install "signedtools[algebra]"   # sympy: algebra, calculus, logic, the calculator
    pip install "signedtools[units]"     # pint: unit conversion
    pip install "signedtools[science]"   # numpy, scipy, periodictable: the rest
    pip install "signedtools[all]"
"""

from __future__ import annotations

from functools import cache
from typing import Any

from signedtools.errors import SignedToolsError

# Optional library -> the extra that installs it.
EXTRAS = {"sympy": "algebra", "mpmath": "algebra", "pint": "units", "numpy": "science",
          "scipy": "science", "periodictable": "science"}


@cache
def _registry() -> Any:
    from signedtools._core import registry

    registry.load_all()
    return registry


def tools() -> list[str]:
    """Names of every tool that can run locally."""
    return sorted(_registry().REGISTRY)


def has(name: str) -> bool:
    return to_dotted(name) in _registry().REGISTRY


def to_dotted(name: str) -> str:
    """Accept the REST name (math.fraction) or the MCP name (math_fraction)."""
    if "." in name:
        return name
    reg = _registry().REGISTRY
    for i, ch in enumerate(name):
        if ch == "_" and f"{name[:i]}.{name[i + 1:]}" in reg:
            return f"{name[:i]}.{name[i + 1:]}"
    return name


def describe(name: str) -> dict[str, Any]:
    """A local tool's description and input schema."""
    spec = _spec(name)
    return {"name": spec.name, "version": spec.version, "description": spec.description,
            "input_schema": spec.input_schema()}


def _spec(name: str) -> Any:
    from signedtools._core.errors import ToolError

    try:
        return _registry().get(to_dotted(name))
    except ToolError as e:
        raise SignedToolsError(e.code, f"{e.message} among the local tools") from None


def call(name: str, args: dict[str, Any] | None = None) -> Any:
    """Run a tool locally and return its answer. Raises SignedToolsError on bad input, or when
    the tool needs an optional library that isn't installed."""
    return run(name, args)[0]


def run(name: str, args: dict[str, Any] | None = None) -> tuple[Any, list[str]]:
    """call(), plus notes on any argument read under its real name (such as "read 'x1' as
    'x'"), as the hosted service gives them."""
    from signedtools._core.errors import ToolError

    spec = _spec(name)
    try:
        _, _, value, notes = _registry()._run(spec.name, dict(args or {}))
        return value, notes
    except ToolError as e:
        raise SignedToolsError(e.code, e.message) from None
    except ModuleNotFoundError as e:
        lib = (e.name or "").split(".")[0]
        if lib not in EXTRAS:
            raise
        raise SignedToolsError(
            "missing_library", f"{spec.name} needs {lib}: pip install "
            f'"signedtools[{EXTRAS[lib]}]", or call the hosted service') from None
