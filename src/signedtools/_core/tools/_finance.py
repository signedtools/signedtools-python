# Copied from the SignedTools service by dev/sync_core.py: do not edit here.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Number helpers the service's finance tools share with some local tools."""

from __future__ import annotations

from decimal import Context, Decimal, localcontext

from signedtools._core.errors import ToolError

_PREC = 50


_OUT = 20


def _ctx() -> Context:
    return Context(prec=_PREC)


def _s(d: Decimal) -> str:
    """20 significant digits, plain notation, no trailing zeros."""
    if not d.is_finite():
        raise ToolError("invalid_input", "the result is not a finite number")
    if d == 0:
        return "0"
    with localcontext(Context(prec=_OUT)):
        d = +d
    d = d.normalize(Context(prec=_PREC))
    return format(d, "f") if -30 < d.adjusted() < 30 else str(d)


def _finite(*values: Decimal) -> None:
    for v in values:
        if not v.is_finite():
            raise ToolError("invalid_input", "values must be finite numbers")
        if abs(v.adjusted()) > 100:
            raise ToolError("out_of_range", "values must be within 1e-100 to 1e100")
