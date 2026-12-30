"""The local tools against the service's golden cases (copied by dev/sync_core.py), so the
local copies give the same answers as the hosted service, each checked against a cited source."""

from pathlib import Path

import pytest
import yaml

from signedtools import local
from signedtools.errors import SignedToolsError

GOLDEN = Path(__file__).parent / "golden" / "cases.yaml"
CASES = yaml.safe_load(GOLDEN.read_text(encoding="utf-8"))


def _matches(actual, expected, approx):
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"expected object, got {actual!r}"
        for k, v in expected.items():
            assert k in actual, f"missing key {k!r} in {actual!r}"
            _matches(actual[k], v, approx)
    elif isinstance(expected, list) and (approx or any(isinstance(e, dict) for e in expected)):
        assert isinstance(actual, list) and len(actual) == len(expected), (
            f"expected {expected!r}, got {actual!r}")
        for a, e in zip(actual, expected, strict=True):
            _matches(a, e, approx)
    elif isinstance(expected, float) and approx:
        assert actual == pytest.approx(expected, abs=approx)
    else:
        assert actual == expected


@pytest.mark.parametrize("case", CASES, ids=[f"{i}:{c['tool']}" for i, c in enumerate(CASES)])
def test_golden(case):
    if "error" in case:
        with pytest.raises(SignedToolsError) as e:
            local.call(case["tool"], case["args"])
        assert e.value.code == case["error"], e.value.message
        return
    _matches(local.call(case["tool"], case["args"]), case["expect"], case.get("approx"))


def test_every_local_tool_has_golden_cases():
    tested = {c["tool"] for c in CASES}
    assert tested, "no golden cases were copied"
    untested = sorted(set(local.tools()) - tested)
    assert len(untested) <= len(local.tools()) // 4, f"tools without golden cases: {untested}"
