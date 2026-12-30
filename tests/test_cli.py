"""The signedtools command."""

import json
from pathlib import Path

import pytest

from signedtools import cli, mcp_config


@pytest.mark.parametrize("app", mcp_config.APPS)
def test_mcp_config_for_every_app(app, capsys):
    assert cli.main(["mcp-config", app]) == 0
    assert "https://signedtools.com/mcp" in capsys.readouterr().out


def test_mcp_config_for_one_area(capsys):
    cli.main(["mcp-config", "cursor", "--domain", "physics"])
    out = capsys.readouterr().out
    body = json.loads(out[out.index("{"):])
    assert body == {"mcpServers": {"signedtools": {"url": "https://signedtools.com/free/physics"}}}


def test_local_call_with_key_value_arguments(capsys):
    assert cli.main(["call", "math.fraction", "op=add", "a=1/3", "b=1/6", "--local"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["result"]["fraction"] == "1/2" and out["receipt"] is None


def test_local_call_with_a_json_object(capsys):
    assert cli.main(["call", "math.gcd_lcm", '{"numbers": [12, 18]}', "--local"]) == 0
    assert json.loads(capsys.readouterr().out)["result"]["gcd"] in (6, "6")


def test_errors_exit_with_a_message(capsys):
    assert cli.main(["call", "math.fraction", "op=add", "--local"]) == 2
    assert "invalid_input" in capsys.readouterr().err


def test_verify_a_saved_answer(capsys, tmp_path):
    src = Path(__file__).parent / "data" / "fraction_answer.json"
    assert cli.main(["verify", str(src)]) == 0
    bad = json.loads(src.read_text(encoding="utf-8"))
    bad["result"]["fraction"] = "2/3"
    (tmp_path / "bad.json").write_text(json.dumps(bad), encoding="utf-8")
    assert cli.main(["verify", str(tmp_path / "bad.json")]) == 1


def test_list_local_tools(capsys):
    assert cli.main(["tools", "--local"]) == 0
    assert "algebra.solve" in capsys.readouterr().out.split()
