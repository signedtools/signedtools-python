"""The `signedtools` command.

    signedtools mcp-config cursor             # connect an AI app to the MCP server
    signedtools search "is this number prime"
    signedtools call math.fraction op=add a=1/3 b=1/6
    signedtools call algebra.solve '{"equation": "x^2 = 2x + 3"}' --local
    signedtools verify answer.json            # check a saved answer's receipt offline
    signedtools tools --local                 # tools that run on this computer
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from signedtools import local, mcp_config, receipts
from signedtools.client import Client
from signedtools.errors import SignedToolsError


def _args(items: list[str]) -> dict[str, Any]:
    """Tool arguments from one JSON object, or key=value pairs (values are JSON when they
    parse, text otherwise)."""
    if len(items) == 1 and items[0].lstrip().startswith("{"):
        return json.loads(items[0])
    out: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise SignedToolsError("invalid_input", f"expected key=value, got {item!r}")
        key, value = item.split("=", 1)
        try:
            out[key] = json.loads(value)
        except ValueError:
            out[key] = value
    return out


def _print(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="signedtools", description="Exact, signed answers from "
                                "SignedTools: search and call tools, check receipts, set up MCP.")
    p.add_argument("--url", help="service URL (default: SIGNEDTOOLS_URL or signedtools.com)")
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mcp-config", help="show how to connect an AI app")
    m.add_argument("app", choices=mcp_config.APPS)
    m.add_argument("--domain", help="one area's tools only, e.g. physics")
    s = sub.add_parser("search", help="find tools for a question in plain words")
    s.add_argument("query", nargs="+")
    s.add_argument("-n", type=int, default=10)
    c = sub.add_parser("call", help="run a tool")
    c.add_argument("tool")
    c.add_argument("args", nargs="*", help="a JSON object, or key=value pairs")
    c.add_argument("--local", action="store_true", help="run the bundled copy, no network")
    v = sub.add_parser("verify", help="check a saved answer's receipt offline")
    v.add_argument("file", help='JSON with "result" and "receipt", as `call` prints')
    t = sub.add_parser("tools", help="list tools")
    t.add_argument("--local", action="store_true", help="only those that run on this computer")
    d = sub.add_parser("describe", help="a tool's description and inputs")
    d.add_argument("tool")
    d.add_argument("--local", action="store_true")
    a = p.parse_args(argv)
    client = Client(a.url)
    try:
        if a.cmd == "mcp-config":
            print(mcp_config.snippet(a.app, client.base_url, a.domain), end="")
        elif a.cmd == "search":
            for hit in client.search(" ".join(a.query), a.n):
                print(hit["name"])
        elif a.cmd == "call":
            _print(client.call(a.tool, _args(a.args), local=a.local).to_dict())
        elif a.cmd == "verify":
            out = receipts.check(json.loads(Path(a.file).read_text(encoding="utf-8")))
            _print(out)
            return 0 if out["valid"] else 1
        elif a.cmd == "tools":
            for name in (local.tools() if a.local else [t["name"] for t in client.tools()]):
                print(name)
        elif a.cmd == "describe":
            _print(local.describe(a.tool) if a.local else client.describe(a.tool))
    except SignedToolsError as e:
        print(f"error: {e.message} ({e.code})", file=sys.stderr)
        return 2
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
