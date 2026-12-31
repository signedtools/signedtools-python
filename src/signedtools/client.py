"""The client for the hosted SignedTools service (https://signedtools.com).

    from signedtools import Client

    st = Client()
    st.search("how much house can I afford")          # find tools in plain words
    r = st.call("finance.loan_payment", principal="350000", annual_rate="0.065", years="30")
    r["payment_rounded"]                               # '2212.24'
    r.verify()                                         # checks the signed receipt offline

Every hosted answer comes with a signed receipt. Pass local=True to run a bundled tool on
this computer instead (no network, no receipt), or local="auto" to use the local copy when
there is one and the service otherwise.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from signedtools import local as _local
from signedtools import receipts
from signedtools.errors import SignedToolsError

DEFAULT_URL = "https://signedtools.com"
Local = bool | Literal["auto"]


def _version() -> str:
    from signedtools import __version__

    return __version__


@dataclass
class Result(Mapping[str, Any]):
    """A tool's answer. Reads like the answer itself (r["payment"]), and carries its receipt
    when it came from the hosted service."""

    tool: str
    value: Any
    receipt: dict[str, Any] | None = None
    args: dict[str, Any] = field(default_factory=dict)
    # what the tool read differently from what was sent, such as "read 'amount' as
    # 'principal'", or a warning such as a rate sent as a percent
    notes: list[str] = field(default_factory=list)

    @property
    def signed(self) -> bool:
        return self.receipt is not None

    @property
    def local(self) -> bool:
        return self.receipt is None

    def verify(self) -> bool:
        """Whether the receipt's signature is valid and was issued for this answer (offline)."""
        return bool(receipts.check(self)["valid"])

    def check(self) -> dict[str, Any]:
        """The full receipt check: signature, answer hash, tool, version and time."""
        return receipts.check(self)

    def to_dict(self) -> dict[str, Any]:
        return {"result": self.value, "receipt": self.receipt,
                **({"notes": self.notes} if self.notes else {})}

    def __getitem__(self, key: str) -> Any:
        if isinstance(self.value, dict):
            return self.value[key]
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self.value) if isinstance(self.value, dict) else iter(())

    def __len__(self) -> int:
        return len(self.value) if isinstance(self.value, dict) else 0


class Client:
    """A client for the hosted service. Thread-safe; makes no requests until you call it.

    base_url defaults to SIGNEDTOOLS_URL or https://signedtools.com. api_key (or
    SIGNEDTOOLS_API_KEY) is sent as a bearer token, for when the service offers accounts.
    local sets the default for call(): False (hosted, signed), True (local only) or "auto".
    """

    def __init__(self, base_url: str | None = None, *, api_key: str | None = None,
                 timeout: float = 30.0, local: Local = False):
        self.base_url = (base_url or os.environ.get("SIGNEDTOOLS_URL") or DEFAULT_URL).rstrip("/")
        self.api_key = api_key or os.environ.get("SIGNEDTOOLS_API_KEY")
        self.timeout = timeout
        self.local = local
        self._catalog: dict[str, dict[str, Any]] | None = None

    def __repr__(self) -> str:
        return f"Client({self.base_url!r}, local={self.local!r})"

    # ---- HTTP

    def _request(self, method: str, path: str, body: Any = None,
                 query: dict[str, Any] | None = None) -> Any:
        url = self.base_url + path
        if query:
            url += "?" + urllib.parse.urlencode({k: v for k, v in query.items() if v is not None})
        headers = {"Accept": "application/json", "User-Agent": f"signedtools-python/{_version()}"}
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8") or "null")
        except urllib.error.HTTPError as e:
            try:
                payload = json.loads(e.read().decode("utf-8") or "{}")
            except ValueError:
                payload = {}
            err = payload.get("error") if isinstance(payload, dict) else None
            if isinstance(err, dict):
                raise SignedToolsError(err.get("code", "error"), err.get("message", str(e)),
                                       e.code, err) from None
            raise SignedToolsError("http_error", f"HTTP {e.code} from {url}", e.code) from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise SignedToolsError("network_error", f"could not reach {self.base_url}: {reason}") \
                from None

    # ---- the catalog

    def search(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """Find tools for a question in plain words, best first: [{"name", "mcp_name", ...}]."""
        hits = self._request("GET", "/v1/search", query={"q": query})["tools"]
        return hits[:limit]

    def tools(self, domain: str | None = None) -> list[dict[str, Any]]:
        """Every hosted tool (name, MCP name, domain, tier, version, description)."""
        return self._request("GET", "/v1/tools", query={"domain": domain, "summary": "1"})["tools"]

    def describe(self, name: str) -> dict[str, Any]:
        """A tool's description and input schema."""
        return self._request("GET", f"/v1/tools/{urllib.parse.quote(self.resolve(name))}")

    def resolve(self, name: str) -> str:
        """The REST name (math.fraction) for a REST or MCP name (math_fraction)."""
        if "." in name:
            return name
        if _local.has(name):
            return _local.to_dotted(name)
        if self._catalog is None:
            self._catalog = {t["mcp_name"]: t for t in self.tools()}
        hit = self._catalog.get(name)
        if hit is None:
            raise SignedToolsError("unknown_tool", f"no tool named {name!r}")
        return hit["name"]

    # ---- calling tools

    def call(self, name: str, args: dict[str, Any] | None = None, /, *,
             local: Local | None = None, **kwargs: Any) -> Result:
        """Run a tool. Arguments go in a dict or as keywords. Hosted calls return a signed
        answer; local=True runs the bundled copy (unsigned), local="auto" uses it if there is
        one. Raises SignedToolsError with a code and a message saying what to fix."""
        merged = {**(args or {}), **kwargs}
        mode = self.local if local is None else local
        if mode is True or (mode == "auto" and _local.has(name)):
            dotted = _local.to_dotted(name)
            value, notes = _local.run(dotted, merged)
            return Result(dotted, value, None, merged, notes)
        dotted = self.resolve(name)
        out = self._request("POST", f"/v1/{urllib.parse.quote(dotted)}", body=merged)
        return Result(dotted, out.get("result"), out.get("receipt"), merged,
                      list(out.get("notes") or []))

    def run_tool_call(self, name: str, arguments: str | dict[str, Any] | None) -> Result:
        """Run a model's tool call as it arrives: an MCP-style name and arguments as a dict
        or as JSON text."""
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments or "{}")
            except ValueError:
                raise SignedToolsError("invalid_json", "the tool arguments are not JSON") from None
        return self.call(name, arguments or {})

    def replay(self, result: Result) -> dict[str, Any]:
        """Ask the service to run a receipt's call again and confirm it reproduces."""
        if not result.signed:
            raise SignedToolsError("unsigned", "only hosted answers have receipts to replay")
        return self._request("POST", "/v1/replay", body={"receipt": result.receipt,
                                                          "args": result.args})

    # ---- tool definitions for models

    def definitions(self, tools: str | list[str], *, style: str = "openai",
                    limit: int = 5) -> list[dict[str, Any]]:
        """Tool definitions to give a model. `tools` is a list of tool names, or a question
        (the top `limit` search hits are used). style: "openai" (also Ollama, vLLM and most
        OpenAI-compatible servers), "anthropic" or "mcp"."""
        names = ([h["name"] for h in self.search(tools, limit)] if isinstance(tools, str)
                 else [self.resolve(t) for t in tools])
        out = []
        for name in names:
            d = self.describe(name)
            fn_name, desc, schema = name.replace(".", "_"), d["description"], d["input_schema"]
            if style == "openai":
                out.append({"type": "function", "function": {
                    "name": fn_name, "description": desc, "parameters": schema}})
            elif style == "anthropic":
                out.append({"name": fn_name, "description": desc, "input_schema": schema})
            elif style == "mcp":
                out.append({"name": fn_name, "description": desc, "inputSchema": schema})
            else:
                raise SignedToolsError("invalid_input",
                                       "style must be 'openai', 'anthropic' or 'mcp'")
        return out
