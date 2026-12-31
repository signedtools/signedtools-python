"""The client against a small fake of the service's REST API (no network)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from signedtools import Client, SignedToolsError

FRACTION = json.loads((Path(__file__).parent / "data" / "fraction_answer.json")
                      .read_text(encoding="utf-8"))
TOOLS = [{"name": "finance.loan_payment", "mcp_name": "finance_loan_payment",
          "domain": "finance", "tier": "free", "version": "1.0.0", "description": "Loan payment."}]
SCHEMA = {"name": "finance.loan_payment", "version": "1.0.0", "tier": "free", "rules": [],
          "description": "Loan payment.", "input_schema": {"type": "object", "properties": {
              "principal": {"type": "string"}}, "required": ["principal"]}}


class Fake(BaseHTTPRequestHandler):
    seen: list = []

    def log_message(self, *a):
        pass

    def _send(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        Fake.seen.append(("GET", u.path, parse_qs(u.query), dict(self.headers)))
        if u.path == "/v1/search":
            self._send(200, {"tools": TOOLS})
        elif u.path == "/v1/tools":
            self._send(200, {"tools": TOOLS})
        elif u.path == "/v1/tools/finance.loan_payment":
            self._send(200, SCHEMA)
        else:
            self._send(404, {"error": {"code": "unknown_tool", "message": "no such tool"}})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        Fake.seen.append(("POST", self.path, body, dict(self.headers)))
        if self.path == "/v1/math.fraction":
            self._send(200, FRACTION)
        elif self.path == "/v1/finance.loan_payment":
            if "amount" in body:
                self._send(200, {"result": {"payment_rounded": "2212.24"}, "receipt": None,
                                 "notes": ["read 'amount' as 'principal'"]})
            elif "principal" not in body:
                self._send(400, {"error": {"code": "invalid_input",
                                           "message": "principal: Field required"}})
            else:
                self._send(200, {"result": {"payment_rounded": "2212.24"}, "receipt": None})
        elif self.path == "/v1/math.sum":
            self._send(429, {"error": {"code": "rate_limited", "message": "try tomorrow"}})
        else:
            self._send(404, {"error": {"code": "unknown_tool", "message": "no such tool"}})


@pytest.fixture
def client():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    Fake.seen.clear()
    yield Client(f"http://127.0.0.1:{server.server_address[1]}", api_key="test-key")
    server.shutdown()


def test_hosted_call_returns_a_signed_verifiable_answer(client):
    r = client.call("math.fraction", op="add", a="1/3", b="1/6")
    assert r["fraction"] == "1/2" and r.signed and r.verify()
    method, path, body, headers = Fake.seen[-1]
    assert (method, path, body) == ("POST", "/v1/math.fraction", {"op": "add", "a": "1/3",
                                                                  "b": "1/6"})
    assert headers["Authorization"] == "Bearer test-key"
    assert headers["User-Agent"].startswith("signedtools-python/")


def test_mcp_names_resolve_through_the_catalog(client):
    r = client.call("finance_loan_payment", {"principal": "350000"})
    assert r.tool == "finance.loan_payment" and r["payment_rounded"] == "2212.24"


def test_service_errors_keep_their_code(client):
    with pytest.raises(SignedToolsError) as e:
        client.call("finance.loan_payment", {})
    assert (e.value.code, e.value.status) == ("invalid_input", 400)
    with pytest.raises(SignedToolsError) as e:
        client.call("math.sum", numbers=["1"])
    assert e.value.code == "rate_limited"
    with pytest.raises(SignedToolsError) as e:
        client.call("nope.nothing")
    assert e.value.code == "unknown_tool"


def test_network_errors_are_reported():
    with pytest.raises(SignedToolsError) as e:
        Client("http://127.0.0.1:9", timeout=2).search("anything")
    assert e.value.code == "network_error"


def test_search_sends_the_question(client):
    assert client.search("how much house can I afford")[0]["name"] == "finance.loan_payment"
    assert Fake.seen[-1][2] == {"q": ["how much house can I afford"]}


def test_run_tool_call_takes_json_text(client):
    r = client.run_tool_call("finance_loan_payment", '{"principal": "350000"}')
    assert r["payment_rounded"] == "2212.24"
    with pytest.raises(SignedToolsError):
        client.run_tool_call("finance_loan_payment", "{not json")


@pytest.mark.parametrize("style,key", [("openai", "function"), ("anthropic", "input_schema"),
                                       ("mcp", "inputSchema")])
def test_definitions_for_models(client, style, key):
    defs = client.definitions("loan payment", style=style, limit=1)
    assert len(defs) == 1 and key in defs[0]
    name = defs[0]["function"]["name"] if style == "openai" else defs[0]["name"]
    assert name == "finance_loan_payment"


def test_notes_from_the_service_are_kept(client):
    r = client.call("finance.loan_payment", amount="350000")
    assert r.notes == ["read 'amount' as 'principal'"]
    assert r.to_dict()["notes"] == r.notes
