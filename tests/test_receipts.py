"""Receipt checks, offline: real answers from the service verify with the pinned key, and any
change to the answer or the receipt is caught."""

import base64
import copy
import json
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from signedtools import Result, check, receipts, verify_receipt

DATA = Path(__file__).parent / "data"


def _answer(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def test_real_answers_verify_with_the_pinned_key():
    for name in ("fraction_answer.json", "buckling_answer.json"):
        out = check(_answer(name))
        assert out["valid"] and out["signature_valid"] and out["output_matches"], out


def test_a_changed_answer_is_caught():
    a = _answer("fraction_answer.json")
    a["result"]["fraction"] = "1/3"
    out = check(a)
    assert out["signature_valid"] and not out["output_matches"] and not out["valid"]
    assert "differs" in out["reason"]


def test_a_changed_receipt_is_caught():
    a = _answer("fraction_answer.json")
    for field, value in (("tool_version", "9.9.9"), ("issued_at", "2030-01-01T00:00:00+00:00"),
                         ("output_sha256", "0" * 64)):
        b = copy.deepcopy(a)
        b["receipt"][field] = value
        assert not verify_receipt(b["receipt"]) and not check(b)["valid"]


def test_unknown_key_is_refused():
    r = _answer("fraction_answer.json")["receipt"]
    r["key_id"] = "0000000000000000"
    assert not verify_receipt(r)
    assert "unknown signing key" in check({"result": {}, "receipt": r})["reason"]


def test_a_receipt_signed_with_another_key():
    sk = Ed25519PrivateKey.generate()
    raw = sk.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    pub = base64.urlsafe_b64encode(raw).decode().rstrip("=")
    body = {"tool": "math.sum", "output_sha256": receipts.sha256_hex({"sum": "3"}),
            "format": receipts.RECEIPT_FORMAT, "key_id": receipts.key_id(pub)}
    sig = sk.sign(receipts.canonical_json(body).encode())
    signed = {**body, "signature": base64.urlsafe_b64encode(sig).decode().rstrip("=")}
    assert not verify_receipt(signed)                  # not the service's key
    assert verify_receipt(signed, public_key=pub)      # but valid for the key that signed it


def test_result_verify():
    a = _answer("fraction_answer.json")
    r = Result("math.fraction", a["result"], a["receipt"])
    assert r.signed and r.verify() and r["fraction"] == "1/2" and dict(r)["decimal"] == "0.5"
