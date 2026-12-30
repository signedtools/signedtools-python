"""Check SignedTools receipts offline.

Every answer from the hosted service comes with a receipt: the tool, its version, the rules
and data versions it used, SHA-256 hashes of the input and output, and an Ed25519 signature
over all of it. Checking a receipt needs only the service's public key, which is pinned here,
so nothing is sent anywhere.
"""

from __future__ import annotations

import base64
import hashlib
import json
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

RECEIPT_FORMAT = "detcore.receipt/1"

# The service's signing keys: key id -> public key (base64url, raw 32 bytes). The key id is the
# first 16 hex digits of the SHA-256 of the raw key, so a key can't be swapped under its id.
KNOWN_KEYS = {
    "5305da502a0d48b9": "m3ql220OgrMq9_dzueNbfIMdlaMsK9jIFo7guH6hPT0",
}


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def canonical_json(value: Any) -> str:
    """The byte-exact JSON the service hashes and signs: sorted keys, no spaces, UTF-8."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def key_id(public_key: str) -> str:
    return hashlib.sha256(_unb64(public_key)).hexdigest()[:16]


def verify_receipt(receipt: dict[str, Any], public_key: str | None = None) -> bool:
    """Whether the receipt's signature is valid. Uses the pinned key for the receipt's key id
    unless a public key (base64url) is given."""
    if not isinstance(receipt, dict) or not isinstance(receipt.get("signature"), str):
        return False
    key = public_key or KNOWN_KEYS.get(str(receipt.get("key_id")))
    if key is None or receipt.get("key_id") != key_id(key):
        return False
    unsigned = {k: v for k, v in receipt.items() if k != "signature"}
    try:
        pk = Ed25519PublicKey.from_public_bytes(_unb64(key))
        pk.verify(_unb64(receipt["signature"]), canonical_json(unsigned).encode("utf-8"))
    except (InvalidSignature, ValueError, TypeError):
        return False
    return True


def check(result: Any, receipt: dict[str, Any] | None = None,
          public_key: str | None = None) -> dict[str, Any]:
    """Check an answer against its receipt: the signature is valid, and the answer is the one
    the receipt was issued for (its hash matches). Takes a Result, the service's
    {"result": ..., "receipt": ...} response, or an answer and its receipt."""
    if receipt is None:
        if hasattr(result, "receipt"):
            result, receipt = result.value, result.receipt
        elif isinstance(result, dict) and "receipt" in result:
            result, receipt = result.get("result"), result["receipt"]
    if not isinstance(receipt, dict):
        return {"valid": False, "signature_valid": False, "output_matches": False,
                "reason": "no receipt (local answers are not signed)"}
    signature = verify_receipt(receipt, public_key)
    output = sha256_hex(result) == receipt.get("output_sha256")
    out = {"valid": signature and output, "signature_valid": signature, "output_matches": output,
           "tool": receipt.get("tool"), "tool_version": receipt.get("tool_version"),
           "issued_at": receipt.get("issued_at")}
    if not signature:
        out["reason"] = ("the signature does not verify with the service's key"
                         if receipt.get("key_id") in KNOWN_KEYS or public_key
                         else f"unknown signing key {receipt.get('key_id')!r}")
    elif not output:
        out["reason"] = "the answer differs from the one the receipt was issued for"
    return out


def public_key_bytes(public_key: str) -> bytes:
    """Raw key bytes, for callers who keep keys in another form."""
    pk = Ed25519PublicKey.from_public_bytes(_unb64(public_key))
    return pk.public_bytes(Encoding.Raw, PublicFormat.Raw)
