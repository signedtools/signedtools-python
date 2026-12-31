# Copied from the SignedTools service by dev/sync_core.py: do not edit here.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Reading arguments the way callers send them, and errors that show the fix.

Small models and quick scripts often send the right values under a near name: annualRate for
annual_rate, amount for principal, or the whole call wrapped in {"arguments": {...}}. When
the meaning is not in doubt, `normalize` renames the argument and says so in a note that is
returned beside the result (the receipt records the inputs under their real names). When it
is in doubt it leaves the call alone and `explain` turns the validation error into a
message that names the likely field and lists what the tool takes.

What counts as "not in doubt":
- the same name in another spelling (camelCase, kebab-case, spaces, capitals);
- a wrapper object holding the real arguments;
- a synonym from SYNONYMS, when exactly one of its candidates is an input of this tool and
  that input was not given too. Synonyms never carry or drop a unit: "weight" is not read as
  weight_kg, because 70 could be pounds.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Callable
from typing import Any

WRAPPERS = ("arguments", "args", "input", "inputs", "params", "parameters", "kwargs")

# alias -> candidate input names, most likely first. Used only when the alias is not itself
# an input of the tool and exactly one candidate is.
SYNONYMS: dict[str, tuple[str, ...]] = {
    # money and loans
    "amount": ("principal",),
    "loan_amount": ("principal", "amount"),
    "loan": ("principal",),
    "principal_amount": ("principal",),
    "interest_rate": ("annual_rate", "rate"),
    "annual_interest_rate": ("annual_rate", "rate"),
    "rate": ("annual_rate",),
    "term": ("years",),
    "term_years": ("years",),
    "loan_term": ("years",),
    "unit_cost": ("cost",),
    "cost_price": ("cost",),
    "selling_price": ("price",),
    "sale_price": ("price",),
    "sell_price": ("price",),
    "face_value": ("face",),
    "par": ("face",),
    "par_value": ("face",),
    "coupon": ("coupon_rate",),
    # dates and times
    "date": ("start",),
    "start_date": ("start", "date"),
    "end_date": ("end",),
    "from_date": ("start",),
    "to_date": ("end",),
    "birthdate": ("birth_date",),
    "date_of_birth": ("birth_date",),
    "dob": ("birth_date",),
    "born": ("birth_date",),
    "tz": ("timezone",),
    "time_zone": ("timezone",),
    # units
    "from": ("from_unit",),
    "to": ("to_unit",),
    "unit_from": ("from_unit",),
    "unit_to": ("to_unit",),
    "source_unit": ("from_unit",),
    "target_unit": ("to_unit",),
    "from_units": ("from_unit",),
    "to_units": ("to_unit",),
    # codes and identifiers
    "status": ("code",),
    "status_code": ("code",),
    "http_status": ("code",),
    "currency_code": ("currency",),
    "country_code": ("country",),
    "latitude": ("lat",),
    "longitude": ("lon",),
    "lng": ("lon",),
    "long": ("lon",),
    # general
    "val": ("value",),
    "num": ("number",),
    "n": ("number",),
    "nums": ("numbers", "values"),
    "expr": ("expression",),
    "formula": ("expression",),
    "eq": ("equation",),
    "string": ("text",),
    "str": ("text",),
    "input_text": ("text",),
    "content": ("text",),
    "decimals": ("digits",),
    "precision": ("digits",),
    "places": ("digits",),
}


def snake(name: str) -> str:
    """annualRate, Annual-Rate, 'annual rate' -> annual_rate."""
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(name).strip())
    return re.sub(r"[\s\-.]+", "_", s).lower()


def normalize(fields: set[str], args: Any) -> tuple[Any, list[str]]:
    """The arguments with obvious near names read as the tool's own, and a note per change."""
    if not isinstance(args, dict):
        return args, []
    notes: list[str] = []
    if len(args) == 1:
        (key, inner), = args.items()
        if key in WRAPPERS and key not in fields and isinstance(inner, dict):
            args = inner
            notes.append(f"read the arguments inside {key!r}")
    out: dict[str, Any] = {}
    pending: list[tuple[str, Any]] = []
    for key, value in args.items():
        if key in fields:
            out[key] = value
        else:
            pending.append((key, value))
    for key, value in pending:
        target = _target(key, fields, set(out) | {k for k, _ in pending if k in fields})
        if target is None or target in out:
            out[key] = value
            continue
        out[target] = value
        notes.append(f"read {key!r} as {target!r}")
    return out, notes


def _target(key: str, fields: set[str], given: set[str]) -> str | None:
    s = snake(key)
    if s in fields:
        return s
    options = [c for c in SYNONYMS.get(s, ()) if c in fields]
    if len(options) == 1 and options[0] not in given:
        return options[0]
    return None


def suggestions(key: str, fields: set[str]) -> list[str]:
    """Inputs an unknown argument name probably meant, best first (at most three)."""
    s = snake(key)
    found = [c for c in SYNONYMS.get(s, ()) if c in fields]
    found += sorted(f for f in fields if f.startswith(s + "_") or f.endswith("_" + s)
                    or s in f.split("_"))
    found += difflib.get_close_matches(s, sorted(fields), n=3, cutoff=0.7)
    return list(dict.fromkeys(found))[:3]


def _type(prop: dict) -> str:
    kinds = [p.get("type") for p in prop.get("anyOf", [prop]) if p.get("type") != "null"]
    if "enum" in prop or any("enum" in p for p in prop.get("anyOf", [])):
        values = prop.get("enum") or next(p["enum"] for p in prop["anyOf"] if "enum" in p)
        return "one of " + ", ".join(map(str, values[:6])) + (", ..." if len(values) > 6 else "")
    names = {"number": "number", "integer": "integer", "string": "text", "array": "list",
             "object": "object", "boolean": "true/false"}
    kinds = [names.get(k, k) for k in kinds if k]
    if kinds == ["number", "text"]:
        return "number"
    return " or ".join(dict.fromkeys(kinds)) or "any"


def takes(schema: dict, limit: int = 900) -> str:
    """'name (number, required): description; ...' for a tool's inputs, kept short."""
    props, required = schema.get("properties", {}), set(schema.get("required", []))
    parts = []
    for name, prop in props.items():
        bits = [_type(prop)]
        if name in required:
            bits.append("required")
        elif prop.get("default") not in (None, [], {}):
            bits.append(f"default {prop['default']}")
        desc = (prop.get("description") or "").split("\n")[0].strip().rstrip(".")
        if len(desc) > 80:
            desc = desc[:77].rsplit(" ", 1)[0] + "..."
        parts.append(f"{name} ({', '.join(bits)})" + (f": {desc}" if desc else ""))
    text = "; ".join(parts)
    if len(text) > limit:
        text = text[:limit].rsplit(";", 1)[0] + "; ..."
    return text


def explain(tool: str, schema: dict, errors: list[dict], args: Any,
            hint: Callable[[dict], str] = lambda err: "") -> str:
    """A validation error as one message: what is wrong, the likely fix, what the tool takes."""
    fields = set(schema.get("properties", {}))
    parts = []
    unknown = []
    for err in errors:
        loc = ".".join(str(p) for p in err["loc"]) or "input"
        if err.get("type") == "extra_forbidden" and len(err["loc"]) == 1:
            unknown.append(str(err["loc"][0]))
            continue
        msg = "missing" if err.get("type") == "missing" else err["msg"]
        parts.append(f"{loc}: {msg}" + hint(err))
    for key in unknown:
        near = suggestions(key, fields)
        hint = (" (did you mean " + " or ".join(repr(n) for n in near) + "?)") if near else ""
        parts.append(f"{key!r} is not an input of this tool{hint}")
    head = "; ".join(parts) if parts else "the arguments do not fit this tool"
    if not args:
        head = "no arguments were given"
    return f"{head.rstrip('.')}. {tool} takes: {takes(schema)}"


# Money tools take rates as decimals (0.065 for 6.5%). A rate between 1 and 100 is almost
# always a percent sent by mistake; the answer stands as asked, with a note saying so.
MONEY_DOMAINS = {"finance", "accounting", "bookkeeping", "business", "tax", "payroll",
                 "realestate", "economics", "insurance", "actuarial", "capital"}


def rate_notes(domain: str, values: dict[str, Any]) -> list[str]:
    if domain not in MONEY_DOMAINS:
        return []
    out = []
    for name, value in values.items():
        if not (name == "rate" or name.endswith("_rate")) or isinstance(value, bool):
            continue
        try:
            v = float(value)
        except (TypeError, ValueError):
            continue
        if 1 < v <= 100:
            out.append(f"{name} {value} was read as {v * 100:g}%; for {v:g}% send "
                       f"{v / 100:g}")
    return out
