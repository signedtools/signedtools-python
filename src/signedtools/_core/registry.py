# Copied from the SignedTools service by dev/sync_core.py: do not edit here.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""The local tool registry: the service's tool decorator, input validation
and run(), without search or signing."""

from __future__ import annotations

import decimal
import inspect
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, get_type_hints

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError, create_model

from signedtools._core.canonical import to_jsonable
from signedtools._core.errors import ToolError, UnknownTool

MODULES = ['math', 'math_more', 'math_extra', 'math_everyday', 'physics', 'physics_equation', 'physics_mech', 'physics_modern', 'physics_waves', 'science', 'symbolic', 'algebra_more', 'units']
_loaded = False


def load_all() -> None:
    """Import every local tool module (each registers its tools)."""
    global _loaded
    if not _loaded:
        _loaded = True
        import importlib

        for m in MODULES:
            importlib.import_module(f"signedtools._core.tools.{m}")

Tier = Literal["free", "paid"]


_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*$")


@dataclass(frozen=True)
class ToolSpec:
    name: str
    domain: str
    version: str
    tier: Tier
    description: str
    fn: Callable[..., Any]
    input_model: type[BaseModel]
    rules: tuple[str, ...]
    seeded: bool
    # Old parameter name -> current name. Old names are still accepted but not advertised.
    renamed: dict[str, str] = field(default_factory=dict)

    def input_schema(self) -> dict[str, Any]:
        from signedtools._core.alternatives import annotate

        return annotate(self.name, self.input_model.model_json_schema())


REGISTRY: dict[str, ToolSpec] = {}


def _input_model(name: str, fn: Callable[..., Any]) -> type[BaseModel]:
    hints = get_type_hints(fn, include_extras=True)
    fields: dict[str, Any] = {}
    for pname, param in inspect.signature(fn).parameters.items():
        default = ... if param.default is inspect.Parameter.empty else param.default
        fields[pname] = (hints[pname], default)
    model_name = "".join(p.capitalize() for p in re.split(r"[._]", name)) + "Input"
    return create_model(model_name, __config__=ConfigDict(extra="forbid"), **fields)


def tool(
    name: str,
    *,
    version: str = "1.0.0",
    tier: Tier = "free",
    rules: tuple[str, ...] = (),
    renamed: dict[str, str] | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register a pure function as a tool. Its docstring is the tool description.

    A function with a `seed` parameter is treated as seeded and the seed goes in the receipt.
    `renamed` maps old parameter names to current ones so callers using the old names keep
    working; only the current names appear in the schema and in receipts.
    """

    def wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
        if not _NAME_RE.match(name):
            raise ValueError(f"tool name must look like 'domain.verb': {name!r}")
        if name in REGISTRY:
            raise ValueError(f"duplicate tool {name!r}")
        REGISTRY[name] = ToolSpec(
            name=name,
            domain=name.split(".", 1)[0],
            version=version,
            tier=tier,
            description=inspect.cleandoc(fn.__doc__ or ""),
            fn=fn,
            input_model=_input_model(name, fn),
            rules=rules,
            seeded="seed" in inspect.signature(fn).parameters,
            renamed=dict(renamed or {}),
        )
        return fn

    return wrap


def get(name: str) -> ToolSpec:
    load_all()
    try:
        return REGISTRY[name]
    except KeyError:
        raise UnknownTool(name) from None


def all_tools(domain: str | None = None, tier: Tier | None = None) -> list[ToolSpec]:
    load_all()
    return sorted(
        (
            t
            for t in REGISTRY.values()
            if (domain is None or t.domain == domain) and (tier is None or t.tier == tier)
        ),
        key=lambda t: t.name,
    )


_CONTAINER_ERRORS = {"list_type", "dict_type", "tuple_type", "set_type", "model_type",
                     "model_attributes_type", "dataclass_type"}


_NULL_TEXT = {"null", "none", "nil", "undefined", "false", "", "n/a"}


def _parse_json_strings(args: Any, e: ValidationError,
                        model_fields: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Arguments with list or object fields that arrived as JSON text, parsed; else None.

    Small models often send a list as the string "[0, 6]", or "null" for an optional field
    they mean to leave empty (that field is dropped). Parsing it before validation is
    safe for receipts, which hash the validated input, so the repaired call and a correct one
    get the same receipt.
    """
    if not isinstance(args, dict):
        return None
    model_fields = model_fields or {}
    fields = {err["loc"][0] for err in e.errors()
              if err["type"] in _CONTAINER_ERRORS and err["loc"]}
    fixed = dict(args)
    # null, or "null", "None", "false" written as text, in an optional field that doesn't take
    # them: the model meant to leave it out, so it gets its default
    for err in e.errors():
        f = err["loc"][0] if err["loc"] else None
        field = model_fields.get(f) if f is not None else None
        if (field is not None and not field.is_required()
                and f in fixed and (fixed[f] is None or (isinstance(fixed[f], str)
                                                      and fixed[f].strip().lower() in _NULL_TEXT))):
            del fixed[f]
    for f in fields:
        v = fixed.get(f)
        if isinstance(v, str) and v.strip()[:1] in ("[", "{"):
            try:
                parsed = json.loads(v)
            except ValueError:
                continue
            if isinstance(parsed, (list, dict)):
                fixed[f] = parsed
    return fixed if fixed != args else None


def validate(spec: ToolSpec, args: dict[str, Any]) -> BaseModel:
    if spec.renamed and isinstance(args, dict):
        args = dict(args)
        for old, new in spec.renamed.items():
            if old in args:
                if new in args:
                    raise ToolError("invalid_input",
                                    f"{old!r} is the old name of {new!r}; pass only {new!r}")
                args[new] = args.pop(old)
    try:
        return spec.input_model.model_validate(args)
    except ValidationError as e:
        repaired = _parse_json_strings(args, e, spec.input_model.model_fields)
        if repaired is not None:
            try:
                return spec.input_model.model_validate(repaired)
            except ValidationError as e2:
                e = e2
        from signedtools._core.alternatives import notes

        # a value out of range in a field that has a stand-in is often meant for the stand-in
        # (an RR interval of 800 ms sent as heart_rate), so say where else it could go
        hint = notes(spec.name)

        def fits_stand_in(err: Any) -> str:
            f = err["loc"][0] if err["loc"] else None
            if f not in hint or len(hint[f][1]) != 1 or not isinstance(args, dict):
                return ""
            other = spec.input_model.model_fields.get(hint[f][1][0])
            try:
                TypeAdapter(Annotated[other.annotation, other]).validate_python(args.get(f))
            except (ValidationError, AttributeError, TypeError):
                return ""
            return f". {hint[f][0]}"

        from signedtools._core.argfix import explain

        raise ToolError("invalid_input", explain(spec.name, spec.input_schema(), e.errors(),
                                                 args, fits_stand_in)) from None


def _explain(e: Exception) -> str:
    """A readable message for numeric failures (decimal signals print as a bare class list)."""
    raw = str(e)
    detail = f" ({raw})" if raw and "<class" not in raw else ""
    if isinstance(e, (decimal.Overflow, OverflowError)):
        return "a result or intermediate value is too large to represent; try smaller inputs" + detail
    if isinstance(e, ZeroDivisionError):
        return "these inputs lead to a division by zero" + detail
    if isinstance(e, decimal.InvalidOperation):
        return ("these inputs give an undefined result (for example a huge exponent, a value "
                "out of range, or infinity minus infinity)")
    return raw


def run(name: str, args: dict[str, Any]) -> tuple[ToolSpec, dict[str, Any], Any]:
    """Validate and execute without signing. Returns (spec, canonical input, jsonable output)."""
    spec, canonical_input, output, _ = _run(name, args)
    return spec, canonical_input, output


def _run(name: str, args: dict[str, Any]) -> tuple[ToolSpec, dict[str, Any], Any, list[str]]:
    """run(), plus notes on any argument read under its real name (see signedtools._core.argfix)."""
    from signedtools._core.argfix import normalize, rate_notes, takes

    spec = get(name)
    fields = set(spec.input_model.model_fields) | set(spec.renamed)
    args, notes = normalize(fields, args)
    model = validate(spec, args)
    notes += rate_notes(spec.domain, {f: getattr(model, f) for f in model.model_fields_set})
    canonical_input = model.model_dump(mode="json")
    kwargs = {field: getattr(model, field) for field in type(model).model_fields}
    try:
        output = spec.fn(**kwargs)
    except ToolError as e:
        from signedtools._core.alternatives import clash

        both = clash(spec.name, {f for f in model.model_fields_set
                                 if getattr(model, f) is not None})
        if both and e.code == "invalid_input" and both not in e.message:
            raise ToolError(e.code, f"{e.message.rstrip('.')}. {both}") from None
        if e.code == "invalid_input" and not args:
            # an empty call (often a crawler or a model that dropped its arguments): say
            # what the tool takes
            raise ToolError(e.code, f"{e.message.rstrip('.')}. {spec.name} takes: "
                                    f"{takes(spec.input_schema())}") from None
        raise
    except (ValueError, ArithmeticError, OverflowError) as e:
        raise ToolError("compute_error", _explain(e)) from None
    return spec, canonical_input, to_jsonable(output), notes
