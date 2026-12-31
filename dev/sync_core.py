"""Copy the local tools from the SignedTools service code into this package.

    python dev/sync_core.py PATH/TO/detcore/src/detcore

The hosted service and this package must give the same answers, so the tools are never edited
here: they are copied from the service's source, with imports renamed from `detcore` to
`signedtools._core`, and the golden cases for those tools are copied into tests/golden. Run it
again after any change to these tools on the service, then run the tests.

Only what the local tools need is copied. The registry is cut down to the decorator, input
validation and run(): no search, no signing (local results are unsigned).
"""

from __future__ import annotations

import ast
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DST = ROOT / "src" / "signedtools" / "_core"

# Whole modules, copied as they are apart from the import renames.
SUPPORT = ["errors.py", "lazy.py", "sandbox.py", "symparse.py", "symwork.py", "mathwork.py",
           "canonical.py", "alternatives.py", "argfix.py", "algwork.py"]
TOOLS = ["math", "math_more", "math_extra", "math_everyday", "physics", "physics_equation",
         "physics_mech", "physics_modern", "physics_waves", "science", "symbolic", "algebra_more",
         "units"]
# Top-level definitions taken from registry.py, in this order.
REGISTRY_PARTS = ["Tier", "_NAME_RE", "ToolSpec", "REGISTRY", "_input_model", "tool", "get",
                  "all_tools", "_CONTAINER_ERRORS", "_NULL_TEXT", "_parse_json_strings",
                  "validate", "_explain", "run", "_run"]
# Helpers some tool modules import from the service's finance tools.
FINANCE_PARTS = ["_PREC", "_OUT", "_ctx", "_s", "_finite"]

HEADER = ("# Copied from the SignedTools service by dev/sync_core.py: do not edit here.\n"
          "# Licensed under the Apache License, Version 2.0 (see LICENSE).\n")


def rename(text: str) -> str:
    text = text.replace("detcore.tools.finance import", "signedtools._core.tools._finance import")
    text = re.sub(r"\bdetcore\b", "signedtools._core", text)
    return text.replace("DETCORE_SANDBOX", "SIGNEDTOOLS_SANDBOX")


def parts(src: str, names: list[str]) -> str:
    """The source of the named top-level definitions, in the order given."""
    tree = ast.parse(src)
    found: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            name = node.name
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
        else:
            continue
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        found[name] = "\n".join(src.splitlines()[start - 1:node.end_lineno])
    missing = [n for n in names if n not in found]
    if missing:
        sys.exit(f"not found in the service source: {missing}")
    return "\n\n\n".join(found[n] for n in names)


# Sympy work runs in killable worker processes on the server. In a library that would make
# every user script need an `if __name__ == "__main__":` guard (the workers are spawned), so
# here it runs in the calling process unless SIGNEDTOOLS_SANDBOX=1.
SANDBOX_OLD = '''    limit = TIMEOUT_S if timeout is None else timeout
'''
SANDBOX_NEW = '''    if os.environ.get("SIGNEDTOOLS_SANDBOX", "0") != "1":
        import sympy  # noqa: F401  (a missing sympy raises ModuleNotFoundError, not a tool error)

        out = _guarded(fn, args, kwargs)
        if out[0] == "ok":
            return out[1]
        raise ToolError(out[1], out[2])
    limit = TIMEOUT_S if timeout is None else timeout
'''

REGISTRY_HEAD = '''"""The local tool registry: the service's tool decorator, input validation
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

MODULES = {modules!r}
_loaded = False


def load_all() -> None:
    """Import every local tool module (each registers its tools)."""
    global _loaded
    if not _loaded:
        _loaded = True
        import importlib

        for m in MODULES:
            importlib.import_module(f"signedtools._core.tools.{{m}}")

'''

FINANCE_HEAD = '''"""Number helpers the service's finance tools share with some local tools."""

from __future__ import annotations

from decimal import Context, Decimal, localcontext

from signedtools._core.errors import ToolError

'''


def main(argv: list[str]) -> None:
    if len(argv) != 1:
        sys.exit(__doc__)
    src = Path(argv[0]).resolve()
    if not (src / "registry.py").exists():
        sys.exit(f"{src} is not the detcore package folder")
    if DST.exists():
        shutil.rmtree(DST)
    (DST / "tools").mkdir(parents=True)
    (DST / "__init__.py").write_text(HEADER + '"""The local tools (see dev/sync_core.py)."""\n',
                                     encoding="utf-8", newline="\n")
    (DST / "tools" / "__init__.py").write_text(HEADER, encoding="utf-8", newline="\n")
    for name in SUPPORT:
        text = rename((src / name).read_text(encoding="utf-8"))
        if name == "sandbox.py":
            if text.count(SANDBOX_OLD) != 1:
                sys.exit("sandbox.py changed: update SANDBOX_OLD in dev/sync_core.py")
            text = text.replace(SANDBOX_OLD, SANDBOX_NEW)
        (DST / name).write_text(HEADER + text, encoding="utf-8", newline="\n")
    for name in TOOLS:
        text = rename((src / "tools" / f"{name}.py").read_text(encoding="utf-8"))
        (DST / "tools" / f"{name}.py").write_text(HEADER + text, encoding="utf-8", newline="\n")
    reg = (src / "registry.py").read_text(encoding="utf-8")
    body = rename(parts(reg, REGISTRY_PARTS))
    (DST / "registry.py").write_text(HEADER + REGISTRY_HEAD.format(modules=TOOLS) + body + "\n",
                                     encoding="utf-8", newline="\n")
    fin = (src / "tools" / "finance.py").read_text(encoding="utf-8")
    (DST / "tools" / "_finance.py").write_text(
        HEADER + FINANCE_HEAD + rename(parts(fin, FINANCE_PARTS)) + "\n",
        encoding="utf-8", newline="\n")
    copy_golden(src)
    print(f"copied {len(SUPPORT)} support modules and {len(TOOLS)} tool modules into {DST}")


def copy_golden(src: str | Path) -> None:
    """The service's golden cases for the tools copied here, into tests/golden/cases.yaml."""
    import yaml

    sys.path.insert(0, str(ROOT / "src"))
    from signedtools._core import registry

    registry.load_all()
    ours = set(registry.REGISTRY)
    golden = Path(src).parents[3] / "tests" / "golden"
    cases = []
    for path in sorted(golden.glob("*.yaml")):
        for case in yaml.safe_load(path.read_text(encoding="utf-8")) or []:
            if case.get("tool") in ours:
                cases.append(case)
    out = ROOT / "tests" / "golden"
    out.mkdir(parents=True, exist_ok=True)
    (out / "cases.yaml").write_text(
        "# Copied from the SignedTools service by dev/sync_core.py: do not edit here.\n"
        + yaml.safe_dump(cases, allow_unicode=True, sort_keys=False, width=100),
        encoding="utf-8", newline="\n")
    print(f"copied {len(cases)} golden cases for {len(ours)} local tools")


if __name__ == "__main__":
    main(sys.argv[1:])
