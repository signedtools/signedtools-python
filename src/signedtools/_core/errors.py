# Copied from the SignedTools service by dev/sync_core.py: do not edit here.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
class ToolError(Exception):
    """A domain error a caller can fix (bad input, unsupported unit, out of range)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}


class UnknownTool(ToolError):
    def __init__(self, name: str):
        super().__init__("unknown_tool", f"no tool named {name!r}")
