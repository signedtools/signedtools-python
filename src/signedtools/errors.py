"""The one error type the package raises."""

from __future__ import annotations

from typing import Any


class SignedToolsError(Exception):
    """A tool or service error. `code` is machine-readable (invalid_input, unknown_tool,
    rate_limited, network_error, ...) and `message` says what to fix."""

    def __init__(self, code: str, message: str, status: int | None = None,
                 details: dict[str, Any] | None = None):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.status = status
        self.details = details or {}
