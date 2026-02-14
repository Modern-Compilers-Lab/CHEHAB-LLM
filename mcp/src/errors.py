"""Error types used by the CHEHAB MCP server."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class JsonRpcError(Exception):
    """JSON-RPC protocol level error."""

    code: int
    message: str
    data: Any | None = None


class ToolExecutionError(Exception):
    """Raised by tool handlers when execution fails semantically."""

    def __init__(self, message: str, payload: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.payload = payload or {}


class ValidationError(Exception):
    """Raised for invalid workspace or command arguments."""


class CommandExecutionError(Exception):
    """Raised when a subprocess command fails."""

    def __init__(self, message: str, result: dict[str, Any]) -> None:
        super().__init__(message)
        self.result = result
