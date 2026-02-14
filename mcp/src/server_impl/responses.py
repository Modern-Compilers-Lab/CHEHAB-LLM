"""Shared MCP response payload helpers."""

from __future__ import annotations

import json
from typing import Any

from errors import JsonRpcError
from jsonrpc import INVALID_PARAMS


def tool_success(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "content": [
            {
                "type": "text",
                "text": json.dumps(payload, indent=2),
            }
        ],
        "structuredContent": payload,
        "isError": False,
    }


def tool_error(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "content": [
            {
                "type": "text",
                "text": json.dumps(payload, indent=2),
            }
        ],
        "structuredContent": payload,
        "isError": True,
    }


def require_dict(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise JsonRpcError(INVALID_PARAMS, "params must be an object")
    return value


__all__ = ["tool_success", "tool_error", "require_dict"]
