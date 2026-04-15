"""Structured implementation package for the CHEHAB MCP server."""

from .core import ChehabMCPServer
from .http import create_app, main as main_http, parse_args as parse_http_args, run_http_server
from .stdio import (
    main,
    parse_args,
    read_jsonrpc_message,
    read_jsonrpc_message_auto,
    run_stdio_server,
    write_jsonrpc_message,
    write_jsonrpc_message_ndjson,
)

__all__ = [
    "ChehabMCPServer",
    "create_app",
    "run_http_server",
    "parse_http_args",
    "main_http",
    "read_jsonrpc_message",
    "read_jsonrpc_message_auto",
    "write_jsonrpc_message",
    "write_jsonrpc_message_ndjson",
    "run_stdio_server",
    "parse_args",
    "main",
]
