"""Stdio transport and CLI entrypoint for CHEHAB MCP server.

Supports two JSON-RPC framings, auto-detected per message:

- **Newline-delimited JSON** (MCP 2024-11-05 stdio spec): one JSON object per
  line, separated by ``\n``. This is what spec-compliant MCP clients
  (Claude Code, PydanticAI, etc.) send.
- **LSP-style Content-Length framing**: ``Content-Length: N\r\n\r\n<body>``.
  Retained for backwards compatibility with early clients and tests.

Responses are written in the same framing the server detected on the most
recent inbound message. On server startup (before the first inbound frame)
we default to newline-delimited JSON since that's what modern clients use.
"""

from __future__ import annotations

import argparse
import json
import select
import sys
from pathlib import Path
from typing import Any

from config import ServerConfig
from constants import (
    DEFAULT_CLEANUP_TMP_FILES,
    DEFAULT_CLEANUP_VECLANG_RUNS,
    DEFAULT_MAX_CONTENT_LENGTH,
    DEFAULT_TIMEOUT_SECONDS,
)
from jsonrpc import PARSE_ERROR, make_error

from .core import ChehabMCPServer

FRAMING_NDJSON = "ndjson"
FRAMING_CONTENT_LENGTH = "content-length"


class FramedReadError(ValueError):
    """A parse error that also carries the framing already detected.

    Raised when ``read_jsonrpc_message_auto`` has committed to a framing (e.g.
    it saw a header line) but then failed to decode the body. The server uses
    the ``framing`` attribute so it replies in the same framing the client
    started to use.
    """

    def __init__(self, message: str, framing: str | None) -> None:
        super().__init__(message)
        self.framing = framing


def _readline_with_timeout(stream, timeout: float | None):
    """Read one line from stream, honoring an optional timeout.

    Falls back to a plain readline() when the stream does not expose a
    fileno (e.g. BytesIO in tests) or when timeout is None.
    """
    if timeout is None:
        return stream.readline()
    try:
        fd = stream.fileno()
    except (AttributeError, OSError):
        return stream.readline()
    ready, _, _ = select.select([fd], [], [], timeout)
    if not ready:
        raise TimeoutError(f"No data on stdio within {timeout}s while reading JSON-RPC headers")
    return stream.readline()


def _read_content_length_body(
    stream,
    first_header_line: bytes,
    max_content_length: int | None,
    header_timeout: float | None,
) -> Any:
    """Continue reading a Content-Length framed message after the first header line."""
    headers: dict[str, str] = {}
    line = first_header_line
    while True:
        if b":" not in line:
            raise ValueError("Malformed header line")
        key, raw_value = line.decode("utf-8", errors="replace").split(":", maxsplit=1)
        headers[key.strip().lower()] = raw_value.strip()

        line = _readline_with_timeout(stream, header_timeout)
        if not line:
            raise ValueError("Unexpected EOF while reading headers")
        if line in (b"\r\n", b"\n"):
            break

    content_length = headers.get("content-length")
    if content_length is None:
        raise ValueError("Missing Content-Length header")
    try:
        content_length_int = int(content_length)
    except ValueError as exc:
        raise ValueError(f"Invalid Content-Length header: {content_length!r}") from exc
    if content_length_int < 0:
        raise ValueError("Content-Length must be non-negative")
    if max_content_length is not None and content_length_int > max_content_length:
        raise ValueError(f"Content-Length {content_length_int} exceeds max {max_content_length}")

    body = bytearray()
    remaining = content_length_int
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            return None
        body.extend(chunk)
        remaining -= len(chunk)
    return json.loads(bytes(body).decode("utf-8"))


def _looks_like_header(line: bytes) -> bool:
    """Cheap heuristic: a Content-Length header starts with 'C' or 'c'."""
    stripped = line.lstrip()
    if not stripped:
        return False
    return stripped[:1] in (b"C", b"c") and b":" in stripped


def read_jsonrpc_message(
    stream,
    max_content_length: int | None = None,
    header_timeout: float | None = None,
) -> Any | None:
    """Backwards-compatible Content-Length reader (kept for existing tests)."""
    line = b""
    while True:
        line = _readline_with_timeout(stream, header_timeout)
        if not line:
            return None
        if line in (b"\r\n", b"\n"):
            continue
        break
    return _read_content_length_body(stream, line, max_content_length, header_timeout)


def read_jsonrpc_message_auto(
    stream,
    max_content_length: int | None = None,
    header_timeout: float | None = None,
) -> tuple[Any | None, str | None]:
    """Read one JSON-RPC message and report which framing was observed.

    Returns ``(message, framing)``. ``message`` is ``None`` on EOF, in which
    case ``framing`` is also ``None``.
    """
    while True:
        line = _readline_with_timeout(stream, header_timeout)
        if not line:
            return None, None
        if line in (b"\r\n", b"\n"):
            continue
        break

    if _looks_like_header(line):
        try:
            body = _read_content_length_body(stream, line, max_content_length, header_timeout)
        except (ValueError, json.JSONDecodeError) as exc:
            raise FramedReadError(str(exc), FRAMING_CONTENT_LENGTH) from exc
        return body, FRAMING_CONTENT_LENGTH

    # Newline-delimited JSON: the line we just read IS the message body.
    try:
        message = json.loads(line.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        raise FramedReadError(f"Invalid NDJSON line: {exc}", FRAMING_NDJSON) from exc
    return message, FRAMING_NDJSON


def write_jsonrpc_message(stream, payload: dict[str, Any]) -> None:
    """Write one Content-Length framed JSON-RPC message (legacy framing)."""
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
    stream.write(header)
    stream.write(body)
    stream.flush()


def write_jsonrpc_message_ndjson(stream, payload: dict[str, Any]) -> None:
    """Write one newline-delimited JSON-RPC message (MCP stdio spec framing)."""
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    stream.write(body)
    stream.write(b"\n")
    stream.flush()


def _write_with_framing(stream, payload: dict[str, Any], framing: str) -> None:
    if framing == FRAMING_CONTENT_LENGTH:
        write_jsonrpc_message(stream, payload)
    else:
        write_jsonrpc_message_ndjson(stream, payload)


def run_stdio_server(config: ServerConfig, stdin=None, stdout=None) -> None:
    server = ChehabMCPServer(config)
    stdin_stream = stdin if stdin is not None else sys.stdin.buffer
    stdout_stream = stdout if stdout is not None else sys.stdout.buffer

    # Default to MCP-spec NDJSON before we've observed any inbound framing.
    current_framing = FRAMING_NDJSON

    try:
        while True:
            try:
                message, observed_framing = read_jsonrpc_message_auto(
                    stdin_stream,
                    max_content_length=config.max_content_length,
                    header_timeout=config.stdio_header_timeout_seconds,
                )
            except TimeoutError:
                # Idle timeout on a client that went silent mid-frame: close
                # the server instead of blocking the thread forever.
                break
            except FramedReadError as exc:
                if exc.framing is not None:
                    current_framing = exc.framing
                _write_with_framing(
                    stdout_stream,
                    make_error(None, PARSE_ERROR, "Parse error", {"details": str(exc)}),
                    current_framing,
                )
                continue
            except (ValueError, json.JSONDecodeError) as exc:
                _write_with_framing(
                    stdout_stream,
                    make_error(None, PARSE_ERROR, "Parse error", {"details": str(exc)}),
                    current_framing,
                )
                continue
            if message is None:
                break
            if observed_framing is not None:
                current_framing = observed_framing
            responses = server.handle_jsonrpc_message(message)
            for response in responses:
                _write_with_framing(stdout_stream, response, current_framing)
    finally:
        server.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CHEHAB MCP server")
    parser.add_argument("--workspace-root", default=".", help="Workspace root path")
    parser.add_argument("--build-dir", default="build", help="Build directory path (relative to workspace)")
    parser.add_argument("--egraphs-dir", default="egraphs", help="Egraphs directory path (relative to workspace)")
    parser.add_argument(
        "--default-timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="Default command timeout seconds",
    )
    parser.add_argument("--max-output-bytes", type=int, default=2_000_000, help="Max bytes captured per stream")
    parser.add_argument(
        "--max-content-length",
        type=int,
        default=DEFAULT_MAX_CONTENT_LENGTH,
        help="Max accepted JSON-RPC Content-Length bytes",
    )
    parser.add_argument("--max-workers", type=int, default=4, help="Background worker pool size")
    parser.add_argument(
        "--cleanup-tmp-files",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_CLEANUP_TMP_FILES,
        help="Delete per-call temp files (RL optimizer outputs) when work finishes",
    )
    parser.add_argument(
        "--cleanup-veclang-runs",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_CLEANUP_VECLANG_RUNS,
        help="Delete per-call build/veclang_runs/<uuid>/ directories when work finishes",
    )
    parser.add_argument(
        "--stdio-header-timeout",
        type=float,
        default=None,
        help="Optional timeout (seconds) for reading JSON-RPC headers from stdin",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    workspace_root = Path(args.workspace_root).resolve()
    build_dir = Path(args.build_dir)
    if not build_dir.is_absolute():
        build_dir = workspace_root / build_dir

    egraphs_dir = Path(args.egraphs_dir)
    if not egraphs_dir.is_absolute():
        egraphs_dir = workspace_root / egraphs_dir

    config = ServerConfig.create(
        workspace_root=workspace_root,
        build_dir=build_dir,
        egraphs_dir=egraphs_dir,
        default_timeout_seconds=args.default_timeout,
        max_output_bytes=args.max_output_bytes,
        max_content_length=args.max_content_length,
        max_workers=args.max_workers,
        cleanup_tmp_files=args.cleanup_tmp_files,
        cleanup_veclang_runs=args.cleanup_veclang_runs,
        stdio_header_timeout_seconds=args.stdio_header_timeout,
    )
    run_stdio_server(config)


__all__ = [
    "FRAMING_NDJSON",
    "FRAMING_CONTENT_LENGTH",
    "read_jsonrpc_message",
    "read_jsonrpc_message_auto",
    "write_jsonrpc_message",
    "write_jsonrpc_message_ndjson",
    "run_stdio_server",
    "parse_args",
    "main",
]
