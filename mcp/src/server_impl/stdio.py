"""Stdio transport and CLI entrypoint for CHEHAB MCP server."""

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


def read_jsonrpc_message(
    stream,
    max_content_length: int | None = None,
    header_timeout: float | None = None,
) -> Any | None:
    """Read one Content-Length framed JSON-RPC message from stream."""
    headers: dict[str, str] = {}
    line = b""
    while True:
        line = _readline_with_timeout(stream, header_timeout)
        if not line:
            return None
        if line in (b"\r\n", b"\n"):
            continue
        break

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


def write_jsonrpc_message(stream, payload: dict[str, Any]) -> None:
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
    stream.write(header)
    stream.write(body)
    stream.flush()


def run_stdio_server(config: ServerConfig, stdin=None, stdout=None) -> None:
    server = ChehabMCPServer(config)
    stdin_stream = stdin if stdin is not None else sys.stdin.buffer
    stdout_stream = stdout if stdout is not None else sys.stdout.buffer

    try:
        while True:
            try:
                message = read_jsonrpc_message(
                    stdin_stream,
                    max_content_length=config.max_content_length,
                    header_timeout=config.stdio_header_timeout_seconds,
                )
            except TimeoutError:
                # Idle timeout on a client that went silent mid-frame: close
                # the server instead of blocking the thread forever.
                break
            except (ValueError, json.JSONDecodeError) as exc:
                write_jsonrpc_message(
                    stdout_stream,
                    make_error(None, PARSE_ERROR, "Parse error", {"details": str(exc)}),
                )
                continue
            if message is None:
                break
            responses = server.handle_jsonrpc_message(message)
            for response in responses:
                write_jsonrpc_message(stdout_stream, response)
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
    "read_jsonrpc_message",
    "write_jsonrpc_message",
    "run_stdio_server",
    "parse_args",
    "main",
]
