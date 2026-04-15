"""HTTP transport for CHEHAB MCP server (JSON-RPC over POST)."""

import argparse
import asyncio
from pathlib import Path
from typing import Any

from config import ServerConfig
from constants import (
    DEFAULT_CLEANUP_TMP_FILES,
    DEFAULT_CLEANUP_VECLANG_RUNS,
    DEFAULT_MAX_CONTENT_LENGTH,
    DEFAULT_TIMEOUT_SECONDS,
)
from jsonrpc import INVALID_REQUEST, PARSE_ERROR, make_error

from .core import ChehabMCPServer


def create_app(config: ServerConfig):
    """Build a FastAPI app exposing the MCP endpoint at /mcp."""
    try:
        from contextlib import asynccontextmanager

        from fastapi import FastAPI, Request, Response
        from fastapi.responses import JSONResponse
    except ImportError as exc:  # pragma: no cover - exercised when HTTP deps are missing.
        raise RuntimeError(
            "HTTP mode requires extra dependencies. Install with: uv sync --extra http"
        ) from exc

    server = ChehabMCPServer(config)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        server.close()

    app = FastAPI(title="CHEHAB MCP Server", version="0.1.0", lifespan=lifespan)

    @app.post("/mcp")
    async def mcp_endpoint(request: Request):
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                cl_int = int(content_length)
            except ValueError:
                cl_int = 0
            if cl_int > config.max_content_length:
                return JSONResponse(
                    make_error(
                        None,
                        INVALID_REQUEST,
                        f"Content-Length {cl_int} exceeds max {config.max_content_length}",
                    ),
                    status_code=413,
                )

        try:
            message: Any = await request.json()
        except Exception as exc:  # pylint: disable=broad-except
            # JSON-RPC parse errors are returned as payload errors, not HTTP 4xx.
            return JSONResponse(make_error(None, PARSE_ERROR, "Parse error", {"details": str(exc)}))

        responses = await asyncio.to_thread(server.handle_jsonrpc_message, message)
        if not responses:
            return Response(status_code=204)

        payload = responses if isinstance(message, list) else responses[0]
        return JSONResponse(payload)

    return app


def run_http_server(config: ServerConfig, host: str, port: int) -> None:
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover - exercised when HTTP deps are missing.
        raise RuntimeError(
            "HTTP mode requires extra dependencies. Install with: uv sync --extra http"
        ) from exc

    app = create_app(config)
    uvicorn.run(app, host=host, port=port)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CHEHAB MCP server (HTTP transport)")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind host")
    parser.add_argument("--port", type=int, default=8000, help="HTTP bind port")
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
    )
    run_http_server(config=config, host=args.host, port=args.port)


__all__ = ["create_app", "run_http_server", "parse_args", "main"]
