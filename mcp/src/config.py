"""Configuration objects for the CHEHAB MCP server."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from constants import (
    DEFAULT_CLEANUP_TMP_FILES,
    DEFAULT_CLEANUP_VECLANG_RUNS,
    DEFAULT_JOB_SHUTDOWN_TIMEOUT_SECONDS,
    DEFAULT_MAX_CONTENT_LENGTH,
    DEFAULT_MAX_ERROR_MESSAGE_LENGTH,
    DEFAULT_MAX_OUTPUT_BYTES,
    DEFAULT_MAX_WORKERS,
    DEFAULT_STDIO_HEADER_TIMEOUT_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
    SUPPORTED_PROTOCOL_VERSION,
)


@dataclass(frozen=True)
class ServerConfig:
    """Runtime configuration for server and adapters."""

    workspace_root: Path
    build_dir: Path
    egraphs_dir: Path
    protocol_version: str = SUPPORTED_PROTOCOL_VERSION
    default_timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES
    max_content_length: int = DEFAULT_MAX_CONTENT_LENGTH
    max_workers: int = DEFAULT_MAX_WORKERS
    cleanup_tmp_files: bool = DEFAULT_CLEANUP_TMP_FILES
    cleanup_veclang_runs: bool = DEFAULT_CLEANUP_VECLANG_RUNS
    max_error_message_length: int = DEFAULT_MAX_ERROR_MESSAGE_LENGTH
    stdio_header_timeout_seconds: float | None = DEFAULT_STDIO_HEADER_TIMEOUT_SECONDS
    job_shutdown_timeout_seconds: float = DEFAULT_JOB_SHUTDOWN_TIMEOUT_SECONDS

    @staticmethod
    def create(
        workspace_root: Path,
        build_dir: Path | None = None,
        egraphs_dir: Path | None = None,
        default_timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        max_content_length: int = DEFAULT_MAX_CONTENT_LENGTH,
        max_workers: int = DEFAULT_MAX_WORKERS,
        cleanup_tmp_files: bool = DEFAULT_CLEANUP_TMP_FILES,
        cleanup_veclang_runs: bool = DEFAULT_CLEANUP_VECLANG_RUNS,
        max_error_message_length: int = DEFAULT_MAX_ERROR_MESSAGE_LENGTH,
        stdio_header_timeout_seconds: float | None = DEFAULT_STDIO_HEADER_TIMEOUT_SECONDS,
        job_shutdown_timeout_seconds: float = DEFAULT_JOB_SHUTDOWN_TIMEOUT_SECONDS,
    ) -> "ServerConfig":
        resolved_workspace = workspace_root.resolve()
        resolved_build = (build_dir or resolved_workspace / "build").resolve()
        resolved_egraphs = (egraphs_dir or resolved_workspace / "egraphs").resolve()

        return ServerConfig(
            workspace_root=resolved_workspace,
            build_dir=resolved_build,
            egraphs_dir=resolved_egraphs,
            default_timeout_seconds=default_timeout_seconds,
            max_output_bytes=max_output_bytes,
            max_content_length=max_content_length,
            max_workers=max_workers,
            cleanup_tmp_files=cleanup_tmp_files,
            cleanup_veclang_runs=cleanup_veclang_runs,
            max_error_message_length=max_error_message_length,
            stdio_header_timeout_seconds=stdio_header_timeout_seconds,
            job_shutdown_timeout_seconds=job_shutdown_timeout_seconds,
        )
