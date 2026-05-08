"""Environment-driven settings for the Chehab agent.

Values are read once on import. Override via env vars or by passing an explicit
``Settings`` instance to the agent/MCP client factories.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_MODEL = "openrouter:qwen/qwen3-235b-a22b-2507"


def _env_path(name: str, default: Path) -> Path:
    raw = os.environ.get(name)
    return Path(raw).expanduser().resolve() if raw else default


def _default_workspace_root() -> Path:
    """Locate the Chehab workspace root.

    Resolution order:
    1. ``CHEHAB_WORKSPACE_ROOT`` env var.
    2. Walk up from this file until a directory containing ``mcp/`` and ``benchmarks/`` is found.
    3. Fall back to the current working directory.
    """
    env = os.environ.get("CHEHAB_WORKSPACE_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "mcp").is_dir() and (parent / "benchmarks").is_dir():
            return parent
    return Path.cwd().resolve()


@dataclass(frozen=True)
class Settings:
    workspace_root: Path = field(default_factory=_default_workspace_root)
    build_dir: Path = field(default_factory=lambda: _env_path("CHEHAB_BUILD_DIR", Path("build")))
    egraphs_dir: Path = field(default_factory=lambda: _env_path("CHEHAB_EGRAPHS_DIR", Path("egraphs")))

    model: str = field(default_factory=lambda: os.environ.get("CHEHAB_AGENT_MODEL", DEFAULT_MODEL))
    mcp_server_cmd: str = field(
        default_factory=lambda: os.environ.get("CHEHAB_MCP_SERVER_CMD", "chehab-mcp-server")
    )
    mcp_server_extra_args: tuple[str, ...] = field(default_factory=tuple)

    default_timeout_seconds: float = field(
        default_factory=lambda: float(os.environ.get("CHEHAB_AGENT_TIMEOUT", "600"))
    )
    max_iterations: int = field(
        default_factory=lambda: int(os.environ.get("CHEHAB_AGENT_MAX_ITERATIONS", "4"))
    )
    execution_runs: int = field(
        default_factory=lambda: int(os.environ.get("CHEHAB_AGENT_EXECUTION_RUNS", "5"))
    )

    def absolute_build_dir(self) -> Path:
        return self.build_dir if self.build_dir.is_absolute() else self.workspace_root / self.build_dir

    def absolute_egraphs_dir(self) -> Path:
        return self.egraphs_dir if self.egraphs_dir.is_absolute() else self.workspace_root / self.egraphs_dir
