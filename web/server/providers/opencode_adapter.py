"""OpenCode CLI adapter.

OpenCode (``opencode run``) is similar to Codex; streaming format also
mixes prose and occasional JSON. This adapter reuses the Codex line
parser for now; a dedicated OpenCode-specific stream format can be
added later as a thin subclass if needed.
"""

from __future__ import annotations

import shutil
from typing import Any, Iterable

from .base import (
    AdapterUnavailable,
    AgentStreamEventTuple,
    ProviderContext,
    SpawnedProcess,
)
from .codex_adapter import CodexAdapter
from .registry import register_adapter


class OpenCodeAdapter(CodexAdapter):
    name = "opencode"
    label = "OpenCode CLI"
    default_model = None
    supports_mcp = True

    def check_available(self) -> None:
        if shutil.which("opencode") is None:
            raise AdapterUnavailable(
                "`opencode` CLI not found on PATH. Install OpenCode."
            )

    def build_command(self, ctx: ProviderContext) -> SpawnedProcess:
        cmd: list[str] = ["opencode", "run"]
        if ctx.full_auto:
            cmd.append("--skip-permissions")
        if ctx.model:
            cmd.extend(["--model", ctx.model])
        cmd.extend(ctx.extra_args)
        return SpawnedProcess(
            cmd=cmd,
            cwd=str(ctx.workdir),
            env={},
            stdin_input=ctx.prompt_template,
        )


register_adapter(OpenCodeAdapter())
