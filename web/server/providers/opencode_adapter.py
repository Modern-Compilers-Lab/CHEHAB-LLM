"""OpenCode CLI adapter (``opencode run``).

OpenCode takes the prompt as a **positional argument**, not stdin. For
very large prompts we pass OpenCode's ``{file:PATH}`` substitution token
so the argv stays under Linux ``ARG_MAX``. The line-parsing heuristic is
shared with Codex; that's the reason this class inherits from
:class:`CodexAdapter`.
"""

from __future__ import annotations

import shutil
from typing import Any, Iterable

from .base import (
    AdapterUnavailable,
    AgentStreamEventTuple,
    ModelInfo,
    ProviderContext,
    SpawnedProcess,
)
from .codex_adapter import CodexAdapter
from .registry import register_adapter


# Well under Linux ARG_MAX (~128KB) with headroom for env vars.
_ARG_SAFE_BYTES = 64 * 1024


class OpenCodeAdapter(CodexAdapter):
    name = "opencode"
    label = "OpenCode CLI"
    default_model = None
    supports_mcp = True
    prompt_template_name = "opencode_fhe_optimizer_tools_only_prompt.txt"

    models = (
        ModelInfo(
            "openrouter/moonshotai/kimi-k2-thinking",
            "Kimi K2 thinking",
            "OpenRouter · Moonshot AI",
        ),
        ModelInfo(
            "openrouter/moonshotai/kimi-k2",
            "Kimi K2",
            "OpenRouter · Moonshot AI",
        ),
        ModelInfo(
            "anthropic/claude-sonnet-4-6",
            "Sonnet 4.6 via OpenCode",
        ),
    )

    def check_available(self) -> None:
        if shutil.which("opencode") is None:
            raise AdapterUnavailable(
                "`opencode` CLI not found on PATH. Install OpenCode."
            )

    def build_command(self, ctx: ProviderContext) -> SpawnedProcess:
        cmd: list[str] = ["opencode", "run", "--dir", str(ctx.workdir)]
        if ctx.full_auto:
            # opencode renamed this flag in v1.x — --skip-permissions was the old name
            # and is now rejected by the CLI. The current correct flag is:
            cmd.append("--dangerously-skip-permissions")
        if ctx.model:
            cmd.extend(["--model", ctx.model])
        cmd.extend(ctx.extra_args)

        # OpenCode consumes the prompt as a positional arg. For huge prompts
        # (above ~64KB) we pass the substitution token so the rendered argv
        # stays compact — OpenCode inlines the file contents at dispatch time.
        prompt_bytes = len(ctx.prompt_template.encode("utf-8", errors="replace"))
        if prompt_bytes > _ARG_SAFE_BYTES:
            cmd.append(f"{{file:{ctx.prompt_path}}}")
        else:
            cmd.append(ctx.prompt_template)

        return SpawnedProcess(
            cmd=cmd,
            cwd=str(ctx.workdir),
            env={},
            stdin_input=None,  # opencode does not read prompt from stdin
        )


register_adapter(OpenCodeAdapter())
