"""GitHub Copilot CLI adapter (``copilot -p``).

Non-interactive Copilot runs take the prompt via ``-p <prompt>`` and
require ``--allow-all-tools`` so the agent doesn't block waiting for
tool-approval prompts. Copilot emits plain text to stdout and (on
success) drops a structured final message at ``.message.txt`` next to
our scratch prompt file.

Plugin directories under the workdir (``.copilot-plugin``) are
auto-discovered so skills defined there are loaded on start. Any
explicit ``--plugin-dir`` entries in ``extra_args`` are honoured on top.
"""

from __future__ import annotations

import shutil
from pathlib import Path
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


class CopilotAdapter(CodexAdapter):
    name = "copilot"
    label = "GitHub Copilot CLI"
    default_model = None
    supports_mcp = False
    prompt_template_name = "copilot_fhe_optimizer_tools_only_prompt.txt"

    models = (
        ModelInfo("claude-sonnet-4-6", "Sonnet 4.6 via Copilot"),
        ModelInfo("gpt-5", "GPT-5 via Copilot"),
    )

    def check_available(self) -> None:
        if shutil.which("copilot") is None:
            raise AdapterUnavailable(
                "`copilot` CLI not found on PATH. Install GitHub Copilot CLI: "
                "https://docs.github.com/en/copilot/github-copilot-in-the-cli"
            )

    def build_command(self, ctx: ProviderContext) -> SpawnedProcess:
        cmd: list[str] = [
            "copilot",
            "-p", ctx.prompt_template,
            "--no-color",
            "--no-auto-update",
            # `-s` strips stats so stdout is just the agent's final message.
            "-s",
            "--add-dir", str(ctx.workdir),
        ]
        if ctx.full_auto:
            # Required for non-interactive runs — without them copilot
            # blocks waiting for tool-approval / ask-user responses.
            cmd.extend(["--allow-all-tools", "--no-ask-user"])
        # Auto-discover `.copilot-plugin` dirs under the workdir so bundled
        # skills are loaded; honour additional --plugin-dir in extra_args.
        for plugin_dir in _discover_plugin_dirs(ctx.workdir):
            cmd.extend(["--plugin-dir", str(plugin_dir)])
        if ctx.model:
            cmd.extend(["--model", ctx.model])
        cmd.extend(ctx.extra_args)

        return SpawnedProcess(
            cmd=cmd,
            cwd=str(ctx.workdir),
            env={},
            stdin_input=None,  # copilot reads prompt from -p
        )


def _discover_plugin_dirs(workdir: Path, max_depth: int = 3) -> list[Path]:
    """Return every ``.copilot-plugin`` directory under ``workdir``.

    Depth-limited so we don't walk a huge tree; mirrors the script's
    auto-resolution logic but kept local to the adapter.
    """
    if not workdir.exists():
        return []
    found: list[Path] = []
    try:
        for child in _walk_limited(workdir, max_depth):
            if child.is_dir() and child.name == ".copilot-plugin":
                found.append(child)
    except OSError:
        return []
    return found


def _walk_limited(root: Path, max_depth: int) -> Iterable[Path]:
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack:
        current, depth = stack.pop()
        try:
            entries = list(current.iterdir())
        except OSError:
            continue
        for entry in entries:
            yield entry
            if entry.is_dir() and depth + 1 < max_depth and entry.name != ".git":
                stack.append((entry, depth + 1))


register_adapter(CopilotAdapter())
