"""Claude Code CLI adapter (``claude -p``).

Invocation mirrors ``scripts/run_agentic_fhe_benchmarks.py`` but adds
``--output-format stream-json --verbose`` so the CLI emits one JSON
object per message event. Each line looks like:

```json
{"type": "system", "subtype": "init", "cwd": "...", "session_id": "..."}
{"type": "assistant", "message": {"content": [{"type": "text", "text": "..."}]}}
{"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "...", "input": {...}, "id": "..."}]}}
{"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "...", "content": "..."}]}}
{"type": "result", "subtype": "success", "result": "..."}
```

We translate these to our standard event vocabulary:

- Text content -> ``token``
- Thinking content -> ``thinking``
- ``tool_use`` -> ``tool_call``
- ``tool_result`` -> ``tool_result``
- ``result`` -> ``provider_result`` (no-op; ``stream_iter`` emits ``done``)
"""

from __future__ import annotations

import json
import logging
import shutil
from typing import Any, Iterable

from .base import (
    AdapterUnavailable,
    AgentStreamEventTuple,
    ModelInfo,
    ProviderContext,
    SpawnedProcess,
)
from .registry import register_adapter

log = logging.getLogger(__name__)

_RETRY = (
    "stream disconnected before completion",
    "error sending request for url",
    "temporarily unavailable",
    "connection reset",
    "timed out",
    "retrying sampling request",
)

_FATAL = (
    "invalid api key",
    "authentication failed",
    "permission denied",
    "not authorized",
)


class ClaudeAdapter:
    name = "claude"
    label = "Claude Code (claude CLI)"
    default_model = None  # let the CLI pick its default; override via ctx.model
    supports_mcp = True
    retry_markers = _RETRY
    fatal_markers = _FATAL
    prompt_template_name = "claude_fhe_optimizer_prompt.txt"

    # Curated model menu. Add a line to extend; users can also submit any
    # model id via the "custom..." UI option, which the backend accepts.
    models = (
        ModelInfo("claude-opus-4-7", "Opus 4.7", "strongest reasoning"),
        ModelInfo("claude-sonnet-4-6", "Sonnet 4.6", "balanced"),
        ModelInfo("claude-haiku-4-5-20251001", "Haiku 4.5", "fastest"),
    )

    def check_available(self) -> None:
        if shutil.which("claude") is None:
            raise AdapterUnavailable(
                "`claude` CLI not found on PATH. Install Claude Code: "
                "https://claude.com/claude-code (the download page)."
            )

    def build_command(self, ctx: ProviderContext) -> SpawnedProcess:
        cmd: list[str] = [
            "claude",
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--add-dir",
            str(ctx.workdir),
        ]
        if ctx.full_auto:
            cmd.extend(["--permission-mode", "bypassPermissions"])
        if ctx.model:
            cmd.extend(["--model", ctx.model])
        cmd.extend(ctx.extra_args)
        return SpawnedProcess(
            cmd=cmd,
            cwd=str(ctx.workdir),
            env={},  # caller merges with os.environ
            stdin_input=ctx.prompt_template,
        )

    def parse_stdout_line(
        self, line: str, scratch: dict[str, Any]
    ) -> Iterable[AgentStreamEventTuple]:
        line = line.strip()
        if not line:
            return
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            # Not JSON - treat as a raw token delta so the user still sees
            # something when the CLI falls back to plain text mid-run.
            yield ("token", {"delta": line + "\n"})
            return

        kind = obj.get("type")
        if kind == "system":
            # init / status messages: surface once as a tool-trace note.
            subtype = obj.get("subtype")
            if subtype == "init":
                yield (
                    "tool_call",
                    {
                        "id": f"claude-init-{obj.get('session_id', 'x')[:8]}",
                        "tool": "claude.session.init",
                        "args": {
                            "cwd": obj.get("cwd"),
                            "model": obj.get("model"),
                        },
                        "partial": False,
                    },
                )
                yield (
                    "tool_result",
                    {
                        "id": f"claude-init-{obj.get('session_id', 'x')[:8]}",
                        "result": {"session_id": obj.get("session_id")},
                        "error": None,
                    },
                )
            return

        if kind == "assistant":
            msg = obj.get("message") or {}
            for part in msg.get("content") or []:
                ptype = part.get("type")
                if ptype == "text":
                    txt = part.get("text") or ""
                    if txt:
                        yield ("token", {"delta": txt})
                elif ptype == "thinking":
                    tk = part.get("thinking") or part.get("text") or ""
                    if tk:
                        yield ("thinking", {"delta": tk})
                elif ptype == "tool_use":
                    yield (
                        "tool_call",
                        {
                            "id": str(part.get("id") or f"tc-{id(part)}"),
                            "tool": part.get("name"),
                            "args": part.get("input"),
                            "partial": False,
                        },
                    )
            return

        if kind == "user":
            msg = obj.get("message") or {}
            for part in msg.get("content") or []:
                if part.get("type") == "tool_result":
                    content = part.get("content")
                    # Claude CLI packs content as a list[{type:text,text:...}]
                    if isinstance(content, list):
                        content = "\n".join(
                            c.get("text", "") for c in content if isinstance(c, dict)
                        )
                    is_error = bool(part.get("is_error"))
                    yield (
                        "tool_result",
                        {
                            "id": str(part.get("tool_use_id") or ""),
                            "result": None if is_error else content,
                            "error": content if is_error else None,
                        },
                    )
            return

        if kind == "result":
            # Final message; the outer stream_iter will append its own `done`.
            # Surface any usage metadata as a tool trace for operator debug.
            subtype = obj.get("subtype")
            if subtype == "success":
                usage = obj.get("usage")
                if usage:
                    yield (
                        "tool_call",
                        {
                            "id": "claude-result",
                            "tool": "claude.session.usage",
                            "args": usage,
                            "partial": False,
                        },
                    )
                    yield (
                        "tool_result",
                        {"id": "claude-result", "result": usage, "error": None},
                    )
            elif subtype in ("error", "error_max_turns"):
                yield (
                    "error",
                    {
                        "message": str(obj.get("error") or obj.get("result") or "claude error"),
                        "kind": subtype,
                    },
                )
            return

        # Anything else (pings, etc.) - ignore.

    def parse_stderr_line(
        self, line: str, scratch: dict[str, Any]
    ) -> Iterable[AgentStreamEventTuple]:
        # claude's stderr is mostly noise; surface only obvious provider
        # errors so the UI can show them before exit.
        stripped = line.strip()
        if not stripped:
            return
        low = stripped.lower()
        if any(m in low for m in _FATAL):
            yield ("error", {"message": stripped, "kind": "provider_fatal"})


register_adapter(ClaudeAdapter())
