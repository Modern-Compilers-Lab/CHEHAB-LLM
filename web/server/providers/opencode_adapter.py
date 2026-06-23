"""OpenCode CLI adapter (``opencode run --format json``).

Opencode emits one JSON object per line when invoked with ``--format json``.
Each event carries a top-level ``type`` (``step_start`` / ``text`` /
``tool_use`` / ``step_finish`` / ``error``) and a ``sessionID`` we capture
to support session resume via ``opencode run --session <id>``.

Event shapes (abridged)::

    {"type":"step_start","sessionID":"ses_…","part":{"type":"step-start"}}
    {"type":"text","sessionID":"ses_…","part":{"text":"Hi!","time":{...}}}
    {"type":"tool_use","sessionID":"ses_…",
        "part":{"tool":"bash","callID":"functions.bash:0",
            "state":{"status":"completed","input":{...},"output":"…"}}}
    {"type":"step_finish","sessionID":"ses_…",
        "part":{"reason":"stop","tokens":{...},"cost":0.005}}
    {"type":"error","sessionID":"ses_…","error":{"name":"…","data":{...}}}

We translate these to the standard SSE vocabulary:

- ``provider_session`` (once on first sessionID seen)
- ``token`` / ``tool_call`` / ``tool_result`` / ``error``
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

# Well under Linux ARG_MAX (~128KB) with headroom for env vars.
_ARG_SAFE_BYTES = 64 * 1024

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
    "not authorized",
    "authentication failed",
)


class OpenCodeAdapter:
    name = "opencode"
    label = "OpenCode CLI"
    default_model = None
    supports_mcp = True
    retry_markers = _RETRY
    fatal_markers = _FATAL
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
            "openrouter/anthropic/claude-sonnet-4.6",
            "Sonnet 4.6 (OpenRouter)",
            "OpenRouter · Anthropic",
        ),
    )

    def check_available(self) -> None:
        if shutil.which("opencode") is None:
            raise AdapterUnavailable(
                "`opencode` CLI not found on PATH. Install OpenCode."
            )

    def build_command(self, ctx: ProviderContext) -> SpawnedProcess:
        cmd: list[str] = ["opencode", "run", "--dir", str(ctx.workdir)]
        cmd.extend(["--format", "json"])
        if ctx.full_auto:
            cmd.append("--dangerously-skip-permissions")
        if ctx.model:
            cmd.extend(["--model", ctx.model])
        # Resume an existing session by id. Note: --session takes the id,
        # --continue would only resume "the last session" without an id.
        if ctx.resume_thread_id:
            cmd.extend(["--session", ctx.resume_thread_id])
        cmd.extend(ctx.extra_args)

        # Opencode consumes the prompt as a positional arg. For huge prompts
        # (above ~64KB) we pass the substitution token so the rendered argv
        # stays compact — Opencode inlines the file contents at dispatch time.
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

    def parse_stdout_line(
        self, line: str, scratch: dict[str, Any]
    ) -> Iterable[AgentStreamEventTuple]:
        s = line.strip()
        if not s:
            return
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            # Pre-init banner / non-JSON noise — surface as token so the
            # operator still sees it.
            yield ("token", {"delta": s + "\n"})
            return

        # Capture the session id once so the UI can offer a Continue button
        # if the stream errors out partway through.
        sid = obj.get("sessionID")
        if sid and not scratch.get("provider_session_emitted"):
            scratch["provider_session_emitted"] = True
            scratch["session_id"] = sid
            yield (
                "provider_session",
                {"provider": self.name, "thread_id": sid, "resumable": True},
            )

        kind = obj.get("type")
        part = obj.get("part") or {}

        if kind == "text":
            text = part.get("text") or ""
            if text:
                yield ("token", {"delta": text + "\n"})
            return

        if kind == "tool_use":
            tool_name = part.get("tool") or "tool"
            call_id = str(part.get("callID") or part.get("id") or f"oc-{id(part)}")
            state = part.get("state") or {}
            status = state.get("status") or "in_progress"
            args = state.get("input")
            yield (
                "tool_call",
                {
                    "id": call_id,
                    "tool": str(tool_name),
                    "args": args,
                    "partial": status not in ("completed", "failed", "error"),
                },
            )
            if status in ("completed", "failed", "error"):
                output = state.get("output")
                exit_code = state.get("exit") if "exit" in state else None
                error = state.get("error")
                is_error = status != "completed" or (
                    exit_code is not None and exit_code != 0
                )
                yield (
                    "tool_result",
                    {
                        "id": call_id,
                        "result": None if is_error else output,
                        "error": error or (output if is_error else None),
                    },
                )
            return

        if kind == "step_start":
            return

        if kind == "step_finish":
            tokens = part.get("tokens")
            cost = part.get("cost")
            if tokens or cost is not None:
                yield (
                    "tool_call",
                    {
                        "id": f"opencode-step-{part.get('id') or 'x'}",
                        "tool": "opencode.step.usage",
                        "args": {"tokens": tokens, "cost": cost, "reason": part.get("reason")},
                        "partial": False,
                    },
                )
                yield (
                    "tool_result",
                    {
                        "id": f"opencode-step-{part.get('id') or 'x'}",
                        "result": {"tokens": tokens, "cost": cost},
                        "error": None,
                    },
                )
            return

        if kind == "error":
            err = obj.get("error") or {}
            message = err.get("data", {}).get("message") if isinstance(err.get("data"), dict) else None
            message = message or err.get("name") or "opencode error"
            yield ("error", {"message": str(message), "kind": "provider_error"})
            return

        # Unknown event — keep visible without polluting the answer stream.
        yield (
            "tool_call",
            {
                "id": f"opencode-{kind or 'event'}-{id(obj)}",
                "tool": f"opencode.{kind or 'event'}",
                "args": obj,
                "partial": False,
            },
        )

    def parse_stderr_line(
        self, line: str, scratch: dict[str, Any]
    ) -> Iterable[AgentStreamEventTuple]:
        s = line.strip()
        if not s:
            return
        low = s.lower()
        if any(m in low for m in _FATAL):
            yield ("error", {"message": s, "kind": "provider_fatal"})


register_adapter(OpenCodeAdapter())
