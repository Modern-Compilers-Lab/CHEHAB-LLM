"""OpenAI Codex CLI adapter (``codex exec --json``).

Without ``--json`` codex block-buffers stdout when piped, so the UI sees
nothing until the run completes. With ``--json`` codex emits one JSONL
event per line, which we translate into the standard SSE vocabulary.

JSONL shapes we care about::

    {"type":"thread.started","thread_id":"..."}
    {"type":"turn.started"}
    {"type":"item.started","item":{"id":"item_1","type":"command_execution",
        "command":"...","status":"in_progress"}}
    {"type":"item.completed","item":{"id":"item_0","type":"reasoning","text":"..."}}
    {"type":"item.completed","item":{"id":"item_4","type":"agent_message","text":"..."}}
    {"type":"turn.completed","usage":{...}}

Item types we map:

- ``reasoning`` -> ``thinking`` token deltas
- ``agent_message`` -> ``token`` deltas
- ``command_execution`` (started) -> ``tool_call`` partial
- ``command_execution`` (completed) -> ``tool_call`` final + ``tool_result``
- ``mcp_tool_call`` -> ``tool_call`` / ``tool_result`` (best-effort)

Anything else falls through as a token containing the raw item text so the
operator still sees it.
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
    "not authorized",
    "authentication failed",
)


class CodexAdapter:
    name = "codex"
    label = "OpenAI Codex (codex CLI)"
    default_model = "gpt-5.2"
    supports_mcp = True
    retry_markers = _RETRY
    fatal_markers = _FATAL
    prompt_template_name = "codex_fhe_optimizer_prompt.txt"

    models = (
        ModelInfo("gpt-5.2", "GPT-5.2", "default"),
        ModelInfo("o4-mini", "o4-mini"),
        ModelInfo("o3", "o3"),
        ModelInfo("gpt-5", "GPT-5", "requires API subscription"),
        ModelInfo("gpt-5.3", "GPT-5.3", "requires API subscription"),
    )

    def check_available(self) -> None:
        if shutil.which("codex") is None:
            raise AdapterUnavailable(
                "`codex` CLI not found on PATH. Install the OpenAI Codex CLI."
            )

    def build_command(self, ctx: ProviderContext) -> SpawnedProcess:
        if ctx.resume_thread_id:
            return self._build_resume_command(ctx)
        cmd: list[str] = ["codex", "exec", "--cd", str(ctx.workdir)]
        # Workdirs under /app/chehab-llm/agentic-approach are not git repos in
        # the container image; codex refuses to run outside a trusted dir without this.
        cmd.append("--skip-git-repo-check")
        if ctx.full_auto:
            # The Docker container is already the sandbox; wrapping every shell
            # call in bwrap (the default --sandbox modes) fails with
            # "No permissions to create a new namespace" because Docker blocks
            # unprivileged user namespaces. Bypass codex's bwrap layer.
            cmd.append("--dangerously-bypass-approvals-and-sandbox")
        if ctx.model:
            cmd.extend(["-m", ctx.model])
        # Stream JSONL events to stdout so we can drive the UI in real time.
        # Without this, codex block-buffers prose output when piped.
        cmd.append("--json")
        cmd.extend(["-o", str(ctx.message_path)])
        cmd.extend(ctx.extra_args)
        cmd.append("-")  # read prompt from stdin
        return SpawnedProcess(
            cmd=cmd,
            cwd=str(ctx.workdir),
            env={},
            stdin_input=ctx.prompt_template,
        )

    def _build_resume_command(self, ctx: ProviderContext) -> SpawnedProcess:
        """Construct ``codex exec resume <thread_id> -`` for session continuation.

        The resume subcommand inherits sandbox + cwd from the original session
        record, so we only re-pass options codex documents on resume (--json,
        --skip-git-repo-check, -m, -o). The continuation prompt arrives via
        stdin so we don't have to worry about shell-escaping it.
        """
        cmd: list[str] = ["codex", "exec", "resume"]
        cmd.append("--skip-git-repo-check")
        if ctx.full_auto:
            # Match the bypass used in build_command — the container is the
            # sandbox; bwrap fails inside Docker.
            cmd.append("--dangerously-bypass-approvals-and-sandbox")
        if ctx.model:
            cmd.extend(["-m", ctx.model])
        cmd.append("--json")
        cmd.extend(["-o", str(ctx.message_path)])
        cmd.extend(ctx.extra_args)
        cmd.append(str(ctx.resume_thread_id))
        cmd.append("-")  # read continuation prompt from stdin
        return SpawnedProcess(
            cmd=cmd,
            cwd=str(ctx.workdir),
            env={},
            stdin_input=ctx.prompt_template,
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
            # Non-JSON noise (banner, warnings) — surface as token so the
            # user still sees it rather than dropping it silently.
            yield ("token", {"delta": s + "\n"})
            return

        kind = obj.get("type")

        if kind == "thread.started":
            sid = obj.get("thread_id", "")
            # provider_session is what the UI listens for to enable the
            # "Continue" button on stream errors. Emit it BEFORE the visual
            # tool_call so the client has the id even if the run dies in the
            # next ms.
            if sid:
                yield (
                    "provider_session",
                    {"provider": self.name, "thread_id": sid, "resumable": True},
                )
            init_id = f"codex-init-{sid[:8] or 'x'}"
            yield (
                "tool_call",
                {
                    "id": init_id,
                    "tool": "codex.session.init",
                    "args": {"thread_id": sid},
                    "partial": False,
                },
            )
            yield (
                "tool_result",
                {"id": init_id, "result": {"thread_id": sid}, "error": None},
            )
            return

        if kind == "turn.started":
            return

        if kind == "turn.completed":
            usage = obj.get("usage")
            if usage:
                yield (
                    "tool_call",
                    {
                        "id": "codex-usage",
                        "tool": "codex.session.usage",
                        "args": usage,
                        "partial": False,
                    },
                )
                yield (
                    "tool_result",
                    {"id": "codex-usage", "result": usage, "error": None},
                )
            return

        if kind in ("item.started", "item.completed"):
            item = obj.get("item") or {}
            yield from _parse_item(item, completed=(kind == "item.completed"), scratch=scratch)
            return

        if kind == "error":
            msg = obj.get("message") or obj.get("error") or s
            yield ("error", {"message": str(msg), "kind": "provider_error"})
            return

        # Unknown event — pass through as token so it's visible.
        yield ("token", {"delta": s + "\n"})

    def parse_stderr_line(
        self, line: str, scratch: dict[str, Any]
    ) -> Iterable[AgentStreamEventTuple]:
        s = line.strip()
        if not s:
            return
        low = s.lower()
        if any(m in low for m in _FATAL):
            yield ("error", {"message": s, "kind": "provider_fatal"})


def _parse_item(
    item: dict[str, Any], *, completed: bool, scratch: dict[str, Any]
) -> Iterable[AgentStreamEventTuple]:
    """Map a codex JSONL ``item`` payload to SSE events.

    ``scratch`` carries per-item state across started/completed pairs:
    - ``emitted_text`` per item id, so reasoning / agent_message that arrive
      only at completion are emitted exactly once.
    """
    item_type = item.get("type") or ""
    item_id = str(item.get("id") or "codex-item")
    emitted: dict[str, int] = scratch.setdefault("emitted_len", {})

    if item_type == "reasoning":
        text = item.get("text") or ""
        prev = emitted.get(item_id, 0)
        if completed and len(text) > prev:
            delta = text[prev:]
            emitted[item_id] = len(text)
            if delta:
                yield ("thinking", {"delta": delta})
        return

    if item_type == "agent_message":
        text = item.get("text") or ""
        prev = emitted.get(item_id, 0)
        if completed and len(text) > prev:
            delta = text[prev:]
            emitted[item_id] = len(text)
            if delta:
                yield ("token", {"delta": delta})
        return

    if item_type == "command_execution":
        cmd = item.get("command") or ""
        if not completed:
            yield (
                "tool_call",
                {
                    "id": item_id,
                    "tool": "codex.command_execution",
                    "args": {"command": cmd},
                    "partial": True,
                },
            )
            return
        # completed
        yield (
            "tool_call",
            {
                "id": item_id,
                "tool": "codex.command_execution",
                "args": {"command": cmd},
                "partial": False,
            },
        )
        exit_code = item.get("exit_code")
        output = item.get("aggregated_output") or ""
        status = item.get("status") or ""
        is_error = status == "failed" or (exit_code not in (0, None))
        yield (
            "tool_result",
            {
                "id": item_id,
                "result": None if is_error else {"exit_code": exit_code, "output": output},
                "error": output if is_error else None,
            },
        )
        return

    if item_type == "mcp_tool_call":
        tool_name = item.get("tool") or item.get("name") or "mcp_tool"
        args = item.get("arguments") or item.get("args")
        if not completed:
            yield (
                "tool_call",
                {"id": item_id, "tool": str(tool_name), "args": args, "partial": True},
            )
            return
        yield (
            "tool_call",
            {"id": item_id, "tool": str(tool_name), "args": args, "partial": False},
        )
        result = item.get("result")
        error = item.get("error")
        yield (
            "tool_result",
            {"id": item_id, "result": None if error else result, "error": error},
        )
        return

    # Unknown item type — emit a placeholder tool call on completion so it's
    # visible in the trace without spamming the prose stream.
    if completed:
        yield (
            "tool_call",
            {
                "id": item_id,
                "tool": f"codex.{item_type or 'item'}",
                "args": item,
                "partial": False,
            },
        )


register_adapter(CodexAdapter())
