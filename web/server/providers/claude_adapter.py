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
            "--include-partial-messages",
            "--add-dir",
            str(ctx.workdir),
        ]
        # When resuming a prior session, claude -p picks up its full history
        # via --resume <session_id>. The continuation prompt is still passed
        # via stdin like the initial prompt.
        if ctx.resume_thread_id:
            cmd.extend(["--resume", ctx.resume_thread_id])
        # Attach the chehab MCP server so Claude can call FHE tools directly
        # (run_veclang_expression, verify_equivalence, etc.) instead of
        # falling back to Bash. The workspace root is two levels up from the
        # agentic workdir: <workspace>/chehab-llm/agentic-approach → <workspace>.
        if shutil.which("chehab-mcp-server"):
            workspace_root = ctx.workdir.parent.parent
            mcp_cfg = json.dumps({
                "mcpServers": {
                    "chehab": {
                        "command": "chehab-mcp-server",
                        "args": ["--workspace-root", str(workspace_root)],
                    }
                }
            })
            cmd.extend(["--mcp-config", mcp_cfg])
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
            yield ("token", {"delta": line + "\n"})
            return

        kind = obj.get("type")

        if kind == "system":
            subtype = obj.get("subtype")
            if subtype == "init":
                sid = obj.get("session_id", "x")
                # Surface the session id so the UI can offer a "Continue"
                # button if the stream errors mid-run. Emit BEFORE the
                # visual tool_call so the client has the id immediately.
                if sid and sid != "x":
                    yield (
                        "provider_session",
                        {"provider": self.name, "thread_id": sid, "resumable": True},
                    )
                init_id = f"claude-init-{sid[:8]}"
                yield (
                    "tool_call",
                    {
                        "id": init_id,
                        "tool": "claude.session.init",
                        "args": {"cwd": obj.get("cwd"), "model": obj.get("model")},
                        "partial": False,
                    },
                )
                yield (
                    "tool_result",
                    {"id": init_id, "result": {"session_id": sid}, "error": None},
                )
            return

        if kind == "stream_event":
            # --include-partial-messages exposes raw API SSE events wrapped here.
            # We use these for real-time text/thinking/tool_use streaming and
            # ignore the batched "assistant" messages to avoid duplicate output.
            event = obj.get("event") or {}
            etype = event.get("type")
            blocks: dict[int, dict] = scratch.setdefault("blocks", {})

            if etype == "content_block_start":
                index = event.get("index", 0)
                block = event.get("content_block") or {}
                btype = block.get("type", "")
                if btype == "tool_use":
                    tc_id = str(block.get("id") or f"tc-{index}")
                    blocks[index] = {
                        "type": "tool_use",
                        "id": tc_id,
                        "name": block.get("name", ""),
                        "input_buf": "",
                    }
                    # Announce the tool call immediately so the UI shows it running.
                    yield (
                        "tool_call",
                        {"id": tc_id, "tool": blocks[index]["name"], "args": None, "partial": True},
                    )
                else:
                    blocks[index] = {"type": btype}

            elif etype == "content_block_delta":
                index = event.get("index", 0)
                delta = event.get("delta") or {}
                dtype = delta.get("type", "")
                if dtype == "text_delta":
                    txt = delta.get("text", "")
                    if txt:
                        yield ("token", {"delta": txt})
                elif dtype == "thinking_delta":
                    tk = delta.get("thinking", "")
                    if tk:
                        yield ("thinking", {"delta": tk})
                elif dtype == "input_json_delta":
                    blk = blocks.get(index, {})
                    if blk.get("type") == "tool_use":
                        blk["input_buf"] = blk.get("input_buf", "") + delta.get("partial_json", "")

            elif etype == "content_block_stop":
                index = event.get("index", 0)
                blk = blocks.pop(index, {})
                if blk.get("type") == "tool_use":
                    try:
                        args = json.loads(blk.get("input_buf") or "{}")
                    except json.JSONDecodeError:
                        args = {"_raw": blk.get("input_buf", "")}
                    yield (
                        "tool_call",
                        {"id": blk["id"], "tool": blk["name"], "args": args, "partial": False},
                    )
            return

        # "assistant" messages are now redundant with stream_event deltas above —
        # skip them to avoid duplicating text/thinking/tool_call events.
        if kind == "assistant":
            return

        if kind == "user":
            msg = obj.get("message") or {}
            for part in msg.get("content") or []:
                if part.get("type") == "tool_result":
                    content = part.get("content")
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
