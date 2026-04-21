"""OpenAI Codex CLI adapter (``codex exec``).

Codex emits a mix of prose and small JSON fragments to stdout, plus a
final agent message to ``-o <file>``. For streaming purposes we pass the
raw stdout through as ``token`` deltas (so the user sees the CLI's
reasoning live) and scan for recognisable markers to promote them into
richer event types. Commands used match ``scripts/run_codex_fhe_benchmarks.py``.
"""

from __future__ import annotations

import json
import re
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

# codex prints lines like `tool_call: chehab.egraph_optimize` (approx);
# exact format varies by version. We detect a few common shapes.
_TOOL_CALL_RE = re.compile(r"^(tool_call|calling tool)[:\s]+([A-Za-z0-9_.]+)", re.IGNORECASE)


class CodexAdapter:
    name = "codex"
    label = "OpenAI Codex (codex CLI)"
    default_model = None
    supports_mcp = True
    retry_markers = _RETRY
    fatal_markers = _FATAL
    prompt_template_name = "codex_fhe_optimizer_prompt.txt"

    models = (
        ModelInfo("gpt-5.3", "GPT-5.3", "latest"),
        ModelInfo("gpt-5", "GPT-5"),
        ModelInfo("o4-mini", "o4-mini", "fast reasoning"),
    )

    def check_available(self) -> None:
        if shutil.which("codex") is None:
            raise AdapterUnavailable(
                "`codex` CLI not found on PATH. Install the OpenAI Codex CLI."
            )

    def build_command(self, ctx: ProviderContext) -> SpawnedProcess:
        cmd: list[str] = ["codex", "exec", "--cd", str(ctx.workdir)]
        # Workdirs under /app/chehab-llm/agentic-approach are not git repos in
        # the container image; codex refuses to run outside a trusted dir without this.
        cmd.append("--skip-git-repo-check")
        if ctx.full_auto:
            cmd.append("--full-auto")
        if ctx.model:
            cmd.extend(["-m", ctx.model])
        cmd.extend(["-o", str(ctx.message_path)])
        cmd.extend(ctx.extra_args)
        cmd.append("-")  # read prompt from stdin
        return SpawnedProcess(
            cmd=cmd,
            cwd=str(ctx.workdir),
            env={},
            stdin_input=ctx.prompt_template,
        )

    def parse_stdout_line(
        self, line: str, scratch: dict[str, Any]
    ) -> Iterable[AgentStreamEventTuple]:
        s = line.rstrip()
        if not s:
            # Preserve paragraph breaks.
            yield ("token", {"delta": "\n"})
            return

        tool_match = _TOOL_CALL_RE.search(s)
        if tool_match:
            tool_name = tool_match.group(2)
            ctr = scratch.setdefault("tool_ctr", 0) + 1
            scratch["tool_ctr"] = ctr
            yield (
                "tool_call",
                {
                    "id": f"codex-{ctr}",
                    "tool": tool_name,
                    "args": None,
                    "partial": True,
                },
            )
            # Fall through so the raw line still appears as a token - the
            # user may be scrolling reasoning.
            yield ("token", {"delta": s + "\n"})
            return

        # Try JSON-fragment detection: codex occasionally emits a bare JSON
        # object, which we surface as a tool_result if it has a `result` key.
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                if "result" in obj or "error" in obj:
                    ctr = scratch.get("tool_ctr", 0)
                    yield (
                        "tool_result",
                        {
                            "id": f"codex-{ctr}" if ctr else f"codex-x-{id(obj)}",
                            "result": obj.get("result"),
                            "error": obj.get("error"),
                        },
                    )
                    return
            except json.JSONDecodeError:
                pass

        # Default: treat as a token delta.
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


register_adapter(CodexAdapter())
