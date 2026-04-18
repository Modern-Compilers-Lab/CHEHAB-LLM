"""fhe-evolve adapter: Python evolutionary runner (no external CLI).

Unlike the CLI adapters, fhe-evolve runs as a Python module inside the
web process. It does not expose an incremental token stream natively -
the Python SDK call returns only when done. To fit our streaming
contract we surface **iteration-level** events: generation_start,
candidate_evaluated, generation_end, result.

This adapter is intentionally best-effort and serves as the
integration point for the scripts/run_fhe_evolve_benchmarks.py flow.
The real implementation lives in ``chehab-llm/fhe-evolve``; this class
wraps it in our streaming contract.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any, Iterable

from .base import (
    AdapterUnavailable,
    AgentStreamEventTuple,
    ProviderContext,
    SpawnedProcess,
)
from .registry import register_adapter


class FheEvolveAdapter:
    name = "fhe-evolve"
    label = "fhe-evolve (evolutionary Python runner)"
    default_model = None
    supports_mcp = False  # uses its own evaluator; not the Chehab MCP
    retry_markers = ()
    fatal_markers = ()

    def check_available(self) -> None:
        # Best effort: ensure the module is importable.
        evolve_pkg = self._evolve_package_root()
        if evolve_pkg not in sys.path:
            sys.path.insert(0, evolve_pkg)
        try:
            importlib.import_module("fhe_evolve")
        except ImportError as exc:
            raise AdapterUnavailable(
                f"fhe_evolve package not importable: {exc}. "
                f"Expected location: {evolve_pkg}"
            ) from exc

    def build_command(self, ctx: ProviderContext) -> SpawnedProcess:
        # fhe-evolve is a Python SDK, not a CLI. We model it as a
        # subprocess invocation of the bundled runner script for
        # consistency with other adapters; alternatively callers can
        # import the module directly. Here we build the command for the
        # subprocess path.
        evolve_pkg = self._evolve_package_root()
        cmd = [
            sys.executable,
            "-m",
            "fhe_evolve.cli",
            "--benchmark",
            ctx.benchmark_name,
            "--expression",
            ctx.expression,
        ]
        if ctx.model:
            cmd.extend(["--model", ctx.model])
        cmd.extend(ctx.extra_args)
        return SpawnedProcess(
            cmd=cmd,
            cwd=str(ctx.workdir),
            env={"PYTHONPATH": evolve_pkg},
        )

    def parse_stdout_line(
        self, line: str, scratch: dict[str, Any]
    ) -> Iterable[AgentStreamEventTuple]:
        # fhe-evolve prints progress lines like:
        #   "[gen 3/20] best=0.412 (+0.05) cand=12 eval=12 rej=0"
        # For robustness we emit every non-empty line as a `thinking`
        # delta so the UI shows progress, and detect a few patterns for
        # richer events.
        s = line.rstrip()
        if not s:
            return
        if s.startswith("[gen ") or s.startswith("[generation "):
            yield ("thinking", {"delta": s + "\n"})
            return
        if s.startswith("best="):
            yield ("tool_result", {
                "id": f"fhe-evolve-best-{scratch.get('result_ctr', 0)}",
                "result": {"line": s},
                "error": None,
            })
            scratch["result_ctr"] = scratch.get("result_ctr", 0) + 1
            return
        yield ("token", {"delta": s + "\n"})

    def parse_stderr_line(
        self, line: str, scratch: dict[str, Any]
    ) -> Iterable[AgentStreamEventTuple]:
        s = line.strip()
        if s:
            # All stderr is surfaced as thinking so the user sees evolution
            # progress without it being interpreted as the final answer.
            yield ("thinking", {"delta": s + "\n"})

    @staticmethod
    def _evolve_package_root() -> str:
        """Resolve chehab-llm/fhe-evolve relative to this file."""
        return str(Path(__file__).resolve().parents[3] / "chehab-llm" / "fhe-evolve")


register_adapter(FheEvolveAdapter())
