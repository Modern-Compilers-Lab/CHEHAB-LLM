"""Subprocess runner that drives a :class:`ProviderAdapter` and yields SSE events.

Responsibilities:

- Spawn the provider's subprocess via ``asyncio.create_subprocess_exec``
  so we get non-blocking stdout / stderr pipes.
- Concurrently read both streams, feeding each line through the adapter's
  ``parse_stdout_line`` / ``parse_stderr_line`` and emitting the resulting
  tuples on the shared output channel.
- Honour the ``cancel_event`` - terminate (SIGTERM, then SIGKILL on
  timeout) the subprocess and drain the pipes quickly.
- Classify exit codes + stderr for the ``error``/``done`` closure.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, AsyncIterator

from .base import (
    AdapterUnavailable,
    AgentStreamEventTuple,
    ProviderAdapter,
    ProviderContext,
    scan_retry,
)

log = logging.getLogger(__name__)


async def run_provider_stream(
    adapter: ProviderAdapter,
    ctx: ProviderContext,
    *,
    cancel_event: asyncio.Event,
) -> AsyncIterator[AgentStreamEventTuple]:
    """Spawn one provider run and yield SSE events to the caller.

    The caller is responsible for formatting the tuples to the wire
    (usually via :func:`server.stream.stream_iter`).

    On cancellation we SIGTERM the subprocess, wait up to 3 s for it to
    exit, then SIGKILL. Any buffered lines between cancel and exit are
    still drained and yielded so the user sees the tail of the run.
    """
    try:
        adapter.check_available()
    except AdapterUnavailable as exc:
        yield ("error", {"message": str(exc), "kind": "adapter_unavailable"})
        return

    # Materialise the prompt to disk so the subprocess can reload it on
    # retry (mirrors the behaviour of scripts/run_agentic_fhe_benchmarks.py).
    ctx.prompt_path.parent.mkdir(parents=True, exist_ok=True)
    ctx.prompt_path.write_text(ctx.prompt_template, encoding="utf-8")
    if ctx.trace_dir:
        ctx.trace_dir.mkdir(parents=True, exist_ok=True)

    spawn = adapter.build_command(ctx)
    env = os.environ.copy()
    env.update(spawn.env)
    env["AGENTIC_BENCHMARK_NAME"] = ctx.benchmark_name
    if ctx.trace_dir:
        env["AGENTIC_TRACE_DIR"] = str(ctx.trace_dir)

    # Emit a top-level tool_call announcing the provider + command so the
    # UI shows what's happening before any output arrives.
    yield (
        "tool_call",
        {
            "id": "provider-spawn",
            "tool": f"provider.{adapter.name}",
            "args": {"cmd": spawn.cmd, "cwd": spawn.cwd},
            "partial": False,
        },
    )

    try:
        proc = await asyncio.create_subprocess_exec(
            *spawn.cmd,
            cwd=spawn.cwd,
            env=env,
            stdin=asyncio.subprocess.PIPE if spawn.stdin_input is not None else None,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        yield ("error", {"message": f"Failed to spawn {spawn.cmd[0]!r}: {exc}", "kind": "spawn_failed"})
        return
    except Exception as exc:  # noqa: BLE001
        yield ("error", {"message": str(exc), "kind": exc.__class__.__name__})
        return

    # Feed stdin (prompt) and close it so the child doesn't wait forever.
    if spawn.stdin_input is not None and proc.stdin is not None:
        try:
            proc.stdin.write(spawn.stdin_input.encode("utf-8"))
            await proc.stdin.drain()
        finally:
            with contextlib.suppress(Exception):
                proc.stdin.close()

    scratch: dict[str, Any] = {}
    stderr_accum: list[str] = []
    queue: asyncio.Queue[tuple[str, str] | None] = asyncio.Queue(maxsize=1024)

    async def pump(stream: asyncio.StreamReader | None, label: str) -> None:
        if stream is None:
            return
        while True:
            try:
                raw = await stream.readline()
            except Exception:  # noqa: BLE001
                break
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace")
            # Strip CRLF; keep internal newlines alone.
            line = line.rstrip("\r\n")
            await queue.put((label, line))
        await queue.put((label, "__EOF__"))

    stdout_task = asyncio.create_task(pump(proc.stdout, "stdout"))
    stderr_task = asyncio.create_task(pump(proc.stderr, "stderr"))

    eof_count = 0
    cancel_task = asyncio.create_task(cancel_event.wait())
    try:
        while eof_count < 2:
            # Poll with a short timeout so cancellation wakes us reliably.
            dequeue = asyncio.create_task(queue.get())
            done, _ = await asyncio.wait(
                {dequeue, cancel_task},
                return_when=asyncio.FIRST_COMPLETED,
                timeout=30.0,
            )
            if cancel_task in done and dequeue not in done:
                dequeue.cancel()
                break
            if dequeue not in done:
                # Timeout: nothing to report, loop back - the outer
                # stream_iter keepalive handles the socket.
                dequeue.cancel()
                if proc.returncode is not None and queue.empty():
                    # Process exited but we haven't seen both EOFs yet
                    # (e.g. pipe closed abnormally). Break out to avoid
                    # infinite waiting.
                    break
                continue
            item = dequeue.result()
            if item is None:
                continue
            label, line = item
            if line == "__EOF__":
                eof_count += 1
                continue
            if label == "stderr":
                stderr_accum.append(line)
                for ev in adapter.parse_stderr_line(line, scratch):
                    yield ev
            else:
                for ev in adapter.parse_stdout_line(line, scratch):
                    yield ev
    finally:
        # Graceful shutdown on cancel: terminate, wait 3s, kill.
        if proc.returncode is None:
            try:
                proc.terminate()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                with contextlib.suppress(Exception):
                    await proc.wait()
        for t in (stdout_task, stderr_task, cancel_task):
            if not t.done():
                t.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await t

    # If the subprocess exited non-zero AND we haven't already emitted an
    # error from stderr parsing, add one now. The outer stream_iter will
    # then emit the final `done` event.
    stderr_text = "\n".join(stderr_accum)
    exit_code = proc.returncode
    if exit_code not in (None, 0) and not cancel_event.is_set():
        kind = "transient" if scan_retry(stderr_text, adapter.retry_markers) else "provider"
        yield (
            "error",
            {
                "message": f"Provider exited {exit_code}. " + stderr_text[-400:],
                "kind": f"provider_exit_{kind}",
            },
        )


def make_default_context(
    *,
    benchmark_name: str,
    expression: str,
    workdir: Path,
    prompt_template: str,
    model: str | None,
    extra_args: tuple[str, ...] = (),
    full_auto: bool = True,
    timeout_seconds: int = 1800,
) -> ProviderContext:
    """Convenience: allocate per-run temp paths under the workdir."""
    tmp = Path(tempfile.mkdtemp(prefix="agentic_stream_", dir=str(workdir)))
    return ProviderContext(
        benchmark_name=benchmark_name,
        expression=expression,
        workdir=workdir,
        prompt_template=prompt_template,
        prompt_path=tmp / "prompt.txt",
        message_path=tmp / "message.txt",
        trace_dir=tmp / "traces",
        model=model,
        extra_args=extra_args,
        full_auto=full_auto,
        timeout_seconds=timeout_seconds,
    )
