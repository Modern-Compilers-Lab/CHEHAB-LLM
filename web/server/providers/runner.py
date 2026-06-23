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

    # When the server runs as root (e.g. inside Docker), the Claude CLI
    # refuses --permission-mode bypassPermissions with:
    #   "--dangerously-skip-permissions cannot be used with root/sudo"
    # Fix: make /root world-traversable so that a non-root child can still
    # reach /root/.claude/ to read OAuth credentials, then drop the child
    # to the credentials-file owner UID so it passes Claude's root check.
    preexec_fn = None
    if os.getuid() == 0:
        try:
            cred_path = Path.home() / ".claude" / ".credentials.json"
            if cred_path.exists():
                st = cred_path.stat()
                drop_uid = st.st_uid
                drop_gid = st.st_gid
            else:
                import pwd
                entry = pwd.getpwnam("nobody")
                drop_uid, drop_gid = entry.pw_uid, entry.pw_gid

            # Allow the non-root child to traverse HOME (/root) and read
            # OAuth credentials.  We're in an isolated Docker container so
            # loosening these permissions is acceptable.
            home_dir = Path.home()
            try:
                hstat = home_dir.stat()
                if not (hstat.st_mode & 0o005):  # world r+x bits missing
                    home_dir.chmod(hstat.st_mode | 0o005)
            except OSError:
                pass
            cred_file = home_dir / ".claude" / ".credentials.json"
            if cred_file.exists():
                try:
                    cred_file.chmod(0o644)
                except OSError:
                    pass

            # codex hard-errors when config.toml exists but is unreadable by
            # the dropped UID. Make it world-readable so the child can load it.
            codex_cfg = home_dir / ".codex" / "config.toml"
            if codex_cfg.exists():
                try:
                    codex_cfg.parent.chmod(0o755)
                    codex_cfg.chmod(0o644)
                except OSError:
                    pass

            # opencode WRITES its SQLite DB (+ -wal/-shm) and a log file under
            # $HOME/.local/share/opencode. The dropped child must own that tree
            # or the run dies with "PermissionDenied: FileSystem.open
            # (.../opencode/log/opencode.log)". chown the whole dir to the
            # dropped UID (idempotent; cheap once it already belongs to them).
            opencode_data = home_dir / ".local" / "share" / "opencode"
            if opencode_data.exists():
                try:
                    os.chown(opencode_data, drop_uid, drop_gid)
                    for root_, dirs, files in os.walk(opencode_data):
                        for name in dirs + files:
                            try:
                                os.chown(os.path.join(root_, name), drop_uid, drop_gid)
                            except OSError:
                                pass
                except OSError:
                    pass

            ctx.prompt_path.parent.chmod(0o777)
            if ctx.trace_dir and ctx.trace_dir.exists():
                ctx.trace_dir.chmod(0o777)

            def preexec_fn():
                os.setgroups([])   # clear root's supplementary groups first
                os.setgid(drop_gid)
                os.setuid(drop_uid)
        except (KeyError, OSError):
            pass  # fall back to running as root if all else fails

    spawn = adapter.build_command(ctx)
    env = os.environ.copy()
    env.update(spawn.env)
    env["AGENTIC_BENCHMARK_NAME"] = ctx.benchmark_name
    if ctx.trace_dir:
        env["AGENTIC_TRACE_DIR"] = str(ctx.trace_dir)

    log.info("spawning %s for benchmark=%s cmd=%s", adapter.name, ctx.benchmark_name, spawn.cmd)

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
        log.info("starting subprocess: %s", " ".join(str(a) for a in spawn.cmd))
        proc = await asyncio.create_subprocess_exec(
            *spawn.cmd,
            cwd=spawn.cwd,
            env=env,
            # DEVNULL (not None) when no stdin is fed: None makes the child
            # inherit the server's stdin, which never EOFs, so CLIs that probe
            # stdin (opencode) hang forever. DEVNULL gives an immediate EOF.
            stdin=asyncio.subprocess.PIPE if spawn.stdin_input is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            **({"preexec_fn": preexec_fn} if preexec_fn else {}),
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
                log.debug("[%s stderr] %s", adapter.name, line)
                for ev in adapter.parse_stderr_line(line, scratch):
                    yield ev
            else:
                log.debug("[%s stdout] %s", adapter.name, line)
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
    log.info("%s process exited with code %s for benchmark=%s", adapter.name, exit_code, ctx.benchmark_name)
    if exit_code not in (None, 0) and stderr_accum:
        log.warning("%s stderr tail: %s", adapter.name, stderr_text[-800:])
    if exit_code not in (None, 0) and not cancel_event.is_set():
        kind = "transient" if scan_retry(stderr_text, adapter.retry_markers) else "provider"
        yield (
            "error",
            {
                "message": f"Provider exited {exit_code}. " + stderr_text[-400:],
                "kind": f"provider_exit_{kind}",
            },
        )

    # On success, if the adapter wrote a result file, emit its content so the
    # frontend can parse the optimized expression + metrics. We use a sentinel
    # prefix (__RESULT__) so the frontend can reliably locate the JSON in the
    # accumulated token stream.
    if exit_code in (None, 0) and not cancel_event.is_set():
        try:
            if ctx.message_path.exists():
                content = ctx.message_path.read_text(encoding="utf-8").strip()
                if content:
                    log.info("%s result file: %s (%d bytes)", adapter.name, ctx.message_path, len(content))
                    yield ("token", {"delta": f"\n\n__RESULT__\n{content}\n"})
        except OSError:
            pass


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
    resume_thread_id: str | None = None,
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
        resume_thread_id=resume_thread_id,
    )
