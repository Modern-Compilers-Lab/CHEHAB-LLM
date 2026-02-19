"""Subprocess execution primitives with timeout and cancellation support."""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Mapping, Sequence

from errors import CommandExecutionError


@dataclass
class CommandResult:
    command: list[str]
    cwd: str
    exit_code: int
    stdout: str
    stderr: str
    duration_seconds: float
    timed_out: bool
    cancelled: bool

    def to_dict(self) -> dict:
        return {
            "command": self.command,
            "cwd": self.cwd,
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_seconds": self.duration_seconds,
            "timed_out": self.timed_out,
            "cancelled": self.cancelled,
        }


class ProcessRunner:
    """Runs commands in a controlled manner suitable for compiler jobs."""

    def __init__(self, max_output_bytes: int = 2_000_000) -> None:
        self._max_output_bytes = max_output_bytes

    def run(
        self,
        command: Sequence[str],
        cwd: Path,
        timeout_seconds: float,
        cancel_event: threading.Event | None = None,
        env: Mapping[str, str] | None = None,
        check: bool = True,
    ) -> CommandResult:
        start = time.monotonic()
        popen_kwargs = _process_group_kwargs()
        proc = subprocess.Popen(  # pylint: disable=consider-using-with
            list(command),
            cwd=str(cwd),
            env=dict(env) if env is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=False,
            **popen_kwargs,
        )
        if proc.stdout is None or proc.stderr is None:
            raise CommandExecutionError(
                "Command execution failed",
                result={
                    "command": list(command),
                    "cwd": str(cwd),
                    "exit_code": proc.returncode,
                    "stdout": "",
                    "stderr": "Failed to attach subprocess pipes",
                    "duration_seconds": 0.0,
                    "timed_out": False,
                    "cancelled": False,
                },
            )

        stdout_collector = _OutputCollector(self._max_output_bytes)
        stderr_collector = _OutputCollector(self._max_output_bytes)
        stdout_thread = threading.Thread(target=_drain_stream, args=(proc.stdout, stdout_collector), daemon=True)
        stderr_thread = threading.Thread(target=_drain_stream, args=(proc.stderr, stderr_collector), daemon=True)
        stdout_thread.start()
        stderr_thread.start()

        timed_out = False
        cancelled = False

        while proc.poll() is None:
            elapsed = time.monotonic() - start
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                _terminate_process(proc)
                break
            if elapsed >= timeout_seconds:
                timed_out = True
                _terminate_process(proc, kill=True)
                break
            time.sleep(0.05)

        if proc.poll() is None:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                _terminate_process(proc, kill=True)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass  # Process is truly stuck; proceed with whatever returncode is available.

        stdout_thread.join(timeout=5)
        stderr_thread.join(timeout=5)

        duration = time.monotonic() - start
        stdout = stdout_collector.text()
        stderr = stderr_collector.text()

        result = CommandResult(
            command=list(command),
            cwd=str(cwd),
            exit_code=proc.returncode if proc.returncode is not None else -9,
            stdout=stdout,
            stderr=stderr,
            duration_seconds=duration,
            timed_out=timed_out,
            cancelled=cancelled,
        )

        if check and (result.timed_out or result.cancelled or result.exit_code != 0):
            raise CommandExecutionError("Command execution failed", result=result.to_dict())
        return result


def _terminate_process(proc: subprocess.Popen, kill: bool = False) -> None:
    if os.name == "posix":
        sig = signal.SIGKILL if kill else signal.SIGTERM
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        except OSError:
            # Fallback for platforms where killpg isn't usable for this process.
            if kill:
                proc.kill()
            else:
                proc.terminate()

        if kill:
            return
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                return
            except OSError:
                proc.kill()
        return

    if kill:
        proc.kill()
        return
    proc.terminate()
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        proc.kill()


def _process_group_kwargs() -> dict[str, int | bool]:
    if os.name == "posix":
        return {"start_new_session": True}

    if os.name == "nt" and hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}

    return {}


class _OutputCollector:
    def __init__(self, max_output_bytes: int) -> None:
        self._max_output_bytes = max_output_bytes
        self._buffer = bytearray()
        self._truncated = False
        self._lock = threading.Lock()

    def add(self, chunk: bytes) -> None:
        if not chunk:
            return
        with self._lock:
            remaining = self._max_output_bytes - len(self._buffer)
            if remaining > 0:
                self._buffer.extend(chunk[:remaining])
            if len(chunk) > remaining:
                self._truncated = True

    def text(self) -> str:
        with self._lock:
            text = self._buffer.decode("utf-8", errors="replace")
            if self._truncated:
                text += "\n\n[output truncated]"
            return text


def _drain_stream(stream: BinaryIO, collector: _OutputCollector) -> None:
    try:
        while True:
            chunk = stream.read(8192)
            if not chunk:
                break
            collector.add(chunk)
    finally:
        stream.close()
