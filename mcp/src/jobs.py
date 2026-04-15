"""Background job management for long-running MCP tool calls."""

from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable
from uuid import uuid4


class JobState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class JobRecord:
    job_id: str
    tool_name: str
    params: dict[str, Any]
    created_at: str
    status: JobState = JobState.QUEUED
    started_at: str | None = None
    finished_at: str | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    logs: list[str] = field(default_factory=list)
    cancellation_requested: bool = False
    _cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    _future: Future | None = field(default=None, repr=False)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "tool_name": self.tool_name,
            "params": self.params,
            "status": self.status.value,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "result": self.result,
            "error": self.error,
            "cancellation_requested": self.cancellation_requested,
        }


_DEFAULT_MAX_ERROR_LENGTH = 5_000


def _truncate(text: str, limit: int) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    suffix = f"... [truncated {len(text) - limit} chars]"
    return text[:limit] + suffix


class JobManager:
    """Threaded background job manager with cooperative cancellation."""

    def __init__(
        self,
        max_workers: int = 4,
        max_error_length: int = _DEFAULT_MAX_ERROR_LENGTH,
        shutdown_timeout_seconds: float = 10.0,
    ) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="chehab-mcp-job")
        self._jobs: dict[str, JobRecord] = {}
        self._lock = threading.Lock()
        self._max_error_length = max_error_length
        self._shutdown_timeout_seconds = shutdown_timeout_seconds

    def submit(
        self,
        tool_name: str,
        params: dict[str, Any],
        fn: Callable[[threading.Event], dict[str, Any]],
    ) -> JobRecord:
        job_id = str(uuid4())
        record = JobRecord(
            job_id=job_id,
            tool_name=tool_name,
            params=params,
            created_at=_utc_now(),
        )
        with self._lock:
            self._jobs[job_id] = record

        def runner() -> None:
            with self._lock:
                record.status = JobState.RUNNING
                record.started_at = _utc_now()

            try:
                result = fn(record._cancel_event)
                with self._lock:
                    if record._cancel_event.is_set():
                        record.status = JobState.CANCELLED
                        record.error = "Job cancelled"
                    else:
                        record.status = JobState.SUCCEEDED
                        record.result = result
            except Exception as exc:  # pylint: disable=broad-except
                try:
                    exc_text = str(exc)
                except Exception:  # pylint: disable=broad-except
                    exc_text = f"<unrepresentable {type(exc).__name__}>"
                exc_text = _truncate(exc_text, self._max_error_length)
                with self._lock:
                    if record._cancel_event.is_set():
                        record.status = JobState.CANCELLED
                        record.error = _truncate(
                            f"Job cancelled: {exc_text}", self._max_error_length
                        )
                    else:
                        record.status = JobState.FAILED
                        record.error = exc_text
            finally:
                with self._lock:
                    record.finished_at = _utc_now()

        future = self._executor.submit(runner)
        with self._lock:
            record._future = future
        return record

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[JobRecord]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda item: item.created_at)

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return False
            record.cancellation_requested = True
            record._cancel_event.set()
            if record.status in {JobState.QUEUED, JobState.RUNNING}:
                if record._future is not None:
                    record._future.cancel()
                return True
            return False

    def shutdown(self) -> None:
        # Signal cooperative cancellation to all in-flight jobs so long-running
        # subprocess workers can exit promptly, then wait up to
        # shutdown_timeout_seconds for the pool to drain.
        with self._lock:
            for record in self._jobs.values():
                if record.status in {JobState.QUEUED, JobState.RUNNING}:
                    record.cancellation_requested = True
                    record._cancel_event.set()

        def _wait_and_shutdown() -> None:
            self._executor.shutdown(wait=True, cancel_futures=True)

        waiter = threading.Thread(target=_wait_and_shutdown, name="chehab-mcp-shutdown", daemon=True)
        waiter.start()
        waiter.join(self._shutdown_timeout_seconds)
        if waiter.is_alive():
            # Best-effort: detach and stop waiting so the caller isn't pinned
            # indefinitely by a runaway subprocess.
            self._executor.shutdown(wait=False, cancel_futures=True)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
