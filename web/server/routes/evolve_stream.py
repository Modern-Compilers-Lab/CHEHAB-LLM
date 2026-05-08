"""Live streaming endpoint for fhe-evolve.

Runs ``FHEEvolve.run()`` in-process and surfaces per-iteration progress
over SSE by tailing the trace JSONL the tracer writes. See the plan at
``.claude/plans/i-want-to-integrate-iterative-frost.md`` for background.

Design choices
--------------
- **Single concurrent run per process.** fhe-evolve stores heavy state
  in process-global modules and spawns a ``ProcessParallelController``
  with its own worker pool; two concurrent runs would fight over shared
  resources. Guarded by an ``asyncio.Semaphore(1)``.
- **Signals.** ``FHEEvolve.run()`` installs SIGINT/SIGTERM handlers at
  controller.py:304-305. Under uvicorn that would hijack the webserver's
  graceful shutdown. We monkey-patch ``signal.signal`` to swallow those
  registrations for the duration of the run.
- **Progress channel.** fhe-evolve has no in-process callback surface.
  The tracer writes ``evolution_trace.jsonl`` with one entry per
  iteration; we tail that file in a sidecar task. Log records are
  captured via a ``LogQueueHandler`` and surfaced as ``thinking``
  events. Checkpoints are watched as they land under ``checkpoints/``.
"""
from __future__ import annotations

import asyncio
import logging
import os
import shutil
import signal as _signal
import sys
import time
import uuid
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..config import RESULTS_DIR, WORKSPACE_ROOT
from ..sessions import RecordRequest
from ..stream import registry as stream_registry
from ..stream import stream_iter
from ._evolve_checkpoint import find_latest_checkpoint_dir
from ._evolve_tail import LogQueueHandler, tail_jsonl, watch_checkpoints


router = APIRouter(prefix="/api/evolve", tags=["evolve"])

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths / defaults
# ---------------------------------------------------------------------------

FHE_EVOLVE_DIR = WORKSPACE_ROOT / "chehab-llm" / "fhe-evolve"
DEFAULT_CONFIG_PATH = FHE_EVOLVE_DIR / "test_run" / "test_config.yaml"
DEFAULT_EVALUATOR = FHE_EVOLVE_DIR / "evaluate_veclang.py"
BENCHMARKS_FILE = WORKSPACE_ROOT / "RL" / "fhe_rl" / "datasets" / "benchmarks_run_benchmarks_full.txt"
TMP_ROOT = WORKSPACE_ROOT / "tmp" / "evolve_runs"
KEEP_ROOT = RESULTS_DIR / "fhe_evolve_live"

_SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "X-Accel-Buffering": "no",
    "Connection": "keep-alive",
}

# Only one in-process run at a time.
_run_lock = asyncio.Semaphore(1)
_active_request_id: str | None = None


def _ensure_fhe_evolve_on_path() -> None:
    """Make ``fhe_evolve`` importable even when not pip-installed."""
    entry = str(FHE_EVOLVE_DIR)
    if entry not in sys.path:
        sys.path.insert(0, entry)


def _load_benchmark_expression(name: str) -> str | None:
    """Return the VecLang expression for the benchmark ``name`` or ``None``."""
    if not BENCHMARKS_FILE.exists():
        return None
    target = f":{name}"
    with BENCHMARKS_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            if line.endswith(target):
                return line[: -len(target)].strip()
    return None


def _alias_openai_key() -> None:
    """Mirror the _build_env() logic from agent.py for in-process use."""
    if not os.environ.get("OPENAI_API_KEY") and os.environ.get("OPENROUTER_API_KEY"):
        os.environ["OPENAI_API_KEY"] = os.environ["OPENROUTER_API_KEY"]


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class RunEvolveStreamRequest(BaseModel):
    benchmark: str | None = None
    expression: str | None = None
    iterations: int | None = Field(default=None, ge=1, le=10_000)
    target_score: float | None = None
    config_path: str | None = None
    model: str | None = None
    request_id: str | None = None
    keep_output: bool = False


# ---------------------------------------------------------------------------
# Route
# ---------------------------------------------------------------------------


@router.get("/active")
async def active_run() -> dict[str, Any]:
    """Report whether an evolve stream is currently in-flight."""
    return {"active": _active_request_id is not None, "request_id": _active_request_id}


@router.post("/stream")
async def stream_evolve(req: RunEvolveStreamRequest, request: Request) -> StreamingResponse:
    """Stream a live fhe-evolve run as SSE."""
    global _active_request_id

    if (req.benchmark is None) == (req.expression is None):
        raise HTTPException(
            status_code=422,
            detail="Provide exactly one of `benchmark` or `expression`.",
        )

    if _run_lock.locked():
        raise HTTPException(
            status_code=409,
            detail={"error": "evolve_busy", "active_request_id": _active_request_id},
        )

    async def _is_disconnected() -> bool:
        return await request.is_disconnected()

    async def _gen() -> AsyncIterator[bytes]:
        # Acquire lock for the duration of the stream; mirror active_request_id
        # to the module-level probe used by GET /active.
        global _active_request_id
        async with _run_lock:
            rid = req.request_id or str(uuid.uuid4())
            _active_request_id = rid
            try:
                async for chunk in stream_iter(
                    agent_name="fhe-evolve",
                    request_id=rid,
                    produce=lambda cancel: _produce(req, rid, cancel),
                    is_client_disconnected=_is_disconnected,
                    record=RecordRequest(
                        solution="4-evolve",
                        agent="fhe-evolve",
                        prompt=req.expression,
                        benchmark=req.benchmark,
                        model=req.model,
                        extra={
                            "iterations": req.iterations,
                            "target_score": req.target_score,
                            "keep_output": req.keep_output,
                        },
                    ),
                ):
                    yield chunk
            finally:
                _active_request_id = None

    return StreamingResponse(_gen(), media_type="text/event-stream", headers=_SSE_HEADERS)


# ---------------------------------------------------------------------------
# Producer
# ---------------------------------------------------------------------------


async def _produce(
    req: RunEvolveStreamRequest,
    request_id: str,
    cancel: asyncio.Event,
) -> AsyncIterator[tuple[str, Any]]:
    """Async generator of SSE event tuples for one evolve run."""
    _ensure_fhe_evolve_on_path()
    _alias_openai_key()

    # Resolve inputs.
    expression: str
    benchmark_name: str
    if req.benchmark:
        benchmark_name = req.benchmark
        expr = _load_benchmark_expression(req.benchmark)
        if not expr:
            yield ("error", {
                "message": f"Benchmark not found: {req.benchmark}",
                "kind": "unknown_benchmark",
            })
            return
        expression = expr
    else:
        benchmark_name = f"custom-{request_id[:8]}"
        expression = (req.expression or "").strip()
        if not expression:
            yield ("error", {"message": "Empty expression.", "kind": "bad_request"})
            return

    config_path = Path(req.config_path) if req.config_path else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        yield ("error", {
            "message": f"Config not found: {config_path}",
            "kind": "config_missing",
        })
        return
    if not DEFAULT_EVALUATOR.exists():
        yield ("error", {
            "message": f"Evaluator not found: {DEFAULT_EVALUATOR}",
            "kind": "evaluator_missing",
        })
        return

    # Per-request output dir.
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    output_dir = TMP_ROOT / request_id
    output_dir.mkdir(parents=True, exist_ok=True)
    initial_program_path = output_dir / "initial_program.vec"
    initial_program_path.write_text(expression + "\n", encoding="utf-8")

    # Lazy imports so module-import never triggers fhe-evolve's heavyweight
    # dependencies (numpy, openai, z3, ...).
    from fhe_evolve import FHEEvolve
    from fhe_evolve.config import Config

    # Load + override config.
    config = Config.from_yaml(config_path)
    # Always trace, always flush immediately — these are the contract between
    # fhe-evolve and our tailer.
    config.evolution_trace.enabled = True
    config.evolution_trace.format = "jsonl"
    config.evolution_trace.buffer_size = 1
    if req.iterations is not None:
        config.max_iterations = req.iterations
    if req.model:
        config.llm.primary_model = req.model
        config.llm.secondary_model = None
        config.llm.rebuild_models()

    # Log/trace/checkpoint sinks all live under output_dir (see _setup_logging).
    trace_path = output_dir / "evolution_trace.jsonl"
    checkpoints_root = output_dir / "checkpoints"

    # Emit lifecycle start + baseline.
    yield ("evolve_baseline", {
        "benchmark": benchmark_name,
        "expression": expression,
        "iterations": req.iterations or config.max_iterations,
        "output_dir": str(output_dir),
        "request_id": request_id,
    })

    # Guard uvicorn's signal handlers from fhe-evolve's re-registration.
    # controller.py:304-305 calls signal.signal(SIGINT/SIGTERM, ...) at the
    # top of its try-block; we neutralise those calls for the duration.
    _orig_signal = _signal.signal

    def _gated_signal(sig: Any, handler: Any) -> Any:  # noqa: ANN401
        if sig in (_signal.SIGINT, _signal.SIGTERM):
            # Return the current handler without replacing it.
            try:
                return _signal.getsignal(sig)
            except Exception:  # noqa: BLE001
                return handler
        return _orig_signal(sig, handler)

    _signal.signal = _gated_signal  # type: ignore[assignment]

    # Install a log handler that pumps records into our merge queue.
    log_queue: asyncio.Queue[tuple[str, str]] = asyncio.Queue(maxsize=2048)
    loop = asyncio.get_running_loop()
    log_handler = LogQueueHandler(log_queue, loop)
    log_handler.setLevel(logging.INFO)
    fhe_logger = logging.getLogger("fhe_evolve")
    fhe_logger.addHandler(log_handler)

    fhe_evolve: Any | None = None
    worker_task: asyncio.Task[Any] | None = None
    tailer_task: asyncio.Task[None] | None = None
    checkpoint_task: asyncio.Task[None] | None = None
    log_pump_task: asyncio.Task[None] | None = None

    # Merge queue for all three sidecar sources. We feed sidecars from our
    # own internal cancel event — NOT the outer one — so that triggering
    # them to exit (post-run drain) does not mark the stream as
    # "cancelled" in the outer driver.
    sidecar_cancel = asyncio.Event()
    event_queue: asyncio.Queue[tuple[str, Any] | None] = asyncio.Queue(maxsize=4096)

    async def _pump_iterations() -> None:
        try:
            async for entry in tail_jsonl(trace_path, sidecar_cancel):
                await event_queue.put(("iteration", _strip_heavy_fields(entry)))
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            log.exception("tailer crashed")

    async def _pump_checkpoints() -> None:
        try:
            async for iteration, payload in watch_checkpoints(checkpoints_root, sidecar_cancel):
                payload = {"iteration": iteration, **payload}
                await event_queue.put(("checkpoint", payload))
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            log.exception("checkpoint watcher crashed")

    async def _pump_logs() -> None:
        try:
            while not sidecar_cancel.is_set():
                try:
                    level, msg = await asyncio.wait_for(log_queue.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                await event_queue.put(("thinking", {"delta": f"[{level}] {msg}\n"}))
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            log.exception("log pump crashed")

    start_ts = time.monotonic()
    result_best: Any = None
    error_payload: dict[str, Any] | None = None
    try:
        fhe_evolve = FHEEvolve(
            initial_program_path=str(initial_program_path),
            evaluation_file=str(DEFAULT_EVALUATOR),
            config=config,
            output_dir=str(output_dir),
        )

        worker_task = asyncio.create_task(
            fhe_evolve.run(iterations=req.iterations, target_score=req.target_score),
            name=f"fhe-evolve-worker-{request_id[:8]}",
        )
        tailer_task = asyncio.create_task(_pump_iterations(), name="fhe-evolve-tailer")
        checkpoint_task = asyncio.create_task(_pump_checkpoints(), name="fhe-evolve-ckpt")
        log_pump_task = asyncio.create_task(_pump_logs(), name="fhe-evolve-log-pump")

        # Drain the merge queue until the worker completes OR cancel fires.
        while True:
            if worker_task.done():
                break
            if cancel.is_set():
                _request_shutdown(fhe_evolve)
                break
            try:
                ev = await asyncio.wait_for(event_queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            if ev is None:
                continue
            yield ev

        # Worker is finishing (or cancel requested). Give it a bounded window
        # to unwind its own finally (parallel_controller.stop(),
        # evolution_tracer.close()) — this is where the last trace lines land.
        try:
            await asyncio.wait_for(worker_task, timeout=30.0 if cancel.is_set() else None)
        except asyncio.TimeoutError:
            log.warning("fhe-evolve worker did not stop within 30s after cancel; cancelling task")
            worker_task.cancel()
            try:
                await worker_task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        except asyncio.CancelledError:
            pass
        except Exception as exc:  # noqa: BLE001
            log.exception("fhe-evolve run raised")
            error_payload = {"message": str(exc), "kind": exc.__class__.__name__}
        else:
            try:
                result_best = worker_task.result()
            except Exception as exc:  # noqa: BLE001
                log.exception("fhe-evolve worker.result() failed")
                error_payload = {"message": str(exc), "kind": exc.__class__.__name__}

        # Signal sidecars to drain and exit. Tailer does a final pass on
        # its cancel event so trailing iterations (flushed during
        # EvolutionTracer.close()) survive. We use the internal
        # sidecar_cancel, not the outer `cancel`, so that shutdown does
        # not mark the stream as cancelled.
        sidecar_cancel.set()
        for t in (tailer_task, checkpoint_task, log_pump_task):
            if t is None:
                continue
            try:
                await asyncio.wait_for(t, timeout=3.0)
            except (asyncio.TimeoutError, asyncio.CancelledError, Exception):  # noqa: BLE001
                if not t.done():
                    t.cancel()

        # Final drain of the merge queue so any late-arrivals still flush.
        while True:
            try:
                ev = event_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if ev is not None:
                yield ev

        # Try to promote a latest checkpoint if none was streamed (short
        # runs with iterations < checkpoint_interval).
        latest = find_latest_checkpoint_dir(checkpoints_root)
        if latest is not None:
            from ._evolve_checkpoint import build_checkpoint_payload
            try:
                payload = await asyncio.to_thread(build_checkpoint_payload, latest)
                if payload.get("nodes"):
                    # Guess iteration from dir name.
                    try:
                        it = int(latest.name.split("_", 1)[1])
                    except (IndexError, ValueError):
                        it = -1
                    yield ("checkpoint", {"iteration": it, **payload})
            except Exception:  # noqa: BLE001
                pass

        if error_payload is not None:
            yield ("error", error_payload)
        elif cancel.is_set():
            yield ("evolve_result", _build_result_payload(
                result_best, start_ts, cancelled=True
            ))
        else:
            yield ("evolve_result", _build_result_payload(
                result_best, start_ts, cancelled=False
            ))

    finally:
        # Always detach log handler and restore signal.signal, whatever happened.
        try:
            fhe_logger.removeHandler(log_handler)
        except Exception:  # noqa: BLE001
            pass
        _signal.signal = _orig_signal  # type: ignore[assignment]

        # Worker must be fully stopped before we rmtree the output_dir.
        for t in (worker_task, tailer_task, checkpoint_task, log_pump_task):
            if t is None or t.done():
                continue
            t.cancel()
            try:
                await t
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass

        # Output-dir hygiene. On keep_output=True and success, promote the
        # run to RESULTS_DIR/fhe_evolve_live so theater mode can replay it.
        try:
            if req.keep_output and not cancel.is_set() and error_payload is None:
                KEEP_ROOT.mkdir(parents=True, exist_ok=True)
                ts = time.strftime("%Y%m%d_%H%M%S")
                target = KEEP_ROOT / f"{ts}_{benchmark_name}"
                shutil.move(str(output_dir), str(target))
            else:
                shutil.rmtree(output_dir, ignore_errors=True)
        except Exception:  # noqa: BLE001
            log.exception("evolve output cleanup failed for %s", output_dir)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _strip_heavy_fields(entry: dict[str, Any]) -> dict[str, Any]:
    """Drop prompt / llm_response / full child_code from a trace entry.

    Those fields can be several KB each and blow up the SSE frame size.
    The frontend does not need them for the live visualisations.
    """
    out = dict(entry)
    for key in ("prompt", "llm_response", "child_code", "parent_code"):
        out.pop(key, None)
    return out


def _build_result_payload(
    program: Any, start_ts: float, *, cancelled: bool
) -> dict[str, Any]:
    """Return an ``evolve_result`` payload from a ``Program`` or None."""
    elapsed = time.monotonic() - start_ts
    payload: dict[str, Any] = {
        "elapsed_seconds": round(elapsed, 3),
        "cancelled": cancelled,
    }
    if program is None:
        payload.update({"best_code": None, "best_metrics": {}, "total_iterations": 0})
        return payload
    metrics = getattr(program, "metrics", {}) or {}
    # Pydantic/JSON can't serialise numpy scalars; coerce to plain floats/ints.
    clean_metrics: dict[str, Any] = {}
    for k, v in metrics.items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            clean_metrics[k] = v
        else:
            try:
                clean_metrics[k] = float(v)
            except Exception:  # noqa: BLE001
                clean_metrics[k] = str(v)
    payload.update({
        "best_id": getattr(program, "id", None),
        "best_code": getattr(program, "code", None),
        "best_metrics": clean_metrics,
        "total_iterations": int(getattr(program, "iteration_found", 0) or 0),
    })
    return payload


def _request_shutdown(fhe_evolve: Any) -> None:
    """Signal fhe-evolve's parallel controller to stop.

    Mirrors the path fhe-evolve's own SIGINT handler uses
    (controller.py:297). Safe to call if already shutting down.
    """
    try:
        pc = getattr(fhe_evolve, "parallel_controller", None)
        if pc is not None and hasattr(pc, "request_shutdown"):
            pc.request_shutdown()
    except Exception:  # noqa: BLE001
        log.exception("request_shutdown failed")
