"""Transparent tracing for FHE-optimizer tools.

Wraps tool functions with a decorator that logs every call (inputs, outputs,
timing, errors) to a JSONL file.  The decorator is invisible to the agent —
function signatures and return values are unchanged.

Trace file location:
  $AGENTIC_TRACE_DIR/tool_trace.jsonl   (env var override)
  ./results/agentic_tool_trace.jsonl     (default)

Each JSONL line:
  {
    "ts": "2026-04-08T14:30:45.123Z",
    "tool": "verify_equivalence",
    "elapsed_ms": 152.3,
    "inputs": { ... },
    "output": { ... },
    "error": null,
    "benchmark": "sort_4"        # from env var AGENTIC_BENCHMARK_NAME
  }
"""

from __future__ import annotations

import functools
import json
import os
import time
import traceback
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------

def _safe_serialize(obj: Any, max_str_len: int = 2000) -> Any:
    """Convert an object to a JSON-safe representation."""
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, str):
        return obj[:max_str_len] + "..." if len(obj) > max_str_len else obj
    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: _safe_serialize(v, max_str_len) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): _safe_serialize(v, max_str_len) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_serialize(v, max_str_len) for v in obj]
    if isinstance(obj, set):
        return [_safe_serialize(v, max_str_len) for v in sorted(obj, key=str)]
    # Fallback: repr with truncation
    s = repr(obj)
    return s[:max_str_len] + "..." if len(s) > max_str_len else s


# ---------------------------------------------------------------------------
# JSONL writer (append, one line per call)
# ---------------------------------------------------------------------------

def _get_trace_path() -> Path:
    env = os.environ.get("AGENTIC_TRACE_DIR")
    if env:
        return Path(env) / "tool_trace.jsonl"
    return Path("results") / "agentic_tool_trace.jsonl"


def _append_trace(entry: Dict[str, Any]) -> None:
    path = _get_trace_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
    except Exception:
        pass  # never let tracing break the tool


# ---------------------------------------------------------------------------
# Decorator
# ---------------------------------------------------------------------------

def trace_tool(func: Optional[Callable] = None, *, name: Optional[str] = None):
    """Decorator that logs every call to *func* in the tool trace JSONL.

    Usage::

        @trace_tool
        def compute_metrics(expr): ...

        @trace_tool(name="smt_check")
        def check_equivalence(a, b): ...
    """
    def decorator(fn: Callable) -> Callable:
        tool_name = name or fn.__qualname__

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            # Serialise inputs (use param names where possible)
            import inspect
            sig = inspect.signature(fn)
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            inputs = {k: _safe_serialize(v) for k, v in bound.arguments.items()}

            t0 = time.perf_counter()
            error_text = None
            output = None
            try:
                result = fn(*args, **kwargs)
                output = _safe_serialize(result)
                return result
            except Exception as exc:
                error_text = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                entry = {
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "tool": tool_name,
                    "elapsed_ms": round(elapsed_ms, 3),
                    "inputs": inputs,
                    "output": output,
                    "error": error_text,
                    "benchmark": os.environ.get("AGENTIC_BENCHMARK_NAME", ""),
                }
                _append_trace(entry)

        return wrapper

    if func is not None:
        return decorator(func)
    return decorator
