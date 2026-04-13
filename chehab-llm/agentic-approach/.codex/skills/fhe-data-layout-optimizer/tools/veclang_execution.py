from __future__ import annotations

import json
import logging
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from .ast import Expr, Op, Var, walk
from .parser import ParseError, parse_sexpr

logger = logging.getLogger(__name__)

_EXEC_MS_RE = re.compile(r"execution_time_\(ms\):\s*([0-9]+(?:\.[0-9]+)?)")
_MS_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*ms")
_NOISE_RE = re.compile(r"Remaining_noise_budget:\s*(-?[0-9]+)")
_CIPHERTEXT_NOISE_LINE_RE = re.compile(
    r"^[^:\s]+:\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*$",
    re.MULTILINE,
)


class VecLangExecutionError(RuntimeError):
    pass


class CommandExecutionError(RuntimeError):
    def __init__(self, message: str, result: dict[str, Any]) -> None:
        super().__init__(message)
        self.result = result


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

    def to_dict(self) -> dict[str, Any]:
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
    def __init__(self, max_output_bytes: int = 2_000_000) -> None:
        self._max_output_bytes = max_output_bytes

    def run(
        self,
        command: list[str],
        cwd: Path,
        timeout_seconds: float,
        cancel_event: threading.Event | None = None,
        check: bool = True,
    ) -> CommandResult:
        start = time.monotonic()
        popen_kwargs = _process_group_kwargs()
        proc = subprocess.Popen(  # pylint: disable=consider-using-with
            list(command),
            cwd=str(cwd),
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
        stdout_thread = threading.Thread(
            target=_drain_stream, args=(proc.stdout, stdout_collector), daemon=True
        )
        stderr_thread = threading.Thread(
            target=_drain_stream, args=(proc.stderr, stderr_collector), daemon=True
        )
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
                    pass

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


def _process_group_kwargs() -> dict[str, Any]:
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


def _drain_stream(stream: Any, collector: _OutputCollector) -> None:
    try:
        while True:
            chunk = stream.read(8192)
            if not chunk:
                break
            collector.add(chunk)
    finally:
        stream.close()


def _parse_expression(expression: str) -> Expr:
    try:
        return parse_sexpr(expression)
    except ParseError as exc:
        raise VecLangExecutionError(f"Failed to parse expression: {exc}") from exc


def _extract_expression_symbols(expr: Expr) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for node in walk(expr):
        if isinstance(node, Var) and node.name not in seen:
            seen.add(node.name)
            result.append(node.name)
    return result


def _infer_vector_width(expr: Expr, explicit_width: int | None) -> int:
    if explicit_width is not None and explicit_width < 1:
        raise VecLangExecutionError("vector_width must be >= 1")

    if isinstance(expr, Op) and expr.op == "Vec":
        width = len(expr.args)
        if width < 1:
            raise VecLangExecutionError("Outer Vec must contain at least one lane")
        if explicit_width is not None and explicit_width != width:
            raise VecLangExecutionError(
                f"Explicit vector_width {explicit_width} does not match outer Vec width {width}"
            )
        return explicit_width or width

    widths: list[int] = []
    for node in walk(expr):
        if isinstance(node, Op) and node.op == "Vec":
            widths.append(len(node.args))

    unique = sorted(set(widths))
    if explicit_width is not None:
        if unique and any(width != explicit_width for width in unique):
            raise VecLangExecutionError(
                f"Explicit vector_width {explicit_width} does not match Vec widths {unique}"
            )
        return explicit_width

    if not unique:
        raise VecLangExecutionError(
            "Unable to infer vector_width from expression (no Vec nodes found). "
            "Provide vector_width explicitly if the task specifies a window/subvector width."
        )
    if len(unique) > 1:
        raise VecLangExecutionError(
            f"Ambiguous vector_width from Vec widths {unique}. Provide vector_width explicitly."
        )
    if unique[0] < 1:
        raise VecLangExecutionError("Vec width must be >= 1")
    return unique[0]


def infer_vector_width(expression: str, vector_width: int | None = None) -> int:
    expr = _parse_expression(expression)
    return _infer_vector_width(expr, vector_width)


def parse_he_metrics(output: str) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "execution_time_ms": None,
        "remaining_noise_budget": None,
    }

    exec_match = _EXEC_MS_RE.search(output)
    if not exec_match:
        exec_match = _MS_RE.search(output)
    if exec_match:
        metrics["execution_time_ms"] = float(exec_match.group(1))

    noise_match = _NOISE_RE.search(output)
    if noise_match:
        metrics["remaining_noise_budget"] = int(noise_match.group(1))
        return metrics

    ciphertext_noise_matches = _CIPHERTEXT_NOISE_LINE_RE.findall(output)
    if ciphertext_noise_matches:
        budgets = [int(match[1]) for match in ciphertext_noise_matches]
        metrics["remaining_noise_budget"] = min(budgets)

    return metrics


def _write_inputs_file(path: Path, symbols: list[str]) -> None:
    names_line = " ".join(symbols)
    types_line = " ".join("1" for _ in symbols)
    path.write_text(f"{names_line}\n{types_line}\n", encoding="utf-8")


def _write_seed_io_file(
    io_file: Path,
    symbols: list[str],
    input_slot_count: int,
    default_input_value: int,
    input_values: dict[str, int | list[int]],
) -> None:
    lines = [f"{input_slot_count} {len(symbols)} 1"]

    for symbol in symbols:
        value = input_values.get(symbol, default_input_value)
        if isinstance(value, int):
            values = [value] * input_slot_count
        else:
            if len(value) != input_slot_count:
                raise VecLangExecutionError(
                    f"input_values[{symbol!r}] must have length {input_slot_count}, got {len(value)}"
                )
            values = value

        joined_values = " ".join(str(entry) for entry in values)
        lines.append(f"{symbol} 1 0 {joined_values}")

    output_values = " ".join("0" for _ in range(input_slot_count))
    lines.append(f"output 1 {output_values}")
    io_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _copy_he_template_files(workspace_root: Path, he_dir: Path) -> None:
    template_dir = workspace_root / "benchmarks" / "veclang_runtime" / "he_template"
    template_files = ("CMakeLists.txt", "main.cpp", "utils.cpp", "utils.hpp")

    missing = [name for name in template_files if not (template_dir / name).exists()]
    if missing:
        missing_files = ", ".join(missing)
        raise VecLangExecutionError(
            f"Missing HE template files in {template_dir}: {missing_files}"
        )

    for filename in template_files:
        shutil.copy2(template_dir / filename, he_dir / filename)


def _resolve_workspace_root(workspace_root: str | Path | None) -> Path:
    if workspace_root is not None:
        return Path(workspace_root).resolve()
    env_root = os.environ.get("CHEHAB_WORKSPACE_ROOT")
    if env_root:
        return Path(env_root).resolve()

    start = Path(__file__).resolve()
    for parent in [start, *start.parents]:
        if (parent / "CMakeLists.txt").exists() and (parent / "benchmarks").exists():
            return parent
    raise VecLangExecutionError(
        "Unable to locate workspace root. Set CHEHAB_WORKSPACE_ROOT or pass workspace_root."
    )


def _resolve_build_dir(workspace_root: Path, build_dir: str | Path | None) -> Path:
    if build_dir is not None:
        return Path(build_dir).resolve()
    env_build = os.environ.get("CHEHAB_BUILD_DIR")
    if env_build:
        return Path(env_build).resolve()
    return workspace_root / "build"


def _run_checked(
    runner: ProcessRunner,
    command: list[str],
    cwd: Path,
    timeout_seconds: float,
    cancel_event: threading.Event | None,
) -> CommandResult:
    try:
        return runner.run(command, cwd, timeout_seconds, cancel_event, check=True)
    except CommandExecutionError as exc:
        payload = json.dumps(
            {
                "command": command,
                "cwd": str(cwd),
                "details": exc.result,
            }
        )
        raise VecLangExecutionError(f"Command failed: {payload}") from exc


def run_veclang_expression(
    expression: str,
    vector_width: int | None = None,
    initial_ruleset: int = 2,
    input_slot_count: int = 1,
    default_input_value: int = 1,
    input_values: dict[str, int | list[int]] | None = None,
    timeout_seconds: float = 120.0,
    workspace_root: str | Path | None = None,
    build_dir: str | Path | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    del initial_ruleset

    expression_stripped = expression.strip()
    if not expression_stripped:
        raise VecLangExecutionError("Expression must not be empty")

    expr = _parse_expression(expression_stripped)
    inferred_vector_width = _infer_vector_width(expr, vector_width)
    # Force input_slot_count to 1 regardless of the parameter value
    io_slot_count = 1
    footer_width = max(1, int(inferred_vector_width))

    print(f"Input Slot Count: {io_slot_count}")
    print(f"Vector Length: {footer_width}")

    logger.info(
        "run_veclang_expression | input_slot_count forced to %d | "
        "inferred vector_width=%d (explicit=%s)",
        io_slot_count,
        footer_width,
        vector_width,
    )

    workspace_root_path = _resolve_workspace_root(workspace_root)
    build_dir_path = _resolve_build_dir(workspace_root_path, build_dir)

    run_id = str(uuid4())
    run_root = build_dir_path / "veclang_runs" / run_id
    bench_dir = run_root / "bench"
    he_dir = bench_dir / "he"
    run_root.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)
    he_dir.mkdir(parents=True, exist_ok=True)

    runtime_metadata = {
        "slot_count": footer_width,
        "vector_size": footer_width,
        "stop_reached": 1,
        "iteration_marker": 0,
    }
    metadata_line = (
        f"{runtime_metadata['slot_count']} {runtime_metadata['vector_size']} "
        f"{runtime_metadata['stop_reached']} {runtime_metadata['iteration_marker']}"
    )
    (run_root / "vectorized_code.txt").write_text(
        f"{expression_stripped}\n{metadata_line}\n",
        encoding="utf-8",
    )

    symbols = _extract_expression_symbols(expr)
    _write_inputs_file(run_root / "inputs.txt", symbols)
    _write_seed_io_file(
        io_file=bench_dir / "fhe_io_example.txt",
        symbols=symbols,
        input_slot_count=io_slot_count,
        default_input_value=default_input_value,
        input_values=input_values or {},
    )
    _copy_he_template_files(workspace_root_path, he_dir)

    runtime_exe = build_dir_path / "benchmarks" / "veclang_runtime" / "veclang_runtime"
    if not runtime_exe.exists():
        raise VecLangExecutionError(
            f"veclang_runtime executable not found at {runtime_exe}. "
            "Build the project first."
        )

    runner = ProcessRunner()
    codegen_result = _run_checked(runner, [str(runtime_exe)], bench_dir, timeout_seconds, cancel_event)
    he_configure_result = _run_checked(
        runner,
        ["cmake", "-S", ".", "-B", "build"],
        he_dir,
        timeout_seconds,
        cancel_event,
    )
    he_build_result = _run_checked(
        runner,
        ["cmake", "--build", "build"],
        he_dir,
        timeout_seconds,
        cancel_event,
    )

    he_main = he_dir / "build" / "main"
    if not he_main.exists():
        raise VecLangExecutionError(f"HE executable not produced: {he_main}")

    he_run_result = _run_checked(
        runner,
        [str(he_main)],
        he_main.parent,
        timeout_seconds,
        cancel_event,
    )
    he_metrics = parse_he_metrics(f"{he_run_result.stdout}\n{he_run_result.stderr}")

    return {
        "mode": "veclang_seal_execution",
        "run_id": run_id,
        "run_root": str(run_root),
        "bench_dir": str(bench_dir),
        "vectorized_expression": expression_stripped,
        "inputs": symbols,
        "codegen_result": codegen_result.to_dict(),
        "he_build_results": [he_configure_result.to_dict(), he_build_result.to_dict()],
        "he_run_result": he_run_result.to_dict(),
        "he_metrics": he_metrics,
    }


def run_veclang_expression_repeated(
    expression: str,
    vector_width: int | None = None,
    initial_ruleset: int = 2,
    input_slot_count: int = 1,
    default_input_value: int = 1,
    input_values: dict[str, int | list[int]] | None = None,
    execution_runs: int = 10,
    timeout_seconds: float = 120.0,
    workspace_root: str | Path | None = None,
    build_dir: str | Path | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    del initial_ruleset

    if execution_runs < 2:
        raise VecLangExecutionError("execution_runs must be at least 2")

    logger.info(
        "run_veclang_expression_repeated | execution_runs=%d | "
        "input_slot_count will be forced to 1 | vector_width=%s (will be inferred if None)",
        execution_runs,
        vector_width,
    )

    single_run = run_veclang_expression(
        expression=expression,
        vector_width=vector_width,
        input_slot_count=1,
        default_input_value=default_input_value,
        input_values=input_values,
        timeout_seconds=timeout_seconds,
        workspace_root=workspace_root,
        build_dir=build_dir,
        cancel_event=cancel_event,
    )

    run_root = Path(single_run["run_root"])
    he_main = run_root / "bench" / "he" / "build" / "main"
    if not he_main.exists():
        raise VecLangExecutionError(f"HE executable not found after initial run: {he_main}")

    runner = ProcessRunner()
    he_run_results: list[dict[str, Any]] = [single_run["he_run_result"]]
    he_metrics_runs: list[dict[str, Any]] = [single_run["he_metrics"]]

    for _ in range(execution_runs - 1):
        he_run_result = _run_checked(
            runner,
            [str(he_main)],
            he_main.parent,
            timeout_seconds,
            cancel_event,
        )
        he_metrics = parse_he_metrics(f"{he_run_result.stdout}\n{he_run_result.stderr}")
        he_run_results.append(he_run_result.to_dict())
        he_metrics_runs.append(he_metrics)

    execution_values = [
        float(metrics["execution_time_ms"])
        for metrics in he_metrics_runs
        if metrics.get("execution_time_ms") is not None
    ]
    noise_values = [
        float(metrics["remaining_noise_budget"])
        for metrics in he_metrics_runs
        if metrics.get("remaining_noise_budget") is not None
    ]

    mean_metrics = {
        "execution_time_ms": (
            sum(execution_values) / len(execution_values) if execution_values else None
        ),
        "remaining_noise_budget": (
            sum(noise_values) / len(noise_values) if noise_values else None
        ),
    }

    return {
        "mode": "veclang_seal_execution_repeated",
        "run_id": single_run["run_id"],
        "run_root": single_run["run_root"],
        "bench_dir": single_run["bench_dir"],
        "vectorized_expression": single_run["vectorized_expression"],
        "inputs": single_run["inputs"],
        "codegen_result": single_run["codegen_result"],
        "he_build_results": single_run["he_build_results"],
        "execution_runs": execution_runs,
        "he_run_results": he_run_results,
        "he_metrics_runs": he_metrics_runs,
        "he_metrics_mean": mean_metrics,
    }


__all__ = [
    "VecLangExecutionError",
    "CommandResult",
    "ProcessRunner",
    "infer_vector_width",
    "parse_he_metrics",
    "run_veclang_expression",
    "run_veclang_expression_repeated",
]
