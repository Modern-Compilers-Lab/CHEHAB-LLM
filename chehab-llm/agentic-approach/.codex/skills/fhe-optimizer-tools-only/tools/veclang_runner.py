"""
Standalone VecLang runner for executing expressions through the CHEHAB compiler.

This module replicates the MCP server's `run_veclang_expression` /
`run_veclang_expression_repeated` pipeline without importing from the MCP
codebase.  It:

1. Writes the expression + metadata footer to ``vectorized_code.txt``.
2. Extracts input symbols, writes ``inputs.txt`` and ``fhe_io_example.txt``.
3. Copies the HE template files (CMakeLists.txt, main.cpp, utils.*).
4. Runs the ``veclang_runtime`` executable (code-generation).
5. Runs ``cmake -S . -B build`` + ``cmake --build build`` (HE compilation).
6. Runs the resulting ``main`` binary (HE execution).
7. Parses ``execution_time_(ms)`` and ``Remaining_noise_budget`` from output.
8. Supports *repeated execution* for statistical robustness.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from .ast import Expr, Op, walk
from .parser import parse_sexpr
from .tracing import trace_tool

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Reserved VecLang symbols (not variable names)
# ---------------------------------------------------------------------------
_VECLANG_RESERVED_SYMBOLS = frozenset({
    "Vec", "VecAdd", "VecMul", "VecMinus", "VecNeg",
    "VecAddRot", "VecMulRot", "VecMinusRot", "Rot", "SumVec",
})

# ---------------------------------------------------------------------------
# Regex patterns for parsing HE execution output
# ---------------------------------------------------------------------------
_EXEC_MS_RE = re.compile(r"execution_time_\(ms\):\s*([0-9]+(?:\.[0-9]+)?)")
_MS_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*ms")
_NOISE_RE = re.compile(r"Remaining_noise_budget:\s*(-?[0-9]+)")
_CIPHERTEXT_NOISE_LINE_RE = re.compile(
    r"^[^:\s]+:\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*$", re.MULTILINE,
)


def _infer_vector_width(expr: Expr) -> int:
    """Infer vector width from the expression AST.

    For pure scalar expressions, fall back to width 1. For vector expressions,
    require a single consistent Vec width across the tree.
    """
    if isinstance(expr, Op) and expr.op == "Vec":
        width = len(expr.args)
        if width < 1:
            raise ValueError("Outer Vec must contain at least one lane")
        return width

    widths: List[int] = []
    for node in walk(expr):
        if isinstance(node, Op) and node.op == "Vec":
            widths.append(len(node.args))

    if not widths:
        return 1

    unique_widths = sorted(set(widths))
    if len(unique_widths) > 1:
        raise ValueError(
            f"Ambiguous vector_width from Vec widths {unique_widths}. "
            "Ensure the expression uses a consistent vector width."
        )

    inferred = unique_widths[0]
    if inferred < 1:
        raise ValueError("Vec width must be >= 1")
    return inferred


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class CommandResult:
    """Lightweight record of a subprocess run."""
    command: List[str]
    cwd: str
    exit_code: int
    stdout: str
    stderr: str
    duration_seconds: float
    timed_out: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "command": self.command,
            "cwd": self.cwd,
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_seconds": self.duration_seconds,
            "timed_out": self.timed_out,
        }


@dataclass
class RunResult:
    """Complete result of a VecLang expression evaluation."""
    success: bool
    error: Optional[str] = None
    error_stage: Optional[str] = None
    # HE execution metrics (None when execution failed)
    execution_time_ms: Optional[float] = None
    remaining_noise_budget: Optional[int] = None
    # Detailed logs
    run_root: Optional[str] = None
    codegen_result: Optional[Dict[str, Any]] = None
    he_build_results: Optional[List[Dict[str, Any]]] = None
    he_run_result: Optional[Dict[str, Any]] = None


@dataclass
class RepeatedRunResult:
    """Result of repeated VecLang execution for statistical robustness."""
    success: bool
    error: Optional[str] = None
    error_stage: Optional[str] = None
    execution_runs: int = 0
    # Mean metrics across all runs
    mean_execution_time_ms: Optional[float] = None
    mean_remaining_noise_budget: Optional[float] = None
    # Per-run metrics
    per_run_execution_time_ms: Optional[List[Optional[float]]] = None
    per_run_remaining_noise_budget: Optional[List[Optional[int]]] = None
    # From the first (full) run
    run_root: Optional[str] = None


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class VecLangRunnerConfig:
    """
    Configuration for the standalone VecLang runner.

    Attributes:
        workspace_root:  Root of the CHEHAB repository (contains ``build/``,
                         ``benchmarks/``).
        build_dir:       Pre-built build directory (default: ``workspace_root / "build"``).
        vector_width:    Optional vector width for the expression footer. When
                         omitted, infer it from the expression.
        input_slot_count: Number of input ciphertext slots.
        default_input_value: Default plaintext value for each slot.
        input_values:    Optional per-symbol overrides for slot values.
        timeout_seconds: Maximum wall-clock time per subprocess call.
        execution_runs:  How many times to execute the HE binary (≥ 2 for
                         repeated-execution mode).
        cleanup:         If True, remove temporary run directories after
                         execution.
    """
    workspace_root: Path
    build_dir: Optional[Path] = None
    vector_width: Optional[int] = None
    input_slot_count: int = 1
    default_input_value: int = 1
    input_values: Optional[Dict[str, Any]] = None
    timeout_seconds: float = 120.0
    execution_runs: int = 10
    cleanup: bool = False

    def __post_init__(self) -> None:
        self.workspace_root = Path(self.workspace_root).resolve()
        if self.build_dir is None:
            self.build_dir = self.workspace_root / "build"
        else:
            self.build_dir = Path(self.build_dir).resolve()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def extract_expression_symbols(expression: str) -> List[str]:
    """Extract non-reserved alphabetic tokens from a VecLang expression."""
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", expression)
    result: List[str] = []
    seen: set = set()
    for tok in tokens:
        if tok in _VECLANG_RESERVED_SYMBOLS or tok in seen:
            continue
        seen.add(tok)
        result.append(tok)
    return result


def parse_he_metrics(output: str) -> Dict[str, Any]:
    """
    Parse execution_time_ms and remaining_noise_budget from HE main output.
    """
    metrics: Dict[str, Any] = {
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

    # Fallback: per-ciphertext noise lines → take the minimum budget
    ct_matches = _CIPHERTEXT_NOISE_LINE_RE.findall(output)
    if ct_matches:
        budgets = [int(m[1]) for m in ct_matches]
        metrics["remaining_noise_budget"] = min(budgets)

    return metrics


def _write_inputs_file(path: Path, symbols: List[str]) -> None:
    """Write inputs.txt (symbol names + type indicators)."""
    names_line = " ".join(symbols)
    types_line = " ".join("1" for _ in symbols)
    path.write_text(f"{names_line}\n{types_line}\n", encoding="utf-8")


def _write_seed_io_file(
    io_file: Path,
    symbols: List[str],
    input_slot_count: int,
    default_input_value: int,
    input_values: Optional[Dict[str, Any]] = None,
) -> None:
    """Write fhe_io_example.txt for the HE runtime."""
    input_values = input_values or {}
    lines = [f"{input_slot_count} {len(symbols)} 1"]

    for symbol in symbols:
        value = input_values.get(symbol, default_input_value)
        if isinstance(value, int):
            values = [value] * input_slot_count
        else:
            if len(value) != input_slot_count:
                raise ValueError(
                    f"input_values[{symbol!r}] must have length {input_slot_count}, "
                    f"got {len(value)}"
                )
            values = value
        joined = " ".join(str(v) for v in values)
        lines.append(f"{symbol} 1 0 {joined}")

    output_values = " ".join("0" for _ in range(input_slot_count))
    lines.append(f"output 1 {output_values}")
    io_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _copy_he_template_files(workspace_root: Path, he_dir: Path) -> None:
    """Copy HE template files into the execution directory."""
    template_dir = workspace_root / "benchmarks" / "veclang_runtime" / "he_template"
    template_files = ("CMakeLists.txt", "main.cpp", "utils.cpp", "utils.hpp")

    missing = [f for f in template_files if not (template_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing HE template files in {template_dir}: {', '.join(missing)}"
        )

    for filename in template_files:
        shutil.copy2(template_dir / filename, he_dir / filename)


def _run_command(
    command: List[str],
    cwd: Path,
    timeout_seconds: float,
) -> CommandResult:
    """
    Execute a subprocess, capturing stdout/stderr.

    Does NOT raise on non-zero exit — the caller decides how to handle
    failures (penalty-based scoring).
    """
    import time
    start = time.monotonic()
    timed_out = False

    try:
        proc = subprocess.run(
            command,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        duration = time.monotonic() - start
        return CommandResult(
            command=command,
            cwd=str(cwd),
            exit_code=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            duration_seconds=duration,
            timed_out=False,
        )
    except subprocess.TimeoutExpired:
        duration = time.monotonic() - start
        return CommandResult(
            command=command,
            cwd=str(cwd),
            exit_code=-1,
            stdout="",
            stderr=f"Command timed out after {timeout_seconds}s",
            duration_seconds=duration,
            timed_out=True,
        )
    except OSError as exc:
        duration = time.monotonic() - start
        return CommandResult(
            command=command,
            cwd=str(cwd),
            exit_code=-1,
            stdout="",
            stderr=str(exc),
            duration_seconds=duration,
            timed_out=False,
        )


# ---------------------------------------------------------------------------
# Main entry points
# ---------------------------------------------------------------------------

@trace_tool
def run_veclang_expression(
    expression: str,
    config: VecLangRunnerConfig,
) -> RunResult:
    """
    Execute a single VecLang expression through the full CHEHAB pipeline.

    Returns a ``RunResult`` — **never raises** on execution failure.
    Instead, ``result.success`` is ``False`` and ``result.error`` describes
    what went wrong.  This enables penalty-based scoring in the evaluator.
    """
    expression_stripped = expression.strip()
    if not expression_stripped:
        return RunResult(success=False, error="Empty expression", error_stage="validation")

    try:
        parsed_expr = parse_sexpr(expression_stripped)
        inferred_vector_width = _infer_vector_width(parsed_expr)
    except Exception as exc:
        logger.error("VecLang vector_width inference failed: %s", exc)
        return RunResult(
            success=False,
            error=f"Vector width inference failed: {exc}",
            error_stage="validation",
        )

    # --- Directory setup ---
    run_id = str(uuid4())
    run_root = config.build_dir / "veclang_runs" / run_id
    bench_dir = run_root / "bench"
    he_dir = bench_dir / "he"
    logger.info(
        "VecLang run start | run_id=%s workspace_root=%s build_dir=%s timeout=%.2fs execution_runs=%d",
        run_id,
        config.workspace_root,
        config.build_dir,
        config.timeout_seconds,
        config.execution_runs,
    )
    try:
        run_root.mkdir(parents=True, exist_ok=True)
        bench_dir.mkdir(parents=True, exist_ok=True)
        he_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.error("VecLang run setup failed | run_id=%s error=%s", run_id, exc)
        return RunResult(success=False, error=f"Directory creation failed: {exc}", error_stage="setup")

    # Keep the default execution context slot-first: scalar inputs unless the
    # caller explicitly provides packed-lane semantics.
    io_slot_count = max(1, config.input_slot_count)
    footer_width = (
        max(1, config.vector_width)
        if config.vector_width is not None
        else inferred_vector_width
    )
    logger.info(
        "VecLang run params | input_slot_count=%d | vector_width=%d%s",
        io_slot_count,
        footer_width,
        "" if config.vector_width is not None else " (inferred)",
    )

    # --- Write vectorized_code.txt ---
    metadata_line = f"{footer_width} {footer_width} 1 0"
    (run_root / "vectorized_code.txt").write_text(
        f"{expression_stripped}\n{metadata_line}\n", encoding="utf-8",
    )

    # --- Write input files ---
    symbols = extract_expression_symbols(expression_stripped)
    _write_inputs_file(run_root / "inputs.txt", symbols)
    _write_seed_io_file(
        io_file=bench_dir / "fhe_io_example.txt",
        symbols=symbols,
        input_slot_count=io_slot_count,
        default_input_value=config.default_input_value,
        input_values=config.input_values,
    )

    # --- Copy HE template ---
    try:
        _copy_he_template_files(config.workspace_root, he_dir)
    except FileNotFoundError as exc:
        return RunResult(success=False, error=str(exc), error_stage="template_copy")

    # --- Run veclang_runtime (code-generation) ---
    runtime_exe = config.build_dir / "benchmarks" / "veclang_runtime" / "veclang_runtime"
    if not runtime_exe.exists():
        logger.error("VecLang codegen binary missing | run_id=%s path=%s", run_id, runtime_exe)
        return RunResult(
            success=False,
            error=f"veclang_runtime executable not found: {runtime_exe}",
            error_stage="codegen",
        )

    logger.info(
        "VecLang stage start | run_id=%s stage=codegen cwd=%s command=%s",
        run_id,
        bench_dir,
        [str(runtime_exe)],
    )
    codegen = _run_command([str(runtime_exe)], bench_dir, config.timeout_seconds)
    logger.info(
        "VecLang stage end | run_id=%s stage=codegen exit_code=%d duration=%.2fs timed_out=%s stdout_bytes=%d stderr_bytes=%d",
        run_id,
        codegen.exit_code,
        codegen.duration_seconds,
        codegen.timed_out,
        len(codegen.stdout),
        len(codegen.stderr),
    )
    if codegen.exit_code != 0:
        logger.warning(
            "VecLang stage failed | run_id=%s stage=codegen exit_code=%d",
            run_id,
            codegen.exit_code,
        )
        return RunResult(
            success=False,
            error=f"veclang_runtime codegen failed (exit {codegen.exit_code}): {codegen.stderr[:500]}",
            error_stage="codegen",
            run_root=str(run_root),
            codegen_result=codegen.to_dict(),
        )

    # --- cmake configure ---
    logger.info(
        "VecLang stage start | run_id=%s stage=he_configure cwd=%s command=%s",
        run_id,
        he_dir,
        ["cmake", "-S", ".", "-B", "build"],
    )
    cmake_configure = _run_command(
        ["cmake", "-S", ".", "-B", "build"], he_dir, config.timeout_seconds,
    )
    logger.info(
        "VecLang stage end | run_id=%s stage=he_configure exit_code=%d duration=%.2fs timed_out=%s stdout_bytes=%d stderr_bytes=%d",
        run_id,
        cmake_configure.exit_code,
        cmake_configure.duration_seconds,
        cmake_configure.timed_out,
        len(cmake_configure.stdout),
        len(cmake_configure.stderr),
    )
    if cmake_configure.exit_code != 0:
        logger.warning(
            "VecLang stage failed | run_id=%s stage=he_configure exit_code=%d",
            run_id,
            cmake_configure.exit_code,
        )
        return RunResult(
            success=False,
            error=f"cmake configure failed (exit {cmake_configure.exit_code}): {cmake_configure.stderr[:500]}",
            error_stage="he_configure",
            run_root=str(run_root),
            codegen_result=codegen.to_dict(),
            he_build_results=[cmake_configure.to_dict()],
        )

    # --- cmake build ---
    logger.info(
        "VecLang stage start | run_id=%s stage=he_build cwd=%s command=%s",
        run_id,
        he_dir,
        ["cmake", "--build", "build"],
    )
    cmake_build = _run_command(
        ["cmake", "--build", "build"], he_dir, config.timeout_seconds,
    )
    logger.info(
        "VecLang stage end | run_id=%s stage=he_build exit_code=%d duration=%.2fs timed_out=%s stdout_bytes=%d stderr_bytes=%d",
        run_id,
        cmake_build.exit_code,
        cmake_build.duration_seconds,
        cmake_build.timed_out,
        len(cmake_build.stdout),
        len(cmake_build.stderr),
    )
    if cmake_build.exit_code != 0:
        logger.warning(
            "VecLang stage failed | run_id=%s stage=he_build exit_code=%d",
            run_id,
            cmake_build.exit_code,
        )
        return RunResult(
            success=False,
            error=f"cmake build failed (exit {cmake_build.exit_code}): {cmake_build.stderr[:500]}",
            error_stage="he_build",
            run_root=str(run_root),
            codegen_result=codegen.to_dict(),
            he_build_results=[cmake_configure.to_dict(), cmake_build.to_dict()],
        )

    # --- Run HE binary ---
    he_main = he_dir / "build" / "main"
    if not he_main.exists():
        logger.error("VecLang HE binary missing | run_id=%s path=%s", run_id, he_main)
        return RunResult(
            success=False,
            error=f"HE executable not produced: {he_main}",
            error_stage="he_build",
            run_root=str(run_root),
            codegen_result=codegen.to_dict(),
            he_build_results=[cmake_configure.to_dict(), cmake_build.to_dict()],
        )

    logger.info(
        "VecLang stage start | run_id=%s stage=he_execution cwd=%s command=%s",
        run_id,
        he_main.parent,
        [str(he_main)],
    )
    he_run = _run_command([str(he_main)], he_main.parent, config.timeout_seconds)
    logger.info(
        "VecLang stage end | run_id=%s stage=he_execution exit_code=%d duration=%.2fs timed_out=%s stdout_bytes=%d stderr_bytes=%d",
        run_id,
        he_run.exit_code,
        he_run.duration_seconds,
        he_run.timed_out,
        len(he_run.stdout),
        len(he_run.stderr),
    )
    if he_run.exit_code != 0:
        logger.warning(
            "VecLang stage failed | run_id=%s stage=he_execution exit_code=%d",
            run_id,
            he_run.exit_code,
        )
        return RunResult(
            success=False,
            error=f"HE execution failed (exit {he_run.exit_code}): {he_run.stderr[:500]}",
            error_stage="he_execution",
            run_root=str(run_root),
            codegen_result=codegen.to_dict(),
            he_build_results=[cmake_configure.to_dict(), cmake_build.to_dict()],
            he_run_result=he_run.to_dict(),
        )

    # --- Parse metrics ---
    combined_output = f"{he_run.stdout}\n{he_run.stderr}"
    metrics = parse_he_metrics(combined_output)
    logger.info(
        "VecLang run success | run_id=%s execution_time_ms=%s remaining_noise_budget=%s",
        run_id,
        metrics.get("execution_time_ms"),
        metrics.get("remaining_noise_budget"),
    )

    return RunResult(
        success=True,
        execution_time_ms=metrics.get("execution_time_ms"),
        remaining_noise_budget=metrics.get("remaining_noise_budget"),
        run_root=str(run_root),
        codegen_result=codegen.to_dict(),
        he_build_results=[cmake_configure.to_dict(), cmake_build.to_dict()],
        he_run_result=he_run.to_dict(),
    )


@trace_tool
def run_veclang_expression_repeated(
    expression: str,
    config: VecLangRunnerConfig,
) -> RepeatedRunResult:
    """
    Execute a VecLang expression repeatedly for statistical robustness.

    Builds once, then re-runs the HE binary ``config.execution_runs`` times,
    averaging execution_time_ms and remaining_noise_budget.

    Returns a ``RepeatedRunResult`` — **never raises** on execution failure.
    """
    execution_runs = max(2, config.execution_runs)
    logger.info(
        "VecLang repeated run start | requested_runs=%d effective_runs=%d",
        config.execution_runs,
        execution_runs,
    )
    logger.info(
        "VecLang repeated run | input_slot_count=%d | vector_width=%s",
        max(1, config.input_slot_count),
        config.vector_width if config.vector_width is not None else "infer-from-expression",
    )

    # --- First run: full pipeline (build + execute) ---
    first = run_veclang_expression(expression, config)
    if not first.success:
        logger.warning(
            "VecLang repeated run aborted | reason=%s stage=%s",
            first.error,
            first.error_stage,
        )
        return RepeatedRunResult(
            success=False,
            error=first.error,
            error_stage=first.error_stage,
            run_root=first.run_root,
        )

    # Collect first-run metrics
    exec_times: List[Optional[float]] = [first.execution_time_ms]
    noise_budgets: List[Optional[int]] = [first.remaining_noise_budget]

    # --- Repeated executions (re-run the HE binary only) ---
    run_root = Path(first.run_root)
    he_main = run_root / "bench" / "he" / "build" / "main"
    if not he_main.exists():
        logger.error("VecLang repeated run missing HE binary | run_root=%s path=%s", first.run_root, he_main)
        return RepeatedRunResult(
            success=False,
            error=f"HE executable missing after initial run: {he_main}",
            error_stage="he_execution",
            run_root=first.run_root,
        )

    for i in range(execution_runs - 1):
        logger.info(
            "VecLang repeated stage start | run_root=%s stage=he_execution_repeat pass=%d/%d",
            first.run_root,
            i + 2,
            execution_runs,
        )
        he_run = _run_command([str(he_main)], he_main.parent, config.timeout_seconds)
        logger.info(
            "VecLang repeated stage end | run_root=%s stage=he_execution_repeat pass=%d/%d exit_code=%d duration=%.2fs timed_out=%s",
            first.run_root,
            i + 2,
            execution_runs,
            he_run.exit_code,
            he_run.duration_seconds,
            he_run.timed_out,
        )
        if he_run.exit_code != 0:
            logger.warning(
                "Repeated HE run %d/%d failed (exit %d)",
                i + 2, execution_runs, he_run.exit_code,
            )
            exec_times.append(None)
            noise_budgets.append(None)
            continue

        metrics = parse_he_metrics(f"{he_run.stdout}\n{he_run.stderr}")
        exec_times.append(metrics.get("execution_time_ms"))
        noise_budgets.append(metrics.get("remaining_noise_budget"))

    # --- Compute means (ignoring None values) ---
    valid_times = [t for t in exec_times if t is not None]
    valid_budgets = [b for b in noise_budgets if b is not None]
    mean_execution_time = sum(valid_times) / len(valid_times) if valid_times else None
    mean_noise_budget = sum(valid_budgets) / len(valid_budgets) if valid_budgets else None

    logger.info(
        "VecLang repeated run complete | run_root=%s runs=%d valid_time_samples=%d valid_noise_samples=%d mean_execution_time_ms=%s mean_remaining_noise_budget=%s",
        first.run_root,
        execution_runs,
        len(valid_times),
        len(valid_budgets),
        mean_execution_time,
        mean_noise_budget,
    )

    return RepeatedRunResult(
        success=True,
        execution_runs=execution_runs,
        mean_execution_time_ms=mean_execution_time,
        mean_remaining_noise_budget=mean_noise_budget,
        per_run_execution_time_ms=exec_times,
        per_run_remaining_noise_budget=noise_budgets,
        run_root=first.run_root,
    )


def cleanup_run(run_root: str | Path) -> None:
    """Remove a temporary run directory."""
    path = Path(run_root)
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


__all__ = [
    "VecLangRunnerConfig",
    "RunResult",
    "RepeatedRunResult",
    "CommandResult",
    "run_veclang_expression",
    "run_veclang_expression_repeated",
    "extract_expression_symbols",
    "parse_he_metrics",
    "cleanup_run",
]
