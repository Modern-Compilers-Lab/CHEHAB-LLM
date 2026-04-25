"""Standalone VecLang runner for executing expressions through the CHEHAB compiler.

This module is the **bridge** between in-memory VecLang AST / expression text
and the external CHEHAB / Homomorphic-Encryption (HE) tooling.  It replicates
the MCP server's ``run_veclang_expression`` /
``run_veclang_expression_repeated`` pipeline **without** importing from the
MCP codebase, so it can be used standalone from the evolve loop.

End-to-end pipeline (executed per evaluated candidate)
------------------------------------------------------

1.  **Validation / parsing**
    The s-expression is parsed via :func:`fhe_evolve.veclang_tools.parser.parse_sexpr`
    and the vector width is inferred by :func:`_infer_vector_width` (or taken
    from :attr:`VecLangRunnerConfig.vector_width` when provided).

2.  **Per-run scratch directory**
    A fresh UUID-named directory is created under
    ``<build_dir>/veclang_runs/<run_id>/`` containing:

    * ``vectorized_code.txt`` -- the program text + a metadata footer
      ``<width> <width> 1 0`` consumed by the ``veclang_runtime`` codegen
      binary.
    * ``inputs.txt``           -- non-reserved alphabetic symbols and a
      type-indicator line (``1`` for ciphertext).
    * ``bench/fhe_io_example.txt`` -- per-symbol input slot values plus the
      output placeholder, in the format expected by the HE runtime.
    * ``bench/he/{CMakeLists.txt, main.cpp, utils.cpp, utils.hpp}`` --
      copied verbatim from
      ``<workspace_root>/benchmarks/veclang_runtime/he_template/``.

3.  **Code-generation stage** -- runs the prebuilt
    ``<build_dir>/benchmarks/veclang_runtime/veclang_runtime`` executable
    with cwd = ``bench/`` so it can read the IO file and emit C++ HE code.

4.  **HE compilation stage** -- two ``cmake`` calls inside ``bench/he/``:

    * ``cmake -S . -B build`` (configure)
    * ``cmake --build build``  (build)

5.  **HE execution stage** -- runs ``bench/he/build/main`` with cwd =
    ``bench/he/build/`` (the binary expects relative paths there).

6.  **Metric parsing** -- :func:`parse_he_metrics` regex-extracts
    ``execution_time_(ms)`` and ``Remaining_noise_budget`` from the binary's
    combined stdout/stderr.  It falls back to ``"<n> ms"`` for the time and
    to per-ciphertext budget lines (taking the minimum) for the noise.

7.  **Repeated-execution mode** -- :func:`run_veclang_expression_repeated`
    builds once and re-invokes the produced HE binary
    ``execution_runs`` times for variance reduction.

External binaries / files invoked
---------------------------------

* ``<build_dir>/benchmarks/veclang_runtime/veclang_runtime`` (codegen).
* ``cmake`` from ``$PATH`` (configure + build).
* ``<run_root>/bench/he/build/main`` (HE binary).

No environment variables are explicitly set; the runner inherits the parent
process's environment.  All subprocesses respect
:attr:`VecLangRunnerConfig.timeout_seconds` and never raise on non-zero exit
-- callers convert failures into penalty scores.

Outputs captured
----------------

* ``RunResult`` / ``RepeatedRunResult`` dataclasses with parsed metrics and
  the full :class:`CommandResult` records (command, cwd, exit code, stdout,
  stderr, duration, timeout flag) for every stage.
"""

from __future__ import annotations

# Standard library imports.  ``logging`` -- structured stage logs;
# ``re`` -- regex parsers for HE output and symbol extraction;
# ``shutil`` -- copying HE template files and recursive cleanup;
# ``subprocess`` -- external binary / cmake invocation;
# ``dataclass`` / ``Path`` / typing -- pure data plumbing;
# ``uuid4`` -- per-run scratch directory naming (collision-free under
# parallel evolve workers).
import logging
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

# In-package imports.  ``parse_sexpr`` is used to validate the candidate
# expression and to build an AST that ``_infer_vector_width`` walks.
from .ast import Expr, Op, walk
from .parser import parse_sexpr

# Module-level logger.  All stage start / end / failure messages are emitted
# at INFO/WARNING level here so the evolve controller can correlate runs by
# ``run_id`` and ``run_root``.
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Reserved VecLang symbols (not variable names)
# ---------------------------------------------------------------------------
# These tokens appear in well-formed VecLang programs as *operators* /
# *literal constructors*, never as user-supplied input variables.
# :func:`extract_expression_symbols` filters them out before writing the
# inputs file so the HE runtime is not mis-told about phantom inputs.
_VECLANG_RESERVED_SYMBOLS = frozenset({
    "Vec", "VecAdd", "VecMul", "VecMinus", "VecNeg",
    "VecAddRot", "VecMulRot", "VecMinusRot", "Rot", "SumVec",
})

# ---------------------------------------------------------------------------
# Regex patterns for parsing HE execution output
# ---------------------------------------------------------------------------
# Primary pattern: the HE template prints ``execution_time_(ms): <float>``.
_EXEC_MS_RE = re.compile(r"execution_time_\(ms\):\s*([0-9]+(?:\.[0-9]+)?)")
# Fallback: any ``<number> ms`` token in the output.  Used only if the
# primary pattern misses (e.g. older template variant).
_MS_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*ms")
# Primary noise pattern: a single aggregated ``Remaining_noise_budget: <int>``.
_NOISE_RE = re.compile(r"Remaining_noise_budget:\s*(-?[0-9]+)")
# Fallback noise pattern: per-ciphertext lines of the form
# ``<name>: <budget>, <bits>, <something>``.  When matched, the *minimum*
# budget across ciphertexts is reported (the bottleneck of the circuit).
_CIPHERTEXT_NOISE_LINE_RE = re.compile(
    r"^[^:\s]+:\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*$", re.MULTILINE,
)


def _infer_vector_width(expr: Expr) -> int:
    """Infer the vector width to write into ``vectorized_code.txt``.

    The CHEHAB ``veclang_runtime`` codegen consumes a metadata footer
    ``<width> <width> 1 0`` -- it must match the actual width of the
    expression, otherwise the generated HE C++ allocates the wrong number
    of slots and the program either crashes or produces garbage.

    Resolution order:
        * If the *root* AST node is a ``Vec``, its arity is the width
          (this is the most explicit user-supplied signal).
        * Otherwise, walk the whole AST and collect every ``Vec`` arity:
            - No ``Vec`` anywhere -> scalar program -> width ``1``.
            - Exactly one distinct arity -> use it.
            - Multiple distinct arities -> ambiguous, raise
              :class:`ValueError`.

    Args:
        expr: A parsed VecLang AST node (output of
            :func:`fhe_evolve.veclang_tools.parser.parse_sexpr`).

    Returns:
        The positive integer vector width to embed in the codegen footer.

    Raises:
        ValueError: If the outer ``Vec`` is empty, the ``Vec`` widths in the
            tree disagree, or any inferred width is < 1.

    Called by:
        * :func:`run_veclang_expression` (this file).
        * ``tests/test_veclang_runner_inference.py`` -- direct unit tests.

    Calls:
        * :func:`fhe_evolve.veclang_tools.ast.walk` to traverse the tree.
    """
    # Fast path: the program is *literally* a top-level vector literal.
    # Its arity is unambiguously the desired width.
    if isinstance(expr, Op) and expr.op == "Vec":
        width = len(expr.args)
        if width < 1:
            raise ValueError("Outer Vec must contain at least one lane")
        return width

    # General path: collect every Vec node's arity inside the expression.
    widths: List[int] = []
    for node in walk(expr):
        if isinstance(node, Op) and node.op == "Vec":
            widths.append(len(node.args))

    # Pure-scalar program -- no ``Vec`` anywhere -> emit width 1 footer.
    if not widths:
        return 1

    # Multiple distinct arities -> we cannot pick one; the user must make
    # the program self-consistent before we can compile it.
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
    """Lightweight record of a single subprocess invocation.

    Every external call (``veclang_runtime``, ``cmake``, the HE ``main``
    binary) is wrapped in :func:`_run_command` and returns one of these.
    Callers serialise it via :meth:`to_dict` into ``RunResult.codegen_result``,
    ``he_build_results`` etc. so downstream consumers (evolve trace,
    reflection prompts) can inspect exactly what happened.

    Attributes:
        command: The argv list as passed to :func:`subprocess.run` -- useful
            for reproducing failures from the trace.
        cwd: Stringified working directory in which the command ran.  The
            cwd contract is load-bearing: the codegen binary, ``cmake`` and
            the HE ``main`` each expect a *specific* directory layout.
        exit_code: Process exit code; ``-1`` is used for timeouts and
            :class:`OSError` (e.g. binary missing, permission denied).
        stdout: Captured standard output (text mode).
        stderr: Captured standard error (text mode).  For timeouts and
            ``OSError`` this carries a synthetic explanatory message instead
            of the real child stderr.
        duration_seconds: Wall-clock time measured with ``time.monotonic``.
        timed_out: ``True`` iff :class:`subprocess.TimeoutExpired` fired.
    """
    command: List[str]
    cwd: str
    exit_code: int
    stdout: str
    stderr: str
    duration_seconds: float
    timed_out: bool

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly dict representation of this command run.

        Args:
            None.

        Returns:
            A ``dict`` mirroring the dataclass fields verbatim, suitable for
            embedding in :class:`RunResult` / :class:`RepeatedRunResult` and
            for logging.

        Raises:
            None.

        Called by:
            * :func:`run_veclang_expression` -- assembles ``codegen_result``,
              ``he_build_results``, ``he_run_result``.

        Calls:
            None (pure data shuffling).
        """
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
    """Complete result of a single VecLang expression evaluation.

    The runner *never* raises on pipeline failure -- the evaluator wants a
    consistent object so it can apply penalty-based scoring.  Stages can
    fail at: ``validation``, ``setup``, ``template_copy``, ``codegen``,
    ``he_configure``, ``he_build``, ``he_execution``.

    Attributes:
        success: ``True`` iff codegen, configure, build, and execution all
            succeeded.  Metrics may still be ``None`` if regex parsing
            failed despite a successful exit.
        error: Human-readable failure message; ``None`` on success.
            Includes a slice of stderr (first 500 bytes) for context.
        error_stage: Which pipeline stage failed (see list above); ``None``
            on success.
        execution_time_ms: HE binary self-reported execution time in
            milliseconds, parsed from ``execution_time_(ms): ...``.
            ``None`` if not parsed (or pipeline failed).
        remaining_noise_budget: Aggregated ciphertext noise budget (or the
            minimum across ciphertexts via the fallback regex).  ``None``
            if not parsed.
        run_root: Absolute path to the per-run scratch directory under
            ``<build_dir>/veclang_runs/<uuid>/``.  Useful for inspection
            and required by ``cleanup_run``.
        codegen_result: ``CommandResult.to_dict()`` for the
            ``veclang_runtime`` codegen call.
        he_build_results: Ordered list of ``CommandResult.to_dict()``
            entries: ``[cmake_configure, cmake_build]`` (the build entry
            may be missing if configure failed).
        he_run_result: ``CommandResult.to_dict()`` for the HE binary
            execution.  ``None`` until that stage runs.
    """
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
    """Aggregate result of a multi-run VecLang execution.

    Used by :func:`run_veclang_expression_repeated` for statistical
    robustness -- the HE binary is built once and re-run ``N`` times to
    average out timing jitter.

    Attributes:
        success: ``True`` iff the *first* full run (build + execute)
            succeeded.  Subsequent execute-only failures do not flip this
            to ``False``; they appear as ``None`` per-run entries instead.
        error: Failure message from the first run if it aborted; otherwise
            ``None``.
        error_stage: Stage at which the first run failed, mirroring
            :attr:`RunResult.error_stage`.
        execution_runs: Effective number of runs actually attempted (the
            requested count clamped to ``>= 2``).
        mean_execution_time_ms: Arithmetic mean of valid (non-``None``)
            ``execution_time_ms`` samples; ``None`` if every run failed
            to parse a time.
        mean_remaining_noise_budget: Arithmetic mean of valid (non-``None``)
            noise-budget samples; ``None`` if every run failed.  Note this
            is a ``float`` even though individual budgets are ``int``.
        per_run_execution_time_ms: Length-``execution_runs`` list of times
            per run (``None`` slots where the run failed or could not be
            parsed).  Index 0 is from the initial full pipeline run.
        per_run_remaining_noise_budget: Same shape as above but for noise
            budgets (``int`` or ``None`` per slot).
        run_root: ``run_root`` of the first run (the build directory shared
            by every repeat).
    """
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
    """Configuration bundle for the standalone VecLang runner.

    A single instance is constructed by the evaluator (see
    ``evaluate_veclang.py::_get_runner_config``) from environment variables
    and reused across many candidate expressions in an evolve run.

    Attributes:
        workspace_root: Absolute path to the root of the CHEHAB repository
            (must contain ``benchmarks/veclang_runtime/he_template/`` and a
            built ``build/`` tree).  Resolved to an absolute path in
            ``__post_init__``.
        build_dir: Pre-built build directory.  Defaults to
            ``workspace_root / "build"`` when not supplied.  Holds both the
            ``benchmarks/veclang_runtime/veclang_runtime`` codegen binary
            and the ``veclang_runs/<uuid>/`` per-run scratch tree.
        vector_width: Optional override for the codegen footer width.  When
            ``None``, :func:`_infer_vector_width` is asked to derive it
            from the parsed AST.
        input_slot_count: Number of plaintext slots packed into each input
            ciphertext (BFV/CKKS batching width).  Coerced to ``>= 1`` when
            written into ``fhe_io_example.txt``.
        default_input_value: Plaintext value used for every slot of every
            input symbol that has no explicit override in
            :attr:`input_values`.
        input_values: Optional ``{symbol_name: int | sequence_of_int}`` map.
            Integer values broadcast to all slots; sequences must have
            length ``input_slot_count``.
        timeout_seconds: Per-subprocess wall-clock cap.  Applied uniformly
            to codegen, ``cmake`` configure, ``cmake`` build, and each HE
            execution (including every repeat).
        execution_runs: Requested number of HE-binary repetitions in
            :func:`run_veclang_expression_repeated`.  Clamped to ``>= 2``
            internally; ``10`` is the project default.
        cleanup: If ``True``, the caller is expected to delete
            ``run_root`` after consuming results (the runner itself
            currently leaves cleanup to the caller via
            :func:`cleanup_run`).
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
        """Normalise ``workspace_root`` and ``build_dir`` to absolute paths.

        Args:
            None.

        Returns:
            None.  Mutates ``self`` in place.

        Raises:
            None directly; ``Path.resolve`` may raise ``OSError`` on a
            broken filesystem but that propagates to the caller.

        Called by:
            * Python dataclass machinery (auto-invoked after ``__init__``).

        Calls:
            * :class:`pathlib.Path` constructor and :meth:`Path.resolve`.
        """
        # Convert whatever the caller supplied (str, Path, ...) to an
        # absolute Path.  All downstream code joins relative segments to
        # this path, so getting it absolute here means logs and run_roots
        # are stable regardless of the process's cwd at evaluation time.
        self.workspace_root = Path(self.workspace_root).resolve()
        if self.build_dir is None:
            # Default convention: CHEHAB out-of-source build at <repo>/build/
            self.build_dir = self.workspace_root / "build"
        else:
            # Caller-supplied build_dir -- still normalise to absolute.
            self.build_dir = Path(self.build_dir).resolve()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def extract_expression_symbols(expression: str) -> List[str]:
    """Extract user-input symbol names from a VecLang expression text.

    Tokenises the raw program text via the C-identifier regex, then drops:
        * tokens in :data:`_VECLANG_RESERVED_SYMBOLS` (operators / Vec
          constructors), because they are not inputs.
        * duplicates -- order is preserved by remembering first occurrence.

    Numeric literals are naturally skipped because the regex requires an
    alphabetic / underscore lead character.

    Args:
        expression: Raw VecLang s-expression text (already stripped of
            outer whitespace).

    Returns:
        A list of unique symbol names in *first-occurrence* order.  This
        order is also the order in which they are written into
        ``inputs.txt`` and ``fhe_io_example.txt``, so the HE binary
        receives slot data in a deterministic layout.

    Raises:
        None.  Pure-text operation.

    Called by:
        * :func:`run_veclang_expression` (this file) -- to populate the
          inputs / IO files.
        * Re-exported in ``__all__`` for external introspection.

    Calls:
        * :func:`re.findall` with the identifier regex.
    """
    # Identifier regex: anchored at start of token, allows underscores.
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", expression)
    result: List[str] = []
    seen: set = set()
    for tok in tokens:
        # Skip reserved operators and already-emitted symbols (preserves
        # first-occurrence order).
        if tok in _VECLANG_RESERVED_SYMBOLS or tok in seen:
            continue
        seen.add(tok)
        result.append(tok)
    return result


def parse_he_metrics(output: str) -> Dict[str, Any]:
    """Extract HE timing and noise-budget metrics from binary output text.

    Two regexes are tried for the time, in priority order:
        1. ``execution_time_(ms): <float>`` -- the canonical line emitted
           by the HE template.
        2. ``<float> ms`` -- a generic fallback for older templates.

    Two regexes are tried for the noise, in priority order:
        1. ``Remaining_noise_budget: <int>`` -- the canonical aggregated
           line.  When matched the function returns immediately.
        2. Per-ciphertext lines ``<name>: <budget>, <bits>, <something>``;
           the *minimum* budget across ciphertexts is reported (the
           bottleneck representing how close to noise overflow the circuit
           ran).

    Args:
        output: Combined stdout + stderr of the HE ``main`` binary
            (joined by ``"\\n"`` upstream).

    Returns:
        A dict with two keys:
            * ``"execution_time_ms"``: ``float`` or ``None``.
            * ``"remaining_noise_budget"``: ``int`` or ``None``.

    Raises:
        None.  Failed parses surface as ``None`` values.

    Called by:
        * :func:`run_veclang_expression` after a successful HE execution.
        * :func:`run_veclang_expression_repeated` for every repeat run.
        * Re-exported in ``__all__``.

    Calls:
        * :data:`_EXEC_MS_RE`, :data:`_MS_RE`, :data:`_NOISE_RE`,
          :data:`_CIPHERTEXT_NOISE_LINE_RE` regex objects.
    """
    metrics: Dict[str, Any] = {
        "execution_time_ms": None,
        "remaining_noise_budget": None,
    }

    # Try the canonical time line first; fall back to the generic ``N ms``
    # pattern only if the canonical one is missing.
    exec_match = _EXEC_MS_RE.search(output)
    if not exec_match:
        exec_match = _MS_RE.search(output)
    if exec_match:
        metrics["execution_time_ms"] = float(exec_match.group(1))

    # Canonical aggregated noise line wins -- short-circuit when found so
    # the per-ciphertext minimum isn't accidentally used to overwrite it.
    noise_match = _NOISE_RE.search(output)
    if noise_match:
        metrics["remaining_noise_budget"] = int(noise_match.group(1))
        return metrics

    # Fallback: per-ciphertext noise lines → take the minimum budget
    ct_matches = _CIPHERTEXT_NOISE_LINE_RE.findall(output)
    if ct_matches:
        # Capture group 1 is the budget column; we ignore the other two
        # numeric columns and return the worst-case (smallest) budget.
        budgets = [int(m[1]) for m in ct_matches]
        metrics["remaining_noise_budget"] = min(budgets)

    return metrics


def _write_inputs_file(path: Path, symbols: List[str]) -> None:
    """Write the ``inputs.txt`` file consumed by ``veclang_runtime``.

    The file format is two whitespace-separated lines:
        line 1: input symbol names
        line 2: per-symbol type indicators (``1`` = ciphertext input)

    Args:
        path: Absolute path to write to (typically ``run_root/inputs.txt``).
        symbols: Ordered list of input symbol names from
            :func:`extract_expression_symbols`.

    Returns:
        None.  Side effect: file written, UTF-8 encoded with trailing
        newline.

    Raises:
        OSError: Propagated from :meth:`Path.write_text` when the parent
            directory is missing or the disk is full.

    Called by:
        * :func:`run_veclang_expression` (this file).

    Calls:
        * :meth:`Path.write_text`.
    """
    names_line = " ".join(symbols)
    # Every input is a ciphertext (type indicator ``1``) -- there is no
    # plaintext input flow exposed in this runner today.
    types_line = " ".join("1" for _ in symbols)
    path.write_text(f"{names_line}\n{types_line}\n", encoding="utf-8")


def _write_seed_io_file(
    io_file: Path,
    symbols: List[str],
    input_slot_count: int,
    default_input_value: int,
    input_values: Optional[Dict[str, Any]] = None,
) -> None:
    """Write ``fhe_io_example.txt`` for the HE runtime.

    Format (one entry per line):
        line 1: ``<slot_count> <num_inputs> 1``
        per symbol: ``<name> 1 0 <slot0> <slot1> ... <slotN-1>``
        last:    ``output 1 <0> <0> ... <0>`` (zero placeholder slots)

    The leading ``1`` per symbol marks "is_input"; the second ``0`` is a
    flag column. ``1`` after ``output`` marks "is_output".  Output slot
    values are zero-initialised because the HE binary fills them.

    Args:
        io_file: Absolute path to write to (typically
            ``run_root/bench/fhe_io_example.txt``).
        symbols: Ordered list of input symbol names; same order as in
            ``inputs.txt`` so slots line up.
        input_slot_count: Number of plaintext slots per ciphertext.
            Caller is expected to have clamped this to ``>= 1``.
        default_input_value: Used for any symbol absent from
            ``input_values``.  Broadcast across all slots.
        input_values: Optional ``{symbol: int | sequence_of_int}`` map.
            Integer values broadcast to all slots; sequences must have
            length exactly ``input_slot_count``.

    Returns:
        None.  Side effect: file written.

    Raises:
        ValueError: When an ``input_values`` sequence has the wrong length.
        OSError: From :meth:`Path.write_text`.

    Called by:
        * :func:`run_veclang_expression` (this file).

    Calls:
        * :meth:`Path.write_text`.
    """
    input_values = input_values or {}
    # Header row: "<slots> <num_inputs> <num_outputs=1>".
    lines = [f"{input_slot_count} {len(symbols)} 1"]

    for symbol in symbols:
        value = input_values.get(symbol, default_input_value)
        # Two supported override shapes:
        #   * scalar int -> broadcast to every slot.
        #   * sequence  -> length must match input_slot_count exactly.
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
        # Per-input row: "<name> <is_input=1> <flag=0> <slot0> ...".
        lines.append(f"{symbol} 1 0 {joined}")

    # Output placeholder row: same width as inputs, zero-initialised.
    output_values = " ".join("0" for _ in range(input_slot_count))
    lines.append(f"output 1 {output_values}")
    io_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _copy_he_template_files(workspace_root: Path, he_dir: Path) -> None:
    """Copy the HE C++ template files into the per-run ``he/`` directory.

    The CHEHAB HE template lives at
    ``<workspace_root>/benchmarks/veclang_runtime/he_template/`` and
    consists of four files: ``CMakeLists.txt`` (build script),
    ``main.cpp`` (drives the HE evaluation -- prints metrics),
    ``utils.cpp`` and ``utils.hpp`` (HE setup helpers).  These files are
    *static* across runs; the per-run dynamic content is the generated
    code that ``veclang_runtime`` writes alongside them.

    Args:
        workspace_root: Absolute path to the CHEHAB repo root.
        he_dir: Absolute path of the destination directory (typically
            ``run_root/bench/he/``).

    Returns:
        None.  Side effect: four files copied with metadata preserved
        (:func:`shutil.copy2`).

    Raises:
        FileNotFoundError: When any of the four template files is missing
            from ``template_dir``.  This is treated as a hard environment
            error (caller maps it to an ``error_stage='template_copy'``).

    Called by:
        * :func:`run_veclang_expression` (this file).

    Calls:
        * :func:`shutil.copy2`.
    """
    template_dir = workspace_root / "benchmarks" / "veclang_runtime" / "he_template"
    template_files = ("CMakeLists.txt", "main.cpp", "utils.cpp", "utils.hpp")

    # Pre-flight existence check so we report *all* missing files at once
    # rather than failing on whichever happens to be checked first.
    missing = [f for f in template_files if not (template_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing HE template files in {template_dir}: {', '.join(missing)}"
        )

    for filename in template_files:
        # ``copy2`` preserves mtime + permissions -- harmless here but keeps
        # any executable bits intact if the template ever gains a script.
        shutil.copy2(template_dir / filename, he_dir / filename)


def _run_command(
    command: List[str],
    cwd: Path,
    timeout_seconds: float,
) -> CommandResult:
    """Run a subprocess and return a structured :class:`CommandResult`.

    This is the single entry point through which *all* external commands
    (``veclang_runtime``, ``cmake`` configure/build, the HE ``main`` binary,
    every repeat) are executed.  It deliberately:

    * does **not** raise on non-zero exit -- the caller decides whether
      that maps to a pipeline failure or a tolerable warning;
    * captures both stdout and stderr in text mode;
    * enforces ``timeout_seconds`` via :class:`subprocess.TimeoutExpired`,
      reporting the timeout as ``exit_code = -1`` with ``timed_out=True``;
    * catches :class:`OSError` for the "binary not found / permission
      denied / malformed argv" cases, again returning ``exit_code = -1``.

    The parent process's environment is inherited unchanged -- no
    environment variables are explicitly set or unset here.

    Args:
        command: Argv list (first element is the executable).  Strings are
            passed through to :func:`subprocess.run` so absolute paths are
            recommended for in-tree binaries.
        cwd: Working directory for the child process.  Each pipeline stage
            relies on a specific cwd contract:
                * codegen   -> ``run_root/bench/``
                * cmake configure / build -> ``run_root/bench/he/``
                * HE main   -> ``run_root/bench/he/build/``
        timeout_seconds: Wall-clock cap; killed by Python on overrun.

    Returns:
        A :class:`CommandResult` that always populates every field.
        On timeout/OSError, ``stdout=""`` and ``stderr`` carries an
        explanatory synthetic message.

    Raises:
        None.  All expected failure modes are converted to
        :class:`CommandResult` instances.  Truly unexpected exceptions
        (``KeyboardInterrupt``, etc.) propagate normally.

    Called by:
        * :func:`run_veclang_expression` (codegen, cmake configure, cmake
          build, HE execution stages).
        * :func:`run_veclang_expression_repeated` (each repeat HE
          execution).

    Calls:
        * :func:`subprocess.run` with ``capture_output=True, text=True``.
        * :func:`time.monotonic` for duration measurement.
    """
    # Local import keeps the module top-level free of ``time`` while still
    # making the duration timing precise.
    import time
    start = time.monotonic()
    timed_out = False

    try:
        # capture_output=True merges stdout/stderr capture; text=True
        # decodes using the locale encoding so the output is ready for
        # regex scanning by parse_he_metrics().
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
        # The child has been killed by Python; we synthesise a friendly
        # stderr message and flag the result so callers can distinguish
        # timeouts from genuine non-zero exits.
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
        # Covers "binary not found", permission errors, and similar
        # spawn-time failures.  Treated as a hard failure with exit_code
        # ``-1`` but distinct from a timeout (``timed_out=False``).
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

def run_veclang_expression(
    expression: str,
    config: VecLangRunnerConfig,
) -> RunResult:
    """Run a single VecLang expression end-to-end through CHEHAB.

    Pipeline:
        1. Strip / reject empty input (``error_stage='validation'``).
        2. Parse + infer vector width
           (``error_stage='validation'`` on failure).
        3. Create per-run scratch tree under
           ``<build_dir>/veclang_runs/<uuid>/``
           (``error_stage='setup'``).
        4. Write ``vectorized_code.txt``, ``inputs.txt``,
           ``bench/fhe_io_example.txt``.
        5. Copy HE template into ``bench/he/``
           (``error_stage='template_copy'``).
        6. Run the codegen binary (``error_stage='codegen'``).
        7. ``cmake -S . -B build`` (``error_stage='he_configure'``).
        8. ``cmake --build build`` (``error_stage='he_build'``).
        9. Run ``bench/he/build/main`` (``error_stage='he_execution'``).
        10. Parse metrics with :func:`parse_he_metrics` and return.

    The function **never raises** on pipeline failure -- it returns a
    :class:`RunResult` with ``success=False`` so the evaluator can apply
    penalty scoring uniformly.

    Args:
        expression: Raw VecLang s-expression text.  Trailing/leading
            whitespace is stripped; empty input is rejected.
        config: Runner configuration; see :class:`VecLangRunnerConfig`.

    Returns:
        A populated :class:`RunResult`.  Even on failure, ``run_root`` and
        as many ``CommandResult`` dicts as were produced before the
        failure are filled in for forensic logging.

    Raises:
        None.  Internally catches ``Exception`` (parse), ``OSError``
        (directory creation), ``FileNotFoundError`` (template copy).

    Called by:
        * :func:`run_veclang_expression_repeated` (this file) -- for the
          first full-pipeline run before repeats.
        * Indirectly via that wrapper from
          ``evaluate_veclang.py::evaluate_program`` /
          ``_compute_reference_runtime``.

    Calls:
        * :func:`fhe_evolve.veclang_tools.parser.parse_sexpr`,
          :func:`_infer_vector_width`,
          :func:`extract_expression_symbols`,
          :func:`_write_inputs_file`, :func:`_write_seed_io_file`,
          :func:`_copy_he_template_files`, :func:`_run_command`,
          :func:`parse_he_metrics`, :func:`uuid.uuid4`.
    """
    # Step 1: validate / strip.  An empty expression is a programming
    # mistake upstream (e.g. an empty LLM completion); short-circuit
    # immediately so we don't pollute the run_roots tree.
    expression_stripped = expression.strip()
    if not expression_stripped:
        return RunResult(success=False, error="Empty expression", error_stage="validation")

    # Step 2: parse + width inference.  ``parse_sexpr`` and
    # ``_infer_vector_width`` raise on malformed input; we catch *any*
    # exception so a buggy parser cannot crash the evaluator.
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
    # Each call gets a UUID-named scratch dir so concurrent evolve workers
    # cannot collide on the same paths.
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
        # parents=True so we create veclang_runs/ on first ever use;
        # exist_ok=True is defensive against UUID collisions (effectively
        # impossible) and re-entrant test setups.
        run_root.mkdir(parents=True, exist_ok=True)
        bench_dir.mkdir(parents=True, exist_ok=True)
        he_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.error("VecLang run setup failed | run_id=%s error=%s", run_id, exc)
        return RunResult(success=False, error=f"Directory creation failed: {exc}", error_stage="setup")

    # Keep the default execution context slot-first: scalar inputs unless the
    # caller explicitly provides packed-lane semantics.
    # Clamp to >=1 so we never write a zero-slot IO file (which the HE
    # template cannot consume).
    io_slot_count = max(1, config.input_slot_count)
    # Footer width: prefer caller's explicit setting (also clamped to >=1)
    # over the AST-derived inference.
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
    # Format expected by veclang_runtime: program text followed by a
    # whitespace footer "<width> <width> 1 0".  The first two width fields
    # describe input/output vector widths (kept identical here); ``1`` is
    # the number of outputs; the trailing ``0`` is a reserved flag.
    metadata_line = f"{footer_width} {footer_width} 1 0"
    (run_root / "vectorized_code.txt").write_text(
        f"{expression_stripped}\n{metadata_line}\n", encoding="utf-8",
    )

    # --- Write input files ---
    # ``extract_expression_symbols`` filters out reserved Vec/operator
    # tokens; the resulting order drives both inputs.txt and the IO file.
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
    # Pulls CMakeLists/main.cpp/utils.* into bench/he/.  A missing template
    # is a hard environment error mapped to ``error_stage='template_copy'``.
    try:
        _copy_he_template_files(config.workspace_root, he_dir)
    except FileNotFoundError as exc:
        return RunResult(success=False, error=str(exc), error_stage="template_copy")

    # --- Run veclang_runtime (code-generation) ---
    # Path is fixed by the CHEHAB build layout; if it isn't there, the
    # repository hasn't been built and we cannot proceed.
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
    # Codegen cwd MUST be ``bench/`` so the binary finds ``fhe_io_example.txt``
    # via the relative path it expects.  vectorized_code.txt is read via
    # ../vectorized_code.txt by the binary's hardcoded layout.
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
    # Out-of-source build inside ``bench/he/build``.  The ``CMakeLists.txt``
    # we copied here is wired to find SEAL / OpenFHE through the parent
    # CHEHAB build tree -- so ``cmake`` is run from the project's PATH and
    # inherits the parent process's environment unchanged.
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
    # Compiles main.cpp + utils.cpp + the codegen-emitted source into the
    # ``main`` HE binary.  Same cwd contract as configure -- ``bench/he/``.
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
    # The cmake build is expected to leave the executable at
    # ``bench/he/build/main``.  Even if cmake reports success, defensively
    # check the file exists -- broken templates can silently produce no
    # binary and we want a clear error message.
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
    # Execution cwd is ``bench/he/build/`` -- the HE binary opens IO files
    # via paths relative to this directory (the CMake template copies the
    # IO file into build/ during the configure step).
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
    # Some templates print metrics to stderr; merge both streams before
    # regex scanning so the parser doesn't depend on stream choice.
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


def run_veclang_expression_repeated(
    expression: str,
    config: VecLangRunnerConfig,
) -> RepeatedRunResult:
    """Run a VecLang expression once, then re-execute for variance reduction.

    Strategy:
        * Call :func:`run_veclang_expression` for the first iteration --
          this performs the full codegen + cmake configure + cmake build +
          execute pipeline.  Its metrics are captured as the first sample.
        * Re-invoke the resulting ``bench/he/build/main`` binary
          ``execution_runs - 1`` additional times in the same cwd.  Each
          repeat reuses the build output -- only the runtime is measured.
        * Per-run failures (non-zero exit) do not abort the loop -- a
          ``None`` slot is appended for both metrics and execution
          continues.
        * Means are taken over non-``None`` samples only.

    The HE binary is deterministic with respect to its plaintext inputs;
    repeating it averages out OS-level timing jitter (page faults, CPU
    frequency scaling, scheduler noise).

    Args:
        expression: Raw VecLang s-expression text.
        config: Runner configuration; ``config.execution_runs`` controls
            the repeat count (clamped to ``>= 2``).

    Returns:
        A :class:`RepeatedRunResult`.  ``success`` is determined by the
        first run; subsequent failures only show up as ``None`` slots in
        the per-run lists.

    Raises:
        None.  Mirrors the no-raise contract of
        :func:`run_veclang_expression`.

    Called by:
        * ``evaluate_veclang.py::_compute_reference_runtime`` (line 264).
        * ``evaluate_veclang.py::evaluate_program`` (line 436).

    Calls:
        * :func:`run_veclang_expression` for the first iteration.
        * :func:`_run_command` for each repeat.
        * :func:`parse_he_metrics` for each repeat's output.
    """
    # The repeated mode is meaningless with <2 runs; clamp upward and log
    # both the requested and effective values for traceability.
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
    # Any failure here is fatal for the whole repeated mode -- if we can't
    # build the binary, we can't replay it.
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
    # Index 0 of the per-run lists is always the first (full pipeline) run.
    exec_times: List[Optional[float]] = [first.execution_time_ms]
    noise_budgets: List[Optional[int]] = [first.remaining_noise_budget]

    # --- Repeated executions (re-run the HE binary only) ---
    # Reconstruct the HE binary path from the first run's run_root; we
    # cannot trust the binary still exists if the user is concurrently
    # cleaning up, so check defensively.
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

    # We already executed once above; perform (execution_runs - 1) more
    # passes.  ``i + 2`` in the log is 1-based pass number including the
    # first run, so the user sees pass=2/N, 3/N, ...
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
            # Non-zero exit on a repeat -- record None slots and keep
            # going; one bad sample shouldn't doom the whole average.
            logger.warning(
                "Repeated HE run %d/%d failed (exit %d)",
                i + 2, execution_runs, he_run.exit_code,
            )
            exec_times.append(None)
            noise_budgets.append(None)
            continue

        # Successful repeat: scan combined stdout/stderr for metrics.
        metrics = parse_he_metrics(f"{he_run.stdout}\n{he_run.stderr}")
        exec_times.append(metrics.get("execution_time_ms"))
        noise_budgets.append(metrics.get("remaining_noise_budget"))

    # --- Compute means (ignoring None values) ---
    # ``None`` samples (failed runs / unparseable output) are dropped from
    # the denominator; if every sample is None the mean stays None.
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
    """Recursively delete a per-run scratch directory.

    Used by the evaluator after it has consumed metrics from a
    :class:`RunResult` / :class:`RepeatedRunResult` to keep the
    ``veclang_runs/`` tree from growing without bound.

    Args:
        run_root: ``str`` or :class:`pathlib.Path` to the run directory
            (typically ``RunResult.run_root`` /
            ``RepeatedRunResult.run_root``).  Non-existent paths are a
            no-op.

    Returns:
        None.  Side effect: directory tree removed.

    Raises:
        None.  ``ignore_errors=True`` swallows file-in-use / permission
        problems silently.

    Called by:
        * ``evaluate_veclang.py`` lines 283, 444, 469, 484 -- always after
          ``run_root`` has been logged into the evolve trace.

    Calls:
        * :func:`shutil.rmtree`.
    """
    path = Path(run_root)
    if path.exists():
        # ignore_errors=True: a stuck file (e.g. on Windows where another
        # process is still touching it) shouldn't fail evaluation.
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
