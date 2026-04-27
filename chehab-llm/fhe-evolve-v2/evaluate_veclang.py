"""Veclang FHE Expression Evaluator for FHE-Evolve.

This is the evaluation script loaded by FHE-Evolve's Evaluator.
It must expose an ``evaluate(program_path) -> dict`` function.

Where it fits in the algorithm:
    The "fitness function" of the evolutionary loop. After the LLM
    proposes a child VecLang expression, the controller writes it to a
    temp ``.vec`` file and calls :func:`evaluate(program_path)` here.
    The dict returned drives MAP-Elites cell admission, the Pareto
    front per cell, and the global MOQD score; it also feeds the
    reflection / fitness-feedback prompt slots. Every failure mode
    returns a valid dict (no exceptions cross this boundary), so a
    misbehaving LLM cannot crash the loop.

Pipeline executed per program (phases):
    1. ``_load_reference``      — cache reference expr/metrics/polys.
    2. Read & strip candidate text.
    3. Parse via ``parse_sexpr``.
    4. Compute proxy metrics (``compute_metrics`` /
       ``weighted_proxy_cost``).
    5. Type-check via ``validate_chehab``.
    6. Equivalence: symbolic polynomial first, fallback to random tests.
    7. Compiler / HE runtime via ``run_veclang_expression_repeated``.
    8. Noise-budget gate.
    9. Compute robust runtime stats (trimmed-mean + CV).
    10. Emit objectives + diagnostic metrics.

Scoring philosophy (Pareto-MOQD):
  - **No exceptions** -- every failure path returns a valid dict with
    ``correctness = 0.0`` and an ``error_category`` from
    {parse, type, compiler, noise, semantic}.
  - **Multi-objective**: the evaluator emits two minimised objectives,
    ``raw_mul_depth`` and ``raw_weighted_cost``. Selection / archive
    membership is Pareto-based across these objectives plus the
    behavioural descriptors ``vectorization_ratio`` / ``rotation_share``.
    The evaluator does NOT collapse them into a scalar score — that's the
    archive's job.
  - Diagnostic metrics (``raw_rotation_count``, ``raw_total_ops``,
    ``execution_time_ms``, ``runtime_cv``, ``operation_counts``) are
    emitted for prompt context and post-hoc analysis but do not feed
    archive admission.

  - Syntax, type, equivalence, and compiler checks act as **gates**.
    Failures are recorded as diagnostic signals (``error_category``,
    ``error``) only -- they do not contribute to scoring.

Compiler metrics (from CHEHAB via VecLang runner):
  - ``execution_time_ms``       : mean HE execution time over repeated runs.
  - ``remaining_noise_budget``  : mean remaining noise budget.
  Remaining noise budget is kept as diagnostic/gating logic.

The reference expression is loaded from the environment variable
``REFERENCE_EXPRESSION_PATH`` (defaults to ``reference.vec`` next to this file).

Environment variables:
  REFERENCE_EXPRESSION_PATH   -- path to the reference .vec file
  CHEHAB_WORKSPACE_ROOT       -- root of the CHEHAB repository (for the runner)
  CHEHAB_BUILD_DIR            -- pre-built build directory (optional)
  VECLANG_VECTOR_WIDTH        -- optional explicit vector width; when unset,
                                 infer it from the expression
  VECLANG_INPUT_SLOT_COUNT    -- number of slots (default 1)
  VECLANG_EXECUTION_RUNS      -- repeated execution count (default 3)
  VECLANG_TIMEOUT_SECONDS     -- per-subprocess timeout (default 180)
  VECLANG_SKIP_COMPILER       -- set to "1" to skip compiler execution (fast mode)

Talks to:
    - ``fhe_evolve.veclang_tools.parser`` / ``.semantics`` / ``.metrics``
      / ``.normal_form`` / ``.veclang_runner`` / ``.ast``: the entire
      VecLang verification toolbox.
    - The CHEHAB compiler / HE runtime, indirectly through the
      ``veclang_runner`` subprocess driver.

Called by:
    - ``fhe_evolve.evaluator.Evaluator``: imports this script as the
      configured ``evaluation_file`` and invokes ``evaluate(...)``.
    - ``fhe_evolve.database`` (indirectly through the controller).
    - The standalone ``__main__`` block at the bottom for ad-hoc
      command-line use.
"""

from __future__ import annotations

import logging
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Make the veclang_tools package importable
#
# This script may be invoked either (a) from inside the fhe-evolve venv
# where ``fhe_evolve`` is installed normally, or (b) directly from the
# repo (e.g. by a worker subprocess that ``importlib.import_module``s
# this file by path). Inserting ``fhe_evolve/`` onto ``sys.path`` lets
# the ``from veclang_tools.X import ...`` lines below resolve in both
# cases without requiring a package install.
# ---------------------------------------------------------------------------

_THIS_DIR = Path(__file__).resolve().parent
_VECLANG_TOOLS_PARENT = _THIS_DIR / "fhe_evolve"
if str(_VECLANG_TOOLS_PARENT) not in sys.path:
    sys.path.insert(0, str(_VECLANG_TOOLS_PARENT))

from veclang_tools.parser import parse_sexpr, ParseError
from veclang_tools.metrics import (
    compute_metrics, weighted_proxy_cost, Metrics,
    vectorization_ratio, rotation_share,
)
from veclang_tools.semantics import (
    validate_chehab,
    ValidationError,
    collect_variables,
    evaluate_expr,
    generate_random_assignments,
)
from veclang_tools.normal_form import (
    encode_polynomial_expr,
    poly_is_equal,
    SymbolicLimits,
    SymbolicError,
    SymbolicComplexityError,
)
from veclang_tools.ast import Expr, to_sexpr
from veclang_tools.veclang_runner import (
    VecLangRunnerConfig,
    run_veclang_expression_repeated,
    cleanup_run,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Failure categories
#
# Each failure mode is recorded as a diagnostic signal under
# ``error_category``. Categories are stored as metadata only -- they do not
# contribute to scoring or fitness computation.
# ---------------------------------------------------------------------------
ERROR_CATEGORY_PARSE = "parse"
ERROR_CATEGORY_TYPE = "type"
ERROR_CATEGORY_SEMANTIC = "semantic"
ERROR_CATEGORY_COMPILER = "compiler"
ERROR_CATEGORY_NOISE = "noise"

# ---------------------------------------------------------------------------
# Environment-based config
# ---------------------------------------------------------------------------
SKIP_COMPILER = os.environ.get("VECLANG_SKIP_COMPILER", "0") == "1"

# Surface the mode at module load so log files always carry the answer.
# When SKIP_COMPILER is on, ``execution_time_ms`` / ``remaining_noise_budget``
# are absent from the success result and the ``time_score`` term in
# parent selection collapses to 1.0 (i.e. time drops out of the ranking).
logger.info(
    "VecLang evaluator mode | SKIP_COMPILER=%s (time metrics %s)",
    SKIP_COMPILER,
    "DISABLED — set VECLANG_SKIP_COMPILER=0 to re-enable" if SKIP_COMPILER else "enabled",
)

# ---------------------------------------------------------------------------
# Reference expression (loaded once)
#
# The reference is the "ground truth" the candidate must be semantically
# equivalent to. We parse / validate / encode it ONCE per process and
# cache everything needed downstream (AST, metrics, polynomial form,
# weighted cost baseline). All five caches share the same lazy-load
# guard via ``_REFERENCE_EXPR is not None``.
# ---------------------------------------------------------------------------
_REFERENCE_EXPR: Optional[Expr] = None
_REFERENCE_METRICS: Optional[Metrics] = None
_REFERENCE_POLYS = None
_REFERENCE_WCOST: Optional[float] = None
_REFERENCE_TIME_MS: Optional[float] = None
_REFERENCE_TIME_LOADED: bool = False


def _load_reference() -> Tuple[Expr, Metrics, list, float]:
    """Load and cache the reference expression.

    Reads the reference VecLang expression from
    ``REFERENCE_EXPRESSION_PATH`` (or ``reference.vec`` next to this
    script), parses it, type-checks it, and computes the static metrics
    plus polynomial encoding used for symbolic equivalence checks.
    Idempotent — subsequent calls hit the in-process cache.

    Returns:
        Tuple ``(reference_expr, reference_metrics, reference_polys,
        reference_weighted_cost)`` — all four cached on first call.

    Raises:
        ParseError: If the reference file is not valid VecLang.
        ValidationError: If the reference fails type-checking.
        SymbolicError / SymbolicComplexityError: If polynomial encoding
        of the reference exceeds the configured limits (very rare —
        suggests the reference itself is too complex).

    Called by:
        - :func:`evaluate` (every call, but cached after the first).
        - :func:`_load_reference_time_ms` (re-uses the parsed AST).

    Calls:
        - ``parse_sexpr``, ``validate_chehab``, ``compute_metrics``,
          ``encode_polynomial_expr``, ``weighted_proxy_cost``.
    """
    global _REFERENCE_EXPR, _REFERENCE_METRICS, _REFERENCE_POLYS, _REFERENCE_WCOST
    # Short-circuit on second and subsequent calls — the cache lives for
    # the lifetime of the process.
    if _REFERENCE_EXPR is not None:
        return _REFERENCE_EXPR, _REFERENCE_METRICS, _REFERENCE_POLYS, _REFERENCE_WCOST

    # Resolve reference file path: env var override -> default sibling
    # ``reference.vec``. ``Path.read_text`` followed by ``strip`` removes
    # trailing newlines that would otherwise confuse the s-expr parser.
    ref_path = os.environ.get(
        "REFERENCE_EXPRESSION_PATH",
        str(_THIS_DIR / "reference.vec"),
    )
    ref_text = Path(ref_path).read_text().strip()
    _REFERENCE_EXPR = parse_sexpr(ref_text)
    validate_chehab(_REFERENCE_EXPR)
    _REFERENCE_METRICS = compute_metrics(_REFERENCE_EXPR)
    # Polynomial encoding is the canonical normal form used for symbolic
    # equivalence. Limits guard against polynomial blowup on pathological
    # inputs (these caps are intentionally generous).
    _REFERENCE_POLYS = encode_polynomial_expr(
        _REFERENCE_EXPR,
        SymbolicLimits(max_terms_per_poly=100_000, max_total_terms=1_000_000),
    )
    _REFERENCE_WCOST = weighted_proxy_cost(_REFERENCE_EXPR)
    return _REFERENCE_EXPR, _REFERENCE_METRICS, _REFERENCE_POLYS, _REFERENCE_WCOST


# ---------------------------------------------------------------------------
# Equivalence checking
#
# Two strategies, run in order:
#   - Symbolic: encode both expressions to a canonical polynomial form
#     and compare term-by-term. Sound and complete for the polynomial
#     subset of VecLang, but can blow up on heavily nested rotations or
#     extremely long sums.
#   - Random testing: evaluate both expressions on shared random env
#     assignments. Cheap, but probabilistic — used only as a fallback
#     when the symbolic encoder gives up.
# ---------------------------------------------------------------------------
NUM_RANDOM_TESTS = 20  # Number of random env assignments to try.
RANDOM_SEED_BASE = 42  # Base seed; per-test seeds are RANDOM_SEED_BASE + i.


def _check_equivalence_random(candidate: Expr, reference: Expr) -> bool:
    """Quick random-testing equivalence check.

    Generates :data:`NUM_RANDOM_TESTS` deterministic random assignments
    for the reference's free variables, fills any candidate-only free
    variables with a stable per-variable value, evaluates both
    expressions, and returns ``False`` on the first mismatch (or any
    evaluation exception).

    Args:
        candidate: Candidate VecLang AST.
        reference: Reference (ground-truth) VecLang AST.

    Returns:
        ``True`` if all :data:`NUM_RANDOM_TESTS` runs agree, ``False``
        otherwise.

    Called by:
        - :func:`evaluate` (Phase 4, only after the symbolic check
          declined).

    Calls:
        - ``collect_variables``, ``generate_random_assignments``,
          ``evaluate_expr``.
    """
    # Variable sets used to detect candidate-only free variables that
    # the reference does not bind — those need a stable fill-in value.
    ref_vars = collect_variables(reference)
    cand_vars = collect_variables(candidate)

    for i in range(NUM_RANDOM_TESTS):
        # Per-iteration env: deterministic for the reference's vars
        # (so two equivalent candidates always see the same env) ...
        env = generate_random_assignments(
            reference, min_val=-50, max_val=50, seed=RANDOM_SEED_BASE + i,
        )
        # ... and a stable, in-range value for every candidate-only var.
        # The hash-based formula keeps the value reproducible across
        # processes (Python's ``hash()`` is per-process for strings, but
        # the variable names here come from the parser so are bounded to
        # plain ASCII ints in our usage).
        for v in sorted(cand_vars - ref_vars):
            env[v] = (RANDOM_SEED_BASE + i + hash(v)) % 101 - 50
        # Evaluation can throw on division-by-zero, undefined ops, etc.
        # Treat ANY exception as a definitive non-equivalence — we have
        # no useful lattice to merge across error states.
        try:
            ref_val = evaluate_expr(reference, env)
            cand_val = evaluate_expr(candidate, env)
        except Exception:
            return False
        if ref_val != cand_val:
            return False
    return True


def _check_equivalence_symbolic(candidate: Expr, reference_polys: list) -> bool:
    """Symbolic polynomial-normalization equivalence check.

    Encodes ``candidate`` into the same polynomial normal form used for
    the reference, then compares the two coefficient lists element-wise.
    Returns ``False`` on length mismatch, any per-element inequality, or
    if the encoder bails (the candidate is structurally too complex).

    Args:
        candidate: Candidate VecLang AST.
        reference_polys: Pre-computed polynomial encoding of the
            reference (from :func:`_load_reference`).

    Returns:
        ``True`` only if the polynomial forms are identical.

    Called by:
        - :func:`evaluate` (Phase 4, before the random fallback).

    Calls:
        - ``encode_polynomial_expr``, ``poly_is_equal``.
    """
    try:
        # Same limits as the reference encoding so the comparison stays
        # apples-to-apples. Exceeding them = "we don't know" — punt to
        # the random checker.
        limits = SymbolicLimits(max_terms_per_poly=100_000, max_total_terms=1_000_000)
        cand_polys = encode_polynomial_expr(candidate, limits)
        if len(cand_polys) != len(reference_polys):
            return False
        return all(poly_is_equal(cp, rp) for cp, rp in zip(cand_polys, reference_polys))
    except (SymbolicError, SymbolicComplexityError):
        # Encoder gave up — caller will try the random fallback.
        return False


# ---------------------------------------------------------------------------
# Pareto-MOQD objectives
#
# Two minimised objectives are emitted directly; the archive (Pareto front
# per cell + global MOQD score) handles ranking. No scalar fitness here.
#
#   raw_weighted_cost: full FHE cost model — ct×ct mul=200, rotation=150,
#       mul-by-const=15, add=1. Captures rotations, total ops, and op mix.
#   raw_mul_depth: multiplication chain depth — sets FHE parameter sizes.
#       Two equal-cost expressions with different depths are NOT
#       Pareto-equivalent: the shallower one is strictly preferred.
#
# Behaviour descriptors (``vectorization_ratio``, ``rotation_share``)
# define MAP-Elites cells; ``execution_time_ms`` and friends are
# diagnostic only.
# ---------------------------------------------------------------------------
# Robust runtime statistics (inlined; previously delegated to fhe_evolve.scoring).
# Aggregation contract: n>=5 → 20%-trimmed mean; n<5 → median; n==0 → (None, None).
# CV is std/mean over the valid samples (population std). Mean ≈ 0 → cv = +inf.
import math as _math


def _compute_robust_time_stats(
    per_run_execution_time_ms: Optional[List[Optional[float]]],
    fallback_mean_execution_time_ms: Optional[float],
) -> Tuple[Optional[float], Optional[float]]:
    """Return ``(robust_execution_time_ms, runtime_cv)``.

    Aggregates a list of per-run execution times into a single
    "representative" estimate plus a coefficient-of-variation indicator.
    The aggregation contract (kept identical to the previous
    ``fhe_evolve.scoring`` helper):

    * ``n >= 5``  → 20 % trimmed mean (drop the top and bottom 20 %).
    * ``n < 5``   → median of the surviving samples.
    * ``n == 0``  → ``(None, None)`` — no usable data.
    * CV is the population standard deviation divided by the mean over
      the *valid* samples; with mean ≈ 0 we return ``+inf`` (rather than
      raising) so downstream filters can compare normally.

    Args:
        per_run_execution_time_ms: Optional list of per-run times in
            milliseconds (each entry may be ``None`` for a failed run).
        fallback_mean_execution_time_ms: Single mean time used as a
            singleton sample when no per-run list is available.

    Returns:
        ``(robust_time_ms, runtime_cv)`` — both ``None`` if no valid
        samples were supplied.

    Called by:
        - :func:`evaluate` (final stats step).
        - :func:`_load_reference_time_ms`.

    Internal helper.
    """
    # Phase 1: filter the per-run list to finite, non-negative floats.
    # ``None`` entries (a run that failed) and any non-numeric values
    # are silently dropped.
    valid: List[float] = []
    for t in per_run_execution_time_ms or []:
        if t is None:
            continue
        try:
            tf = float(t)
        except (TypeError, ValueError):
            continue
        if _math.isfinite(tf) and tf >= 0:
            valid.append(tf)

    # Phase 2: fallback singleton — when per-run data is absent but the
    # caller has a precomputed mean, treat that as a single observation.
    if not valid and fallback_mean_execution_time_ms is not None:
        try:
            fm = float(fallback_mean_execution_time_ms)
            if _math.isfinite(fm) and fm >= 0:
                valid = [fm]
        except (TypeError, ValueError):
            pass

    if not valid:
        return None, None

    # Robust central tendency: sort once so trimmed-mean and median
    # share the work. ``trim = max(1, 20%)`` ensures we always drop at
    # least one sample at each end when the trimmed-mean branch fires.
    valid.sort()
    n = len(valid)
    if n >= 5:
        trim = max(1, int(0.2 * n))
        core = valid[trim : n - trim]
        # ``core`` is empty only on edge cases where 2*trim >= n; fall
        # back to median in that case.
        robust_time = sum(core) / len(core) if core else valid[n // 2]
    else:
        # Small-sample fallback: use the median (no trimming).
        robust_time = valid[n // 2]

    # Coefficient of variation. With <2 samples there is no spread, so
    # report 0 to avoid a meaningless +inf. With mean ≈ 0 (e.g. trivial
    # constant expressions) we deliberately return +inf so the caller
    # can spot the degeneracy without a NaN.
    mean_time = sum(valid) / n
    if n < 2:
        cv: float = 0.0
    elif mean_time <= 1e-12:
        cv = float("inf")
    else:
        # Population variance (1/n, not 1/(n-1)) — we are summarising
        # the observed runs, not estimating a distribution.
        variance = sum((x - mean_time) ** 2 for x in valid) / n
        cv = _math.sqrt(variance) / mean_time

    return robust_time, cv


def _load_reference_time_ms(
    runner_config: VecLangRunnerConfig,
    reference_expr: Expr,
) -> Optional[float]:
    """Compute and cache the reference runtime baseline (robust estimate).

    Runs the reference expression through the same VecLang runner as
    candidates so the reference time is comparable apples-to-apples.
    Result is cached for the lifetime of the process; ``None`` is
    cached on failure to avoid repeatedly retrying a broken runner.

    Args:
        runner_config: Runner configuration produced by
            :func:`_get_runner_config`.
        reference_expr: Parsed reference VecLang AST.

    Returns:
        Robust mean execution time of the reference (in ms), or
        ``None`` if the reference itself failed to compile / run.

    Called by:
        - :func:`evaluate` (after a successful candidate run, to
          surface ``reference_execution_time_ms`` as a diagnostic).

    Calls:
        - ``run_veclang_expression_repeated``,
          :func:`_compute_robust_time_stats`, ``cleanup_run``.
    """
    global _REFERENCE_TIME_MS, _REFERENCE_TIME_LOADED
    # The "loaded" flag separates "haven't tried" from "tried and got
    # ``None``" — we never retry once we've asked.
    if _REFERENCE_TIME_LOADED:
        return _REFERENCE_TIME_MS
    _REFERENCE_TIME_LOADED = True

    # Re-serialise the cached AST rather than re-reading the file: keeps
    # the reference text canonical and aligned with what the parser saw.
    reference_code = to_sexpr(reference_expr)
    run_result = run_veclang_expression_repeated(reference_code, runner_config)
    try:
        if not run_result.success:
            # Don't raise — this is best-effort diagnostic data. Log so
            # the operator can fix a broken reference, then move on.
            logger.warning(
                "Failed to evaluate reference runtime baseline: %s (stage: %s)",
                run_result.error,
                run_result.error_stage,
            )
            _REFERENCE_TIME_MS = None
            return None

        ref_time_ms, _ = _compute_robust_time_stats(
            run_result.per_run_execution_time_ms,
            run_result.mean_execution_time_ms,
        )
        _REFERENCE_TIME_MS = ref_time_ms
        return _REFERENCE_TIME_MS
    finally:
        # Always purge the runner's scratch directory — the reference
        # run is one-shot and we never need the artefacts again.
        if run_result.run_root:
            cleanup_run(run_result.run_root)


# ---------------------------------------------------------------------------
# Runner config (lazy-loaded)
# ---------------------------------------------------------------------------
_RUNNER_CONFIG: Optional[VecLangRunnerConfig] = None


def _read_optional_positive_int_env(name: str) -> Optional[int]:
    """Read an optional positive-integer environment variable.

    Args:
        name: Environment variable name to look up.

    Returns:
        Parsed integer (clamped to >= 1) when the variable is set and
        non-empty; ``None`` when unset or whitespace-only.

    Raises:
        ValueError: If the variable is set to a non-integer string.

    Called by:
        - :func:`_get_runner_config` (for ``VECLANG_VECTOR_WIDTH``).

    Internal helper.
    """
    raw = os.environ.get(name)
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    value = int(stripped)
    # Clamp to >= 1 to keep callers from having to special-case zero.
    return max(1, value)


def _read_positive_int_env(name: str, default: int) -> int:
    """Read a positive-integer environment variable with a default.

    Args:
        name: Environment variable name.
        default: Value returned if the variable is unset or empty.

    Returns:
        Parsed integer (>= 1) on a non-empty value, ``default``
        otherwise.

    Raises:
        ValueError: If the variable is set to a non-integer string.

    Called by:
        - :func:`_get_runner_config` (for ``VECLANG_INPUT_SLOT_COUNT``).

    Internal helper.
    """
    raw = os.environ.get(name)
    if raw is None:
        return default
    stripped = raw.strip()
    if not stripped:
        return default
    value = int(stripped)
    return max(1, value)


def _get_runner_config() -> VecLangRunnerConfig:
    """Create or return cached VecLangRunnerConfig from environment.

    Builds the :class:`VecLangRunnerConfig` from environment variables
    on first call (workspace root, build dir, vector width, slot count,
    timeouts, repeat-run count) and caches it for the rest of the
    process. Vector width defaults to "infer from expression" when
    ``VECLANG_VECTOR_WIDTH`` is unset.

    Returns:
        Cached :class:`VecLangRunnerConfig`.

    Called by:
        - :func:`evaluate` (Phase 5).

    Calls:
        - :func:`_read_optional_positive_int_env`,
          :func:`_read_positive_int_env`.
    """
    global _RUNNER_CONFIG
    if _RUNNER_CONFIG is not None:
        return _RUNNER_CONFIG

    # ``CHEHAB_WORKSPACE_ROOT`` defaults to the repo root (the parent of
    # this script). Most users override this in their config to point
    # at a CHEHAB checkout outside the FHE-Evolve tree.
    workspace_root = os.environ.get(
        "CHEHAB_WORKSPACE_ROOT",
        str(Path(__file__).resolve().parent.parent),  # repo root
    )
    build_dir = os.environ.get("CHEHAB_BUILD_DIR")
    _RUNNER_CONFIG = VecLangRunnerConfig(
        workspace_root=Path(workspace_root),
        build_dir=Path(build_dir) if build_dir else None,
        # ``vector_width=None`` triggers per-expression inference inside
        # the runner — see ``veclang_runner.py``.
        vector_width=_read_optional_positive_int_env("VECLANG_VECTOR_WIDTH"),
        input_slot_count=_read_positive_int_env("VECLANG_INPUT_SLOT_COUNT", 1),
        default_input_value=1,
        timeout_seconds=float(os.environ.get("VECLANG_TIMEOUT_SECONDS", "180")),
        execution_runs=int(os.environ.get("VECLANG_EXECUTION_RUNS", "3")),
        cleanup=True,
    )
    return _RUNNER_CONFIG


# ---------------------------------------------------------------------------
# Main evaluate() function -- called by FHE-Evolve
# ---------------------------------------------------------------------------

def evaluate(program_path: str) -> Dict[str, Any]:
    """Evaluate a VecLang expression file.

    The fitness function the evolutionary controller calls for every
    candidate child program. Walks the candidate through six phases
    (read, parse, proxy metrics, type-check, semantic equivalence,
    compiler/HE runtime) and emits a metrics dict the database / archive
    consume. Never raises — every failure returns a valid dict via
    :func:`_failure_result` carrying ``correctness = 0.0`` plus an
    ``error_category`` diagnostic.

    Emits the Pareto-MOQD objectives and behaviour descriptors:

    * ``raw_mul_depth``         -- minimised objective.
    * ``raw_weighted_cost``     -- minimised objective.
    * ``vectorization_ratio`` / ``rotation_share`` -- behaviour descriptors.

    Diagnostic metrics (``raw_rotation_count``, ``raw_total_ops``,
    ``execution_time_ms``, ``runtime_cv``, ``operation_counts``, etc.) are
    emitted for prompt context and post-hoc analysis. No scalar score is
    returned — the archive derives quality from objectives directly.

    Failures return ``correctness = 0.0`` and an ``error_category``
    diagnostic signal.

    Args:
        program_path: Filesystem path to the candidate ``.vec`` file as
            written by the controller.

    Returns:
        Dict with objectives, descriptors, and diagnostic keys. On
        success: includes ``correctness=1.0``, the four ``raw_*``
        metrics, MAP-Elites descriptors, and (unless ``SKIP_COMPILER``)
        compiler/runtime fields. On failure: ``correctness=0.0`` plus
        whatever subset of metrics could be measured before the failure
        gate fired.

    Called by:
        - ``fhe_evolve.evaluator.Evaluator`` (loads this module via
          ``importlib`` and calls ``evaluate``).
        - The standalone ``__main__`` block.

    Calls:
        - :func:`_load_reference`, :func:`_check_equivalence_symbolic`,
          :func:`_check_equivalence_random`, :func:`_get_runner_config`,
          :func:`_compute_robust_time_stats`,
          :func:`_load_reference_time_ms`, :func:`_failure_result`.
    """
    # Reference data (parsed AST + polynomial form). Cached per process.
    ref_expr, _ref_metrics, ref_polys, _ = _load_reference()

    # --- Read candidate ---
    # File-system errors here are categorised as parse failures so the
    # downstream prompt-feedback machinery treats them like syntax errors.
    try:
        candidate_text = Path(program_path).read_text().strip()
    except Exception as e:
        return _failure_result(ERROR_CATEGORY_PARSE, f"file read error: {e}")

    # Empty file = degenerate parse error. Cheaper to short-circuit than
    # walk the s-expr parser.
    if not candidate_text:
        return _failure_result(ERROR_CATEGORY_PARSE, "empty expression")

    # --- Phase 1: Parse ---
    try:
        candidate_expr = parse_sexpr(candidate_text)
    except ParseError as e:
        return _failure_result(ERROR_CATEGORY_PARSE, f"parse error: {e}")

    # --- Phase 2: Compute proxy metrics (best-effort, before type-check) ---
    # Done eagerly so we can attach partial metrics to type/semantic
    # failures below — the controller uses them to score "near-miss"
    # programs in reflection prompts.
    try:
        cand_metrics = compute_metrics(candidate_expr)
        cand_wcost = weighted_proxy_cost(candidate_expr)
    except Exception:
        # Defensive: any metric-computation crash leaves both values as
        # ``None`` and we proceed to the type-check anyway.
        cand_metrics = None
        cand_wcost = None

    # --- Phase 3: Type-check ---
    # ``validate_chehab`` rejects expressions that mix ciphertext /
    # plaintext / scalar operands incorrectly. Failures attach whatever
    # proxy metrics we managed to compute so reflection still has signal.
    try:
        validate_chehab(candidate_expr)
    except ValidationError as e:
        return _failure_result(
            ERROR_CATEGORY_TYPE, f"type error: {e}",
            raw_weighted_cost=float(cand_wcost) if cand_wcost is not None else None,
            raw_mul_depth=float(cand_metrics.multiplicative_depth) if cand_metrics else None,
            raw_rotation_count=float(cand_metrics.rotation_count) if cand_metrics else None,
            raw_total_ops=float(cand_metrics.total_operations) if cand_metrics else None,
            raw_expression_depth=float(cand_metrics.expression_depth) if cand_metrics else None,
        )

    # --- Phase 4: Correctness ---
    # Try the cheap, sound-and-complete-on-polynomials symbolic check
    # first; only fall through to the probabilistic random tests if the
    # encoder bails out (which happens on heavily nested / very wide
    # expressions).
    correct = _check_equivalence_symbolic(candidate_expr, ref_polys)
    if not correct:
        correct = _check_equivalence_random(candidate_expr, ref_expr)

    if not correct:
        # Semantic mismatch — the candidate computes something different
        # from the reference. Attach proxy metrics so prompt-feedback
        # can still reason about the candidate's structural quality.
        return _failure_result(
            ERROR_CATEGORY_SEMANTIC,
            "semantic mismatch",
            raw_weighted_cost=cand_wcost,
            raw_mul_depth=float(cand_metrics.multiplicative_depth),
            raw_rotation_count=float(cand_metrics.rotation_count),
            raw_total_ops=float(cand_metrics.total_operations),
            raw_expression_depth=float(cand_metrics.expression_depth),
        )

    # --- Phase 5: Compiler execution ---
    # Two pre-declared optionals so the post-run code can populate them
    # conditionally without repeating the ``Optional[...]`` plumbing.
    execution_time_ms: Optional[float] = None
    remaining_noise_budget: Optional[int] = None

    # Fast-mode shortcut: when ``VECLANG_SKIP_COMPILER=1`` we skip the
    # CHEHAB compile + HE-runtime step (slow) and report only the
    # static metrics. Used heavily by smoke tests / CI that don't have
    # CHEHAB available.
    if SKIP_COMPILER:
        return {
            "correctness": 1.0,
            "compiler_evaluated": False,
            "raw_weighted_cost": float(cand_wcost),
            "raw_mul_depth": float(cand_metrics.multiplicative_depth),
            "raw_rotation_count": float(cand_metrics.rotation_count),
            "raw_total_ops": float(cand_metrics.total_operations),
            "raw_expression_depth": float(cand_metrics.expression_depth),
            # MOQD descriptors
            "vectorization_ratio": round(vectorization_ratio(candidate_expr), 6),
            "rotation_share": round(rotation_share(candidate_expr), 6),
        }

    # Real compiler path: build runner config (cached) and dispatch to
    # the VecLang runner. The runner spawns a subprocess that compiles
    # via CHEHAB and executes against the configured HE backend; it
    # returns aggregated stats plus the path to the per-run scratch dir.
    runner_config = _get_runner_config()
    run_result = run_veclang_expression_repeated(candidate_text, runner_config)

    if not run_result.success:
        # Compiler failure (parse / type / codegen / runtime). We report
        # the failing stage in the error string so reflection prompts
        # can suggest targeted fixes.
        logger.warning(
            "Compiler execution failed for %s: %s (stage: %s)",
            program_path, run_result.error, run_result.error_stage,
        )
        # Always tear down the scratch directory; failed runs leak less
        # interesting state than successful ones.
        if run_result.run_root:
            cleanup_run(run_result.run_root)
        return _failure_result(
            ERROR_CATEGORY_COMPILER,
            f"compiler failure ({run_result.error_stage}): {run_result.error}",
            raw_weighted_cost=cand_wcost,
            raw_mul_depth=float(cand_metrics.multiplicative_depth),
            raw_rotation_count=float(cand_metrics.rotation_count),
            raw_total_ops=float(cand_metrics.total_operations),
            raw_expression_depth=float(cand_metrics.expression_depth),
        )

    # Successful compile/run: extract the headline stats from the runner
    # result and compute robust runtime stats (trimmed mean + CV).
    execution_time_ms = run_result.mean_execution_time_ms
    remaining_noise_budget = (
        int(run_result.mean_remaining_noise_budget)
        if run_result.mean_remaining_noise_budget is not None
        else None
    )
    robust_execution_time_ms, runtime_cv = _compute_robust_time_stats(
        run_result.per_run_execution_time_ms,
        run_result.mean_execution_time_ms,
    )

    # Noise budget <= 0 means the expression exceeds available noise
    # — i.e. CHEHAB's automatic parameter selection ran out of headroom.
    # We still surface measured ``execution_time_ms`` because the run
    # technically completed; the noise gate is the failure reason.
    if remaining_noise_budget is not None and remaining_noise_budget <= 0:
        if run_result.run_root:
            cleanup_run(run_result.run_root)
        return _failure_result(
            ERROR_CATEGORY_NOISE,
            f"noise budget exceeded: remaining={remaining_noise_budget}",
            raw_weighted_cost=cand_wcost,
            raw_mul_depth=float(cand_metrics.multiplicative_depth),
            raw_rotation_count=float(cand_metrics.rotation_count),
            raw_total_ops=float(cand_metrics.total_operations),
            raw_expression_depth=float(cand_metrics.expression_depth),
            execution_time_ms=execution_time_ms,
            remaining_noise_budget=remaining_noise_budget,
        )

    # Clean up temp directory — successful run, artefacts are no longer
    # needed by the evaluator.
    if run_result.run_root:
        cleanup_run(run_result.run_root)

    # --- Phase 6: Emit objectives + diagnostic metrics ---
    # No scalar score is computed here: ``raw_mul_depth`` and
    # ``raw_weighted_cost`` are the Pareto-MOQD objectives, and the
    # archive/controller derive everything else from them.
    reference_time_ms = _load_reference_time_ms(runner_config, ref_expr)

    # Build the result dict. Order matters only for human readability
    # (evaluator output is sometimes pretty-printed in logs / archives).
    result: Dict[str, Any] = {
        "correctness": 1.0,
        "compiler_evaluated": True,
        "raw_weighted_cost": float(cand_wcost),
        "raw_mul_depth": float(cand_metrics.multiplicative_depth),
        "raw_rotation_count": float(cand_metrics.rotation_count),
        "raw_total_ops": float(cand_metrics.total_operations),
        "raw_expression_depth": float(cand_metrics.expression_depth),
        # MOQD descriptors
        "vectorization_ratio": round(vectorization_ratio(candidate_expr), 6),
        "rotation_share": round(rotation_share(candidate_expr), 6),
        # Per-operation breakdown for graph #72 (operation mix analysis)
        "operation_counts": dict(cand_metrics.operation_counts),
    }
    # Optional fields: only attach when the upstream runner actually
    # measured them — keeps the diagnostic store reflective of reality.
    if execution_time_ms is not None:
        result["execution_time_ms"] = execution_time_ms
    if robust_execution_time_ms is not None:
        result["robust_execution_time_ms"] = robust_execution_time_ms
    if runtime_cv is not None:
        result["runtime_cv"] = runtime_cv
    if reference_time_ms is not None:
        result["reference_execution_time_ms"] = reference_time_ms
    if remaining_noise_budget is not None:
        result["remaining_noise_budget"] = remaining_noise_budget
    return result


# ---------------------------------------------------------------------------
# Helper: failure result
# ---------------------------------------------------------------------------

def _failure_result(
    error_category: str,
    error: str,
    *,
    raw_weighted_cost: Optional[float] = None,
    raw_mul_depth: Optional[float] = None,
    raw_rotation_count: Optional[float] = None,
    raw_total_ops: Optional[float] = None,
    raw_expression_depth: Optional[float] = None,
    execution_time_ms: Optional[float] = None,
    remaining_noise_budget: Optional[int] = None,
) -> Dict[str, Any]:
    """Return a standardised failure dict -- never raises.

    Failed programs carry ``correctness = 0.0`` (which keeps them out of
    the archive via the strict admission gate at
    ``ProgramDatabase.add_with_status``) plus diagnostic
    ``error_category`` / ``error`` signals. No scalar score is emitted,
    and no MAP-Elites feature descriptors are populated — failed
    programs never hit ``_calculate_feature_coords`` so any defaults
    here would be dead writes. Diagnostic metric fields (raw_*,
    execution_time_ms, remaining_noise_budget) are passed through only
    when the caller measured them; absent fields stay absent so the
    diagnostic store reflects what was actually observed.

    Args:
        error_category: One of the ``ERROR_CATEGORY_*`` constants
            (parse, type, semantic, compiler, noise).
        error: Human-readable error text used in logs / prompts.
        raw_weighted_cost: Optional FHE-cost proxy if it was computable
            before the failure.
        raw_mul_depth: Optional multiplicative depth.
        raw_rotation_count: Optional rotation operation count.
        raw_total_ops: Optional total operation count.
        raw_expression_depth: Optional AST depth.
        execution_time_ms: Optional measured runtime.
        remaining_noise_budget: Optional remaining noise budget.

    Returns:
        Dict with ``correctness=0.0``, ``error``, ``error_category``,
        and any optional metrics that were supplied.

    Called by:
        - :func:`evaluate` (every failure path).

    Internal helper.
    """
    # Always-present fields: correctness gate + diagnostic strings.
    result: Dict[str, Any] = {
        "correctness": 0.0,
        "error": error,
        "error_category": error_category,
    }
    # Optional metric fields. Each is conditionally attached so the
    # diagnostic store can distinguish "not measured" from "measured 0".
    if raw_weighted_cost is not None:
        result["raw_weighted_cost"] = raw_weighted_cost
    if raw_mul_depth is not None:
        result["raw_mul_depth"] = raw_mul_depth
    if raw_rotation_count is not None:
        result["raw_rotation_count"] = raw_rotation_count
    if raw_total_ops is not None:
        result["raw_total_ops"] = raw_total_ops
    if raw_expression_depth is not None:
        result["raw_expression_depth"] = raw_expression_depth
    if execution_time_ms is not None:
        result["execution_time_ms"] = execution_time_ms
    if remaining_noise_budget is not None:
        result["remaining_noise_budget"] = remaining_noise_budget
    return result


# ---------------------------------------------------------------------------
# Standalone test
#
# Lets the operator run ``python evaluate_veclang.py <expr.vec>``
# (optionally passing a reference path as a second arg) to inspect the
# evaluator output for a single program. Useful when debugging a
# failing candidate or comparing manual rewrites against the reference.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import json

    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <expression.vec> [reference.vec]")
        sys.exit(1)

    # Optional second arg overrides the reference path via the same env
    # var ``_load_reference`` reads. Lets the script be run against
    # arbitrary reference files without exporting the env var first.
    if len(sys.argv) >= 3:
        os.environ["REFERENCE_EXPRESSION_PATH"] = sys.argv[2]

    result = evaluate(sys.argv[1])
    # Pretty-printed JSON makes comparing the dict to ``raw_*`` field
    # docs straightforward.
    print(json.dumps(result, indent=2))
