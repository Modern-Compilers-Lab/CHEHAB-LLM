"""
Veclang FHE Expression Evaluator for FHE-Evolve.

This is the evaluation script loaded by FHE-Evolve's Evaluator.
It must expose an ``evaluate(program_path) -> dict`` function.

Scoring philosophy (penalty-based):
  - **No exceptions** -- every failure path returns a valid dict with a
    penalty score (``combined_score = 0.0``).
  - **Single objective**: ``combined_score``, derived from static structure
    metrics plus a variance-aware runtime term:
      * ``raw_mul_depth``       -- lower is better.
      * ``raw_rotation_count``  -- lower is better.
      * ``execution_time_ms``   -- lower is better, confidence-weighted by
        runtime stability (CV) to suppress noisy differences.
    Static metrics are normalized against the reference expression.

  - Syntax, type, equivalence, and compiler checks act as **gates** that
    proportionally reduce the score:
    ``penalised_score = base_score * (1 - penalty_coeff)``.
    Each failure mode has a dedicated coefficient; all coefficients sum to 1.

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

# Shared scoring primitives — the ONE place combined_score is defined.
# ``fhe_evolve`` is importable because its parent (this script's dir) is on
# sys.path via the existing test_run layout; add an explicit guard so the
# raw ``python evaluate_veclang.py`` invocation keeps working.
_PKG_PARENT = str(_THIS_DIR)
if _PKG_PARENT not in sys.path:
    sys.path.insert(0, _PKG_PARENT)
from fhe_evolve.scoring import (  # noqa: E402
    DEFAULT_MUL_DEPTH_ALPHA,
    DEFAULT_STRUCTURAL_SCORE_WEIGHT,
    DEFAULT_TIME_SCORE_WEIGHT,
    DEFAULT_TIME_RELATIVE_SCALE,
    DEFAULT_TIME_CV_SCALE,
    compute_combined_score,
    compute_structural_component,
    compute_runtime_component,
    compute_runtime_stats,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Penalty coefficients -- each failure mode reduces the score proportionally
# rather than zeroing it out.  The ``error`` field distinguishes failure modes.
#
# Formula:  penalised_score = base_score * (1 - penalty_coefficient)
#
# The sum of all penalty coefficients equals 1.0.
# ---------------------------------------------------------------------------
PENALTY_COEFF_PARSE_ERROR = 1.00    # Cannot even parse the expression -> score 0
PENALTY_COEFF_TYPE_ERROR = 0.95     # Parses but fails type-checking -> near 0
PENALTY_COEFF_INCORRECT = 0.90      # Valid syntax but semantically wrong -> near 0
PENALTY_COEFF_COMPILER_FAIL = 0.15  # Correct expression but compiler pipeline fails
PENALTY_COEFF_NOISE_EXCEEDED = 0.05 # Compiled but noise budget <= 0

# ---------------------------------------------------------------------------
# Environment-based config
# ---------------------------------------------------------------------------
SKIP_COMPILER = os.environ.get("VECLANG_SKIP_COMPILER", "0") == "1"

# ---------------------------------------------------------------------------
# Reference expression (loaded once)
# ---------------------------------------------------------------------------
_REFERENCE_EXPR: Optional[Expr] = None
_REFERENCE_METRICS: Optional[Metrics] = None
_REFERENCE_POLYS = None
_REFERENCE_WCOST: Optional[float] = None
_REFERENCE_TIME_MS: Optional[float] = None
_REFERENCE_TIME_LOADED: bool = False


def _load_reference() -> Tuple[Expr, Metrics, list, float]:
    """Load and cache the reference expression."""
    global _REFERENCE_EXPR, _REFERENCE_METRICS, _REFERENCE_POLYS, _REFERENCE_WCOST
    if _REFERENCE_EXPR is not None:
        return _REFERENCE_EXPR, _REFERENCE_METRICS, _REFERENCE_POLYS, _REFERENCE_WCOST

    ref_path = os.environ.get(
        "REFERENCE_EXPRESSION_PATH",
        str(_THIS_DIR / "reference.vec"),
    )
    ref_text = Path(ref_path).read_text().strip()
    _REFERENCE_EXPR = parse_sexpr(ref_text)
    validate_chehab(_REFERENCE_EXPR)
    _REFERENCE_METRICS = compute_metrics(_REFERENCE_EXPR)
    _REFERENCE_POLYS = encode_polynomial_expr(
        _REFERENCE_EXPR,
        SymbolicLimits(max_terms_per_poly=100_000, max_total_terms=1_000_000),
    )
    _REFERENCE_WCOST = weighted_proxy_cost(_REFERENCE_EXPR)
    return _REFERENCE_EXPR, _REFERENCE_METRICS, _REFERENCE_POLYS, _REFERENCE_WCOST


# ---------------------------------------------------------------------------
# Equivalence checking
# ---------------------------------------------------------------------------
NUM_RANDOM_TESTS = 20
RANDOM_SEED_BASE = 42


def _check_equivalence_random(candidate: Expr, reference: Expr) -> bool:
    """Quick random-testing equivalence check."""
    ref_vars = collect_variables(reference)
    cand_vars = collect_variables(candidate)

    for i in range(NUM_RANDOM_TESTS):
        env = generate_random_assignments(
            reference, min_val=-50, max_val=50, seed=RANDOM_SEED_BASE + i,
        )
        for v in sorted(cand_vars - ref_vars):
            env[v] = (RANDOM_SEED_BASE + i + hash(v)) % 101 - 50
        try:
            ref_val = evaluate_expr(reference, env)
            cand_val = evaluate_expr(candidate, env)
        except Exception:
            return False
        if ref_val != cand_val:
            return False
    return True


def _check_equivalence_symbolic(candidate: Expr, reference_polys: list) -> bool:
    """Symbolic polynomial-normalization equivalence check."""
    try:
        limits = SymbolicLimits(max_terms_per_poly=100_000, max_total_terms=1_000_000)
        cand_polys = encode_polynomial_expr(candidate, limits)
        if len(cand_polys) != len(reference_polys):
            return False
        return all(poly_is_equal(cp, rp) for cp, rp in zip(cand_polys, reference_polys))
    except (SymbolicError, SymbolicComplexityError):
        return False


# ---------------------------------------------------------------------------
# Score computation
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Scoring
#
# score = 100 / (1 + cost_ratio + MUL_DEPTH_ALPHA * mul_depth_penalty)
#
# Two signals only:
#   1. cost_ratio  = candidate_weighted_cost / reference_weighted_cost
#      weighted_proxy_cost already encodes the full FHE cost model:
#      ct×ct mul = 200, rotation = 150, mul-by-const = 15, add = 1.
#      Rotations, total ops, and operation mix are all captured here.
#      No separate rotation_count ratio needed (was double-counting AND
#      had a zero-baseline bug: any rotation penalized infinitely when
#      the reference had zero rotations, making vectorization impossible).
#
#   2. mul_depth_penalty  = secondary signal for multiplication chain depth.
#      Mul depth determines FHE parameter sizes (polynomial degree, modulus
#      chain length) which affect everything.  Two expressions with the same
#      cost can have different mul depths -- the shallower one is strictly
#      better because it allows smaller parameters.
#
# Score ranges:
#   candidate == reference  →  ~43  (leaves room for improvement)
#   candidate 2x cheaper    →  ~60
#   candidate 10x cheaper   →  ~83
#   candidate 100x cheaper  →  ~97
# ---------------------------------------------------------------------------
# Re-exports from fhe_evolve.scoring so existing imports keep working.
MUL_DEPTH_ALPHA: float = DEFAULT_MUL_DEPTH_ALPHA
STRUCTURAL_SCORE_WEIGHT: float = DEFAULT_STRUCTURAL_SCORE_WEIGHT
TIME_SCORE_WEIGHT: float = DEFAULT_TIME_SCORE_WEIGHT
TIME_RELATIVE_SCALE: float = DEFAULT_TIME_RELATIVE_SCALE
TIME_CV_SCALE: float = DEFAULT_TIME_CV_SCALE


def _compute_combined_score(
    raw_mul_depth: Optional[float],
    raw_rotation_count: Optional[float],
    raw_weighted_cost: Optional[float] = None,
    *,
    ref_mul_depth: Optional[float],
    ref_rotation_count: Optional[float],
    ref_weighted_cost: Optional[float] = None,
) -> float:
    """Thin wrapper around ``compute_structural_component``.

    Kept for backward compatibility with callers that pass the legacy
    rotation-count parameters; rotation_count was never part of the formula
    (rotations are inside ``weighted_cost``).
    """
    return compute_structural_component(
        raw_weighted_cost=raw_weighted_cost,
        ref_weighted_cost=ref_weighted_cost,
        raw_mul_depth=raw_mul_depth,
        ref_mul_depth=ref_mul_depth,
        mul_depth_alpha=MUL_DEPTH_ALPHA,
    )


def _compute_robust_time_stats(
    per_run_execution_time_ms: Optional[List[Optional[float]]],
    fallback_mean_execution_time_ms: Optional[float],
) -> Tuple[Optional[float], Optional[float]]:
    """Thin wrapper around ``compute_runtime_stats``."""
    return compute_runtime_stats(per_run_execution_time_ms, fallback_mean_execution_time_ms)


def _compute_runtime_component(
    candidate_time_ms: Optional[float],
    candidate_time_cv: Optional[float],
    reference_time_ms: Optional[float],
) -> Tuple[float, float]:
    """Thin wrapper around ``compute_runtime_component``."""
    return compute_runtime_component(
        candidate_time_ms=candidate_time_ms,
        reference_time_ms=reference_time_ms,
        runtime_cv=candidate_time_cv,
        time_relative_scale=TIME_RELATIVE_SCALE,
        time_cv_scale=TIME_CV_SCALE,
    )


def _load_reference_time_ms(
    runner_config: VecLangRunnerConfig,
    reference_expr: Expr,
) -> Optional[float]:
    """Compute and cache reference runtime baseline (robust estimate)."""
    global _REFERENCE_TIME_MS, _REFERENCE_TIME_LOADED
    if _REFERENCE_TIME_LOADED:
        return _REFERENCE_TIME_MS
    _REFERENCE_TIME_LOADED = True

    reference_code = to_sexpr(reference_expr)
    run_result = run_veclang_expression_repeated(reference_code, runner_config)
    try:
        if not run_result.success:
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
        if run_result.run_root:
            cleanup_run(run_result.run_root)


# ---------------------------------------------------------------------------
# Runner config (lazy-loaded)
# ---------------------------------------------------------------------------
_RUNNER_CONFIG: Optional[VecLangRunnerConfig] = None


def _read_optional_positive_int_env(name: str) -> Optional[int]:
    raw = os.environ.get(name)
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    value = int(stripped)
    return max(1, value)


def _read_positive_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    stripped = raw.strip()
    if not stripped:
        return default
    value = int(stripped)
    return max(1, value)


def _get_runner_config() -> VecLangRunnerConfig:
    """Create or return cached VecLangRunnerConfig from environment."""
    global _RUNNER_CONFIG
    if _RUNNER_CONFIG is not None:
        return _RUNNER_CONFIG

    workspace_root = os.environ.get(
        "CHEHAB_WORKSPACE_ROOT",
        str(Path(__file__).resolve().parent.parent),  # repo root
    )
    build_dir = os.environ.get("CHEHAB_BUILD_DIR")
    _RUNNER_CONFIG = VecLangRunnerConfig(
        workspace_root=Path(workspace_root),
        build_dir=Path(build_dir) if build_dir else None,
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
    """
    Evaluate a VecLang expression file.

    The fitness score (``combined_score``) is derived from:

    * ``raw_mul_depth``        -- lower is better.
    * ``raw_rotation_count``   -- lower is better.
    * ``execution_time_ms``    -- lower is better; weighted by runtime
      confidence derived from run-to-run variance (CV).

    Failures are penalised proportionally rather than zeroed out:
    ``penalised_score = base_score * (1 - penalty_coeff)``.
    Each failure mode has a dedicated coefficient; all coefficients sum to 1.

    Returns:
        Dict with ``combined_score``, static metrics, and diagnostic keys.
    """
    ref_expr, ref_metrics, ref_polys, _ = _load_reference()

    # --- Read candidate ---
    try:
        candidate_text = Path(program_path).read_text().strip()
    except Exception as e:
        return _penalty_result(0.0, PENALTY_COEFF_PARSE_ERROR, f"file read error: {e}")

    if not candidate_text:
        return _penalty_result(0.0, PENALTY_COEFF_PARSE_ERROR, "empty expression")

    # --- Phase 1: Parse ---
    try:
        candidate_expr = parse_sexpr(candidate_text)
    except ParseError as e:
        return _penalty_result(0.0, PENALTY_COEFF_PARSE_ERROR, f"parse error: {e}")

    # --- Phase 2: Compute proxy metrics (best-effort, before type-check) ---
    try:
        cand_metrics = compute_metrics(candidate_expr)
        cand_wcost = weighted_proxy_cost(candidate_expr)
        structural_score = _compute_combined_score(
            raw_mul_depth=float(cand_metrics.multiplicative_depth),
            raw_rotation_count=float(cand_metrics.rotation_count),
            raw_weighted_cost=float(cand_wcost),
            ref_mul_depth=float(ref_metrics.multiplicative_depth),
            ref_rotation_count=float(ref_metrics.rotation_count),
            ref_weighted_cost=float(_REFERENCE_WCOST) if _REFERENCE_WCOST else None,
        )
        # Keep penalty paths safely below fully valid programs.
        proxy_base_score = structural_score / 100.0
    except Exception:
        cand_metrics = None
        cand_wcost = None
        structural_score = 0.0
        proxy_base_score = 0.0

    # --- Phase 3: Type-check ---
    try:
        validate_chehab(candidate_expr)
    except ValidationError as e:
        return _penalty_result(
            proxy_base_score, PENALTY_COEFF_TYPE_ERROR, f"type error: {e}",
            raw_weighted_cost=float(cand_wcost) if cand_wcost is not None else None,
            raw_mul_depth=float(cand_metrics.multiplicative_depth) if cand_metrics else None,
            raw_rotation_count=float(cand_metrics.rotation_count) if cand_metrics else None,
            raw_total_ops=float(cand_metrics.total_operations) if cand_metrics else None,
            raw_expression_depth=float(cand_metrics.expression_depth) if cand_metrics else None,
        )

    # --- Phase 4: Correctness ---
    correct = _check_equivalence_symbolic(candidate_expr, ref_polys)
    if not correct:
        correct = _check_equivalence_random(candidate_expr, ref_expr)

    if not correct:
        return _penalty_result(
            proxy_base_score, PENALTY_COEFF_INCORRECT,
            "semantic mismatch",
            raw_weighted_cost=cand_wcost,
            raw_mul_depth=float(cand_metrics.multiplicative_depth),
            raw_rotation_count=float(cand_metrics.rotation_count),
            raw_total_ops=float(cand_metrics.total_operations),
            raw_expression_depth=float(cand_metrics.expression_depth),
        )

    # --- Phase 5: Compiler execution ---
    execution_time_ms: Optional[float] = None
    remaining_noise_budget: Optional[int] = None

    if SKIP_COMPILER:
        return {
            "combined_score": round(structural_score, 6),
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

    runner_config = _get_runner_config()
    run_result = run_veclang_expression_repeated(candidate_text, runner_config)

    if not run_result.success:
        logger.warning(
            "Compiler execution failed for %s: %s (stage: %s)",
            program_path, run_result.error, run_result.error_stage,
        )
        if run_result.run_root:
            cleanup_run(run_result.run_root)
        return _penalty_result(
            proxy_base_score, PENALTY_COEFF_COMPILER_FAIL,
            f"compiler failure ({run_result.error_stage}): {run_result.error}",
            raw_weighted_cost=cand_wcost,
            raw_mul_depth=float(cand_metrics.multiplicative_depth),
            raw_rotation_count=float(cand_metrics.rotation_count),
            raw_total_ops=float(cand_metrics.total_operations),
            raw_expression_depth=float(cand_metrics.expression_depth),
        )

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
    if remaining_noise_budget is not None and remaining_noise_budget <= 0:
        if run_result.run_root:
            cleanup_run(run_result.run_root)
        return _penalty_result(
            proxy_base_score, PENALTY_COEFF_NOISE_EXCEEDED,
            f"noise budget exceeded: remaining={remaining_noise_budget}",
            raw_weighted_cost=cand_wcost,
            raw_mul_depth=float(cand_metrics.multiplicative_depth),
            raw_rotation_count=float(cand_metrics.rotation_count),
            raw_total_ops=float(cand_metrics.total_operations),
            raw_expression_depth=float(cand_metrics.expression_depth),
            execution_time_ms=execution_time_ms,
            remaining_noise_budget=remaining_noise_budget,
        )

    # Clean up temp directory
    if run_result.run_root:
        cleanup_run(run_result.run_root)

    # --- Phase 6: Final score ---
    # Delegate to the canonical scorer so the formula, clipping, and CV
    # handling match fitness-reflection / ranking / early-stop exactly.
    reference_time_ms = _load_reference_time_ms(runner_config, ref_expr)
    final_score, structural_score, (time_component, runtime_confidence) = compute_combined_score(
        raw_weighted_cost=float(cand_wcost),
        ref_weighted_cost=float(_REFERENCE_WCOST) if _REFERENCE_WCOST else None,
        raw_mul_depth=float(cand_metrics.multiplicative_depth),
        ref_mul_depth=float(ref_metrics.multiplicative_depth),
        candidate_time_ms=robust_execution_time_ms,
        reference_time_ms=reference_time_ms,
        runtime_cv=runtime_cv,
        mul_depth_alpha=MUL_DEPTH_ALPHA,
        structural_weight=STRUCTURAL_SCORE_WEIGHT,
        time_weight=TIME_SCORE_WEIGHT,
        time_relative_scale=TIME_RELATIVE_SCALE,
        time_cv_scale=TIME_CV_SCALE,
    )

    result: Dict[str, Any] = {
        "combined_score": round(final_score, 6),
        "correctness": 1.0,
        "compiler_evaluated": True,
        "raw_weighted_cost": float(cand_wcost),
        "raw_mul_depth": float(cand_metrics.multiplicative_depth),
        "raw_rotation_count": float(cand_metrics.rotation_count),
        "raw_total_ops": float(cand_metrics.total_operations),
        "raw_expression_depth": float(cand_metrics.expression_depth),
        "runtime_component": round(time_component, 6),
        "runtime_confidence": round(runtime_confidence, 6),
        # MOQD descriptors
        "vectorization_ratio": round(vectorization_ratio(candidate_expr), 6),
        "rotation_share": round(rotation_share(candidate_expr), 6),
        # Per-operation breakdown for graph #72 (operation mix analysis)
        "operation_counts": dict(cand_metrics.operation_counts),
    }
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
# Helper: penalty result
# -----h----------------------------------------------------------------------

def _penalty_result(
    base_score: float,
    penalty_coeff: float,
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
    """Return a standardised penalty dict -- never raises.

    The penalised score is computed as::

        penalised_score = base_score * (1.0 - penalty_coeff)

    Each failure mode has its own ``penalty_coeff``; the sum of all
    coefficients equals 1.0.  A higher coefficient means a more severe
    deduction.

    Only includes optional metrics when they have non-None values, so
    that MAP-Elites feature-dimension look-ups are not confused by
    sentinel None entries.
    """
    penalised_score = base_score * (1.0 - penalty_coeff)
    result: Dict[str, Any] = {
        "combined_score": round(max(penalised_score, 0.0), 6),
        "correctness": 0.0,
        "error": error,
        "penalty_coeff": penalty_coeff,
    }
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
    # Always include MAP-Elites feature dimensions so that the database
    # can place penalty/failed programs in the correct bin rather than
    # silently defaulting everything to bin 0.
    result.setdefault("raw_weighted_cost", 0.0)
    result.setdefault("raw_total_ops", 0.0)
    result.setdefault("raw_expression_depth", 0.0)
    result.setdefault("raw_mul_depth", 0.0)
    result.setdefault("raw_rotation_count", 0.0)
    if execution_time_ms is not None:
        result.setdefault("execution_time_ms", execution_time_ms)
    if remaining_noise_budget is not None:
        result.setdefault("remaining_noise_budget", remaining_noise_budget)
    return result


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import json

    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <expression.vec> [reference.vec]")
        sys.exit(1)

    if len(sys.argv) >= 3:
        os.environ["REFERENCE_EXPRESSION_PATH"] = sys.argv[2]

    result = evaluate(sys.argv[1])
    print(json.dumps(result, indent=2))
