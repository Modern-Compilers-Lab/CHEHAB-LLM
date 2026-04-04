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
from veclang_tools.metrics import compute_metrics, weighted_proxy_cost, Metrics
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
# Scoring weights
#
# The score combines three independent ratios (candidate / reference).
# weighted_proxy_cost already encodes mul costs (weight=250 per *) and
# rotation costs, but we keep mul_depth and rotation_count as separate
# terms because they capture *depth* (chain length) which proxy cost
# only counts as flat node weight.
#
# Score = 100 / (1 + w_cost * cost_ratio + w_mul * mul_ratio + w_rot * rot_ratio)
#
# Score ranges:
#   - candidate == reference  →  score = 100 / (1 + w_cost + w_mul + w_rot)  ≈ 50
#   - candidate is 2x better  →  score ≈ 67-77
#   - candidate is 10x better →  score ≈ 91-95
# ---------------------------------------------------------------------------
COST_WEIGHT: float = 0.60   # weighted_proxy_cost is the richest signal
MUL_DEPTH_WEIGHT: float = 0.30  # mul depth determines parameter sizes
ROTATION_WEIGHT: float = 0.10   # rotations are expensive but less dominant

# Final blend with runtime when compiler results are available.
STRUCTURAL_SCORE_WEIGHT: float = 0.90
TIME_SCORE_WEIGHT: float = 0.10

# Runtime sensitivity/confidence parameters.
TIME_RELATIVE_SCALE: float = 0.05
TIME_CV_SCALE: float = 0.05


def _safe_ratio(value: float, baseline: float) -> float:
    """Compute value/baseline, handling zero-baseline gracefully."""
    if baseline > 0:
        return float(value) / float(baseline)
    if value == 0:
        return 0.0  # 0/0 = no penalty
    # baseline is zero but candidate is not: penalize proportionally
    return float(value)


def _compute_combined_score(
    raw_mul_depth: Optional[float],
    raw_rotation_count: Optional[float],
    raw_weighted_cost: Optional[float] = None,
    *,
    ref_mul_depth: Optional[float],
    ref_rotation_count: Optional[float],
    ref_weighted_cost: Optional[float] = None,
) -> float:
    """
    Compute the combined fitness score from structural metrics.

    Score = 100 / (1 + COST_WEIGHT * cost_ratio
                     + MUL_DEPTH_WEIGHT * mul_ratio
                     + ROTATION_WEIGHT * rot_ratio)

    A candidate identical to the reference scores ~50.
    Lower candidate metrics → higher score.
    Returns 0.0 when required metrics are unavailable.
    """
    if raw_mul_depth is None or ref_mul_depth is None:
        return 0.0
    if raw_rotation_count is None or ref_rotation_count is None:
        return 0.0
    if raw_mul_depth < 0 or raw_rotation_count < 0:
        return 0.0

    mul_ratio = _safe_ratio(raw_mul_depth, ref_mul_depth)
    rot_ratio = _safe_ratio(raw_rotation_count, ref_rotation_count)

    cost_ratio = 1.0  # default: same as reference
    if raw_weighted_cost is not None and ref_weighted_cost is not None:
        if ref_weighted_cost > 0:
            cost_ratio = float(raw_weighted_cost) / float(ref_weighted_cost)
        elif raw_weighted_cost == 0:
            cost_ratio = 0.0
        else:
            cost_ratio = 1.0 + float(raw_weighted_cost) / 1000.0

    weighted_complexity = (
        COST_WEIGHT * cost_ratio
        + MUL_DEPTH_WEIGHT * mul_ratio
        + ROTATION_WEIGHT * rot_ratio
    )
    score = 100.0 / (1.0 + weighted_complexity)
    return max(float(score), 0.0)


def _compute_robust_time_stats(
    per_run_execution_time_ms: Optional[List[Optional[float]]],
    fallback_mean_execution_time_ms: Optional[float],
) -> Tuple[Optional[float], Optional[float]]:
    """Return robust runtime estimate and coefficient of variation (CV)."""
    valid: List[float] = []
    for t in per_run_execution_time_ms or []:
        if t is None:
            continue
        tf = float(t)
        if tf >= 0:
            valid.append(tf)

    if not valid and fallback_mean_execution_time_ms is not None and fallback_mean_execution_time_ms >= 0:
        valid = [float(fallback_mean_execution_time_ms)]

    if not valid:
        return None, None

    valid.sort()
    n = len(valid)
    if n >= 5:
        trim = max(1, int(0.2 * n))
        core = valid[trim : n - trim]
        robust_time = sum(core) / len(core) if core else valid[n // 2]
    else:
        robust_time = valid[n // 2]

    mean_time = sum(valid) / n
    if n >= 2 and mean_time > 0:
        variance = sum((x - mean_time) ** 2 for x in valid) / n
        cv = math.sqrt(variance) / mean_time
    else:
        cv = 0.0

    return robust_time, cv


def _compute_runtime_component(
    candidate_time_ms: Optional[float],
    candidate_time_cv: Optional[float],
    reference_time_ms: Optional[float],
) -> Tuple[float, float]:
    """
    Runtime score in [0, 1], plus confidence in [0, 1].
    Uses neutral 0.5 when runtime stats are unavailable.
    """
    if candidate_time_ms is None or reference_time_ms is None or reference_time_ms <= 0:
        return 0.5, 0.0

    rel = (reference_time_ms - candidate_time_ms) / (TIME_RELATIVE_SCALE * reference_time_ms)
    raw_time_term = 0.5 + 0.5 * math.tanh(rel)

    cv = max(float(candidate_time_cv or 0.0), 0.0)
    confidence = math.exp(-cv / TIME_CV_SCALE)
    confidence = max(0.0, min(1.0, confidence))

    adjusted = 0.5 + (raw_time_term - 0.5) * confidence
    adjusted = max(0.0, min(1.0, adjusted))
    return adjusted, confidence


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
    structural_score = _compute_combined_score(
        raw_mul_depth=float(cand_metrics.multiplicative_depth),
        raw_rotation_count=float(cand_metrics.rotation_count),
        raw_weighted_cost=float(cand_wcost),
        ref_mul_depth=float(ref_metrics.multiplicative_depth),
        ref_rotation_count=float(ref_metrics.rotation_count),
        ref_weighted_cost=float(_REFERENCE_WCOST) if _REFERENCE_WCOST else None,
    )
    reference_time_ms = _load_reference_time_ms(runner_config, ref_expr)
    time_component, runtime_confidence = _compute_runtime_component(
        robust_execution_time_ms,
        runtime_cv,
        reference_time_ms,
    )
    final_score = 100.0 * (
        STRUCTURAL_SCORE_WEIGHT * (structural_score / 100.0)
        + TIME_SCORE_WEIGHT * time_component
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
