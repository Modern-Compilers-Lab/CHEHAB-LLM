"""
Veclang FHE Expression Evaluator for FHE-Evolve.

This is the evaluation script loaded by FHE-Evolve's Evaluator.
It must expose an ``evaluate(program_path) -> dict`` function.

Scoring philosophy (penalty-based):
  - **No exceptions** -- every failure path returns a valid dict with a
    penalty score.  Parse errors, type errors, equivalence failures, and
    compiler/runtime failures all produce gracefully degraded scores.
  - **Single objective**: ``weighted_cost_score``.  All other validity
    signals (syntax, correctness, noise budget) act as gates / penalties
    rather than separate score dimensions.

Cost function:
  ``weighted_cost_score``  -- a normalised measure of the proxy HE cost
  (multiplicative depth x weight + ops x weight).  If the candidate is
  *semantically incorrect*, or the compiler run fails / noise is exceeded,
  the score is penalised.

Compiler metrics (from CHEHAB via VecLang runner):
  - ``execution_time_ms``       : mean HE execution time over repeated runs.
  - ``remaining_noise_budget``  : mean remaining noise budget.
  A negative or zero noise budget signals that the ciphertext is corrupted,
  which triggers a heavy penalty.

The reference expression is loaded from the environment variable
``REFERENCE_EXPRESSION_PATH`` (defaults to ``reference.vec`` next to this file).

Environment variables:
  REFERENCE_EXPRESSION_PATH   -- path to the reference .vec file
  CHEHAB_WORKSPACE_ROOT       -- root of the CHEHAB repository (for the runner)
  CHEHAB_BUILD_DIR            -- pre-built build directory (optional)
  VECLANG_VECTOR_WIDTH        -- CKKS vector width (default 4096)
  VECLANG_INPUT_SLOT_COUNT    -- number of slots (default 4096)
  VECLANG_EXECUTION_RUNS      -- repeated execution count (default 3)
  VECLANG_TIMEOUT_SECONDS     -- per-subprocess timeout (default 120)
  VECLANG_NOISE_BUDGET_MAX    -- maximum noise budget for normalisation (default 150)
  VECLANG_SKIP_COMPILER       -- set to "1" to skip compiler execution (fast mode)
"""

from __future__ import annotations

import logging
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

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
# Penalty constants
# ---------------------------------------------------------------------------
PENALTY_PARSE_ERROR = 0.0       # Cannot even parse the expression
PENALTY_TYPE_ERROR = 0.01       # Parses but fails type-checking
PENALTY_INCORRECT = 0.05        # Valid syntax but semantically wrong
PENALTY_COMPILER_FAIL = 0.05    # Correct expression but compiler pipeline fails
PENALTY_NOISE_EXCEEDED = 0.08   # Compiled but noise budget <= 0

# ---------------------------------------------------------------------------
# Environment-based config
# ---------------------------------------------------------------------------
NOISE_BUDGET_MAX = int(os.environ.get("VECLANG_NOISE_BUDGET_MAX", "150"))
SKIP_COMPILER = os.environ.get("VECLANG_SKIP_COMPILER", "0") == "1"

# ---------------------------------------------------------------------------
# Reference expression (loaded once)
# ---------------------------------------------------------------------------
_REFERENCE_EXPR: Optional[Expr] = None
_REFERENCE_METRICS: Optional[Metrics] = None
_REFERENCE_POLYS = None
_REFERENCE_WCOST: Optional[float] = None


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
# Score normalisation
# ---------------------------------------------------------------------------

def _normalise_lower_is_better(value: float, reference: float, floor: float = 0.0) -> float:
    """
    Map a metric where lower is better to [0, 1].

    Returns 1.0 when ``value <= floor``, 0.0 when ``value >= 2*reference``,
    with a bonus for beating reference.
    """
    if reference <= floor:
        return 1.0
    ratio = (value - floor) / (reference - floor) if reference > floor else 0.0
    if ratio <= 0:
        return 1.0
    if ratio <= 1.0:
        return 1.0 - 0.5 * ratio
    return max(0.0, 0.5 / ratio)


def _normalise_noise_budget(budget: Optional[int]) -> float:
    """
    Normalise the remaining noise budget to [0, 1].

    Higher budget -> better (more headroom).
    Returns 0.0 if budget is None or <= 0 (noise exceeded).
    Returns 1.0 when budget >= NOISE_BUDGET_MAX.
    """
    if budget is None or budget <= 0:
        return 0.0
    return min(1.0, budget / NOISE_BUDGET_MAX)


# ---------------------------------------------------------------------------
# Runner config (lazy-loaded)
# ---------------------------------------------------------------------------
_RUNNER_CONFIG: Optional[VecLangRunnerConfig] = None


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
        vector_width=int(os.environ.get("VECLANG_VECTOR_WIDTH", "4096")),
        input_slot_count=int(os.environ.get("VECLANG_INPUT_SLOT_COUNT", "4096")),
        default_input_value=1,
        timeout_seconds=float(os.environ.get("VECLANG_TIMEOUT_SECONDS", "120")),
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

    Penalty-based scoring:
      - Parse failure        -> PENALTY_PARSE_ERROR   (0.0)
      - Type-check failure   -> PENALTY_TYPE_ERROR    (0.01)
      - Semantic mismatch    -> PENALTY_INCORRECT     (0.05)
      - Compiler failure     -> PENALTY_COMPILER_FAIL (0.05)
      - Noise budget <= 0    -> PENALTY_NOISE_EXCEEDED(0.08)
      - All good             -> weighted_cost_score   (0.0 - 1.0)

    The single returned score is ``weighted_cost_score``.

    Returns:
        Dict with at minimum ``weighted_cost_score`` and diagnostic keys.
    """
    ref_expr, ref_metrics, ref_polys, ref_wcost = _load_reference()

    # --- Read candidate ---
    try:
        candidate_text = Path(program_path).read_text().strip()
    except Exception as e:
        return _penalty_result(PENALTY_PARSE_ERROR, f"file read error: {e}")

    if not candidate_text:
        return _penalty_result(PENALTY_PARSE_ERROR, "empty expression")

    # --- Phase 1: Parse ---
    try:
        candidate_expr = parse_sexpr(candidate_text)
    except ParseError as e:
        return _penalty_result(PENALTY_PARSE_ERROR, f"parse error: {e}")

    # --- Phase 2: Type-check ---
    try:
        validate_chehab(candidate_expr)
    except ValidationError as e:
        return _penalty_result(PENALTY_TYPE_ERROR, f"type error: {e}")

    # --- Phase 3: Compute proxy metrics ---
    cand_metrics = compute_metrics(candidate_expr)
    cand_wcost = weighted_proxy_cost(candidate_expr)
    weighted_cost_score = _normalise_lower_is_better(cand_wcost, ref_wcost)

    # --- Phase 4: Correctness ---
    correct = _check_equivalence_symbolic(candidate_expr, ref_polys)
    if not correct:
        correct = _check_equivalence_random(candidate_expr, ref_expr)

    if not correct:
        return _penalty_result(
            PENALTY_INCORRECT,
            "semantic mismatch",
            raw_weighted_cost=cand_wcost,
            raw_mul_depth=float(cand_metrics.multiplicative_depth),
            raw_total_ops=float(cand_metrics.total_operations),
        )

    # --- Phase 5: Compiler execution (optional) ---
    execution_time_ms = None
    remaining_noise_budget = None
    noise_budget_score = 1.0  # Assume good if compiler skipped

    if not SKIP_COMPILER:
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
                PENALTY_COMPILER_FAIL,
                f"compiler failure ({run_result.error_stage}): {run_result.error}",
                raw_weighted_cost=cand_wcost,
                raw_mul_depth=float(cand_metrics.multiplicative_depth),
                raw_total_ops=float(cand_metrics.total_operations),
            )

        execution_time_ms = run_result.mean_execution_time_ms
        remaining_noise_budget = (
            int(run_result.mean_remaining_noise_budget)
            if run_result.mean_remaining_noise_budget is not None
            else None
        )
        noise_budget_score = _normalise_noise_budget(remaining_noise_budget)

        # Noise budget <= 0 means the expression exceeds available noise
        if remaining_noise_budget is not None and remaining_noise_budget <= 0:
            if run_result.run_root:
                cleanup_run(run_result.run_root)
            return _penalty_result(
                PENALTY_NOISE_EXCEEDED,
                f"noise budget exceeded: remaining={remaining_noise_budget}",
                raw_weighted_cost=cand_wcost,
                raw_mul_depth=float(cand_metrics.multiplicative_depth),
                raw_total_ops=float(cand_metrics.total_operations),
                execution_time_ms=execution_time_ms,
                remaining_noise_budget=remaining_noise_budget,
            )

        # Clean up temp directory
        if run_result.run_root:
            cleanup_run(run_result.run_root)

    # --- Phase 6: Final score ---
    # weighted_cost_score already normalised to [0, 1].
    # Noise budget acts as a multiplicative factor: good expression with
    # exhausted noise should score lower.
    final_score = weighted_cost_score * noise_budget_score

    return {
        "weighted_cost_score": round(final_score, 6),
        # Diagnostics
        "correctness": 1.0,
        "raw_weighted_cost": float(cand_wcost),
        "raw_mul_depth": float(cand_metrics.multiplicative_depth),
        "raw_total_ops": float(cand_metrics.total_operations),
        "raw_expression_depth": float(cand_metrics.expression_depth),
        "proxy_weighted_cost_score": round(weighted_cost_score, 6),
        "noise_budget_score": round(noise_budget_score, 6),
        "execution_time_ms": execution_time_ms,
        "remaining_noise_budget": remaining_noise_budget,
    }


# ---------------------------------------------------------------------------
# Helper: penalty result
# ---------------------------------------------------------------------------

def _penalty_result(
    penalty: float,
    error: str,
    *,
    raw_weighted_cost: Optional[float] = None,
    raw_mul_depth: Optional[float] = None,
    raw_total_ops: Optional[float] = None,
    execution_time_ms: Optional[float] = None,
    remaining_noise_budget: Optional[int] = None,
) -> Dict[str, Any]:
    """Return a standardised penalty dict -- never raises."""
    return {
        "weighted_cost_score": penalty,
        "correctness": 0.0,
        "error": error,
        "raw_weighted_cost": raw_weighted_cost,
        "raw_mul_depth": raw_mul_depth,
        "raw_total_ops": raw_total_ops,
        "execution_time_ms": execution_time_ms,
        "remaining_noise_budget": remaining_noise_budget,
    }


# ---------------------------------------------------------------------------
# Cascade evaluation stages (for cascade_evaluation: true in config)
# ---------------------------------------------------------------------------

def evaluate_stage1(program_path: str) -> Dict[str, Any]:
    """
    Stage 1: Quick syntax + type check only.
    Fast rejection of obviously broken expressions.
    """
    try:
        candidate_text = Path(program_path).read_text().strip()
    except Exception as e:
        return {"stage1_passed": 0.0, "error": str(e)}

    if not candidate_text:
        return {"stage1_passed": 0.0, "error": "empty"}

    try:
        expr = parse_sexpr(candidate_text)
        validate_chehab(expr)
    except (ParseError, ValidationError) as e:
        return {"stage1_passed": 0.0, "error": str(e)}

    return {"stage1_passed": 1.0}


def evaluate_stage2(program_path: str) -> Dict[str, Any]:
    """
    Stage 2: Full evaluation (equivalence + metrics + compiler).
    Only runs if stage 1 passed.
    """
    return evaluate(program_path)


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
