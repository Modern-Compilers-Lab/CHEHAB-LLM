"""Canonical combined_score implementation.

One formula, one input convention, shared by the evaluator, the fitness
reflection engine, ranking, and stopping logic. Changing the scoring
surface means editing this file and nothing else.

Formula
-------

    structural     = 100 / (1 + cost_ratio + mul_depth_alpha * md_penalty)
    time_component = logistic((ref_time - cand_time) / (time_relative_scale * ref_time))
                     scaled by exp(-runtime_cv / time_cv_scale)
    combined       = 100 * (structural_weight * structural/100
                            + time_weight * time_component)

Runtime input convention
------------------------

The canonical runtime input is ``robust_execution_time_ms`` (trimmed-mean
of per-run timings). Mean ``execution_time_ms`` is kept as a diagnostic
field; it must not feed the score. All call sites route through this
module so the same runtime signal drives evaluation and reflection.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

# ---------------------------------------------------------------------------
# Default weights — every caller should import these rather than inlining.
# ---------------------------------------------------------------------------
DEFAULT_MUL_DEPTH_ALPHA: float = 0.3
DEFAULT_STRUCTURAL_SCORE_WEIGHT: float = 0.90
DEFAULT_TIME_SCORE_WEIGHT: float = 0.10
DEFAULT_TIME_RELATIVE_SCALE: float = 0.05
DEFAULT_TIME_CV_SCALE: float = 0.05


FORMULA_DESCRIPTION: str = (
    "combined_score formula (shared across evaluator + reflection):\n"
    "  cost_ratio     = cand_weighted_cost / ref_weighted_cost\n"
    "  md_penalty     = cand_mul_depth / ref_mul_depth  (fallback: 0.3 per level\n"
    "                   when ref has zero mul_depth but candidate has some)\n"
    "  structural     = 100 / (1 + cost_ratio + mul_depth_alpha * md_penalty)\n"
    "  rel            = (ref_time - cand_time) / (time_relative_scale * ref_time)\n"
    "  raw_time_term  = 0.5 + 0.5 * tanh(rel)\n"
    "  confidence     = exp(-runtime_cv / time_cv_scale)\n"
    "  time_component = 0.5 + (raw_time_term - 0.5) * confidence   (in [0,1])\n"
    "  combined       = 100 * (structural_weight * structural/100\n"
    "                          + time_weight * time_component)\n"
    f"Defaults: mul_depth_alpha={DEFAULT_MUL_DEPTH_ALPHA}, "
    f"structural_weight={DEFAULT_STRUCTURAL_SCORE_WEIGHT}, "
    f"time_weight={DEFAULT_TIME_SCORE_WEIGHT}, "
    f"time_relative_scale={DEFAULT_TIME_RELATIVE_SCALE}, "
    f"time_cv_scale={DEFAULT_TIME_CV_SCALE}.\n"
    "Runtime input is robust_execution_time_ms (trimmed mean); "
    "execution_time_ms is diagnostic only."
)


def compute_structural_component(
    raw_weighted_cost: Optional[float],
    ref_weighted_cost: Optional[float],
    raw_mul_depth: Optional[float] = None,
    ref_mul_depth: Optional[float] = None,
    mul_depth_alpha: float = DEFAULT_MUL_DEPTH_ALPHA,
) -> float:
    """Structural score in [0, 100]. Returns 0.0 when inputs are insufficient."""
    if raw_weighted_cost is None or ref_weighted_cost is None:
        return 0.0

    try:
        raw_cost = float(raw_weighted_cost)
        ref_cost = float(ref_weighted_cost)
    except (TypeError, ValueError):
        return 0.0

    if ref_cost > 0:
        cost_ratio = raw_cost / ref_cost
    elif raw_cost == 0.0:
        cost_ratio = 0.0
    else:
        cost_ratio = raw_cost / 1000.0

    md_penalty = 0.0
    if raw_mul_depth is not None and ref_mul_depth is not None:
        try:
            raw_md = float(raw_mul_depth)
            ref_md = float(ref_mul_depth)
        except (TypeError, ValueError):
            raw_md = ref_md = 0.0
        if ref_md > 0:
            md_penalty = raw_md / ref_md
        elif raw_md > 0:
            md_penalty = raw_md * 0.3

    score = 100.0 / (1.0 + cost_ratio + mul_depth_alpha * md_penalty)
    return max(float(score), 0.0)


def compute_runtime_component(
    candidate_time_ms: Optional[float],
    reference_time_ms: Optional[float],
    runtime_cv: Optional[float] = None,
    time_relative_scale: float = DEFAULT_TIME_RELATIVE_SCALE,
    time_cv_scale: float = DEFAULT_TIME_CV_SCALE,
) -> Tuple[float, float]:
    """Runtime component in [0, 1] plus confidence in [0, 1].

    Uses neutral 0.5 when runtime stats are unavailable so the runtime
    branch cannot silently drive the score to zero. ``candidate_time_ms``
    is expected to be the robust (trimmed-mean) estimate; see
    ``compute_runtime_stats``.
    """
    if (
        candidate_time_ms is None
        or reference_time_ms is None
        or reference_time_ms <= 0
        or time_relative_scale <= 0
    ):
        return 0.5, 0.0

    try:
        cand_t = float(candidate_time_ms)
        ref_t = float(reference_time_ms)
    except (TypeError, ValueError):
        return 0.5, 0.0

    rel = (ref_t - cand_t) / (time_relative_scale * ref_t)
    raw_time_term = 0.5 + 0.5 * math.tanh(rel)

    cv = max(float(runtime_cv or 0.0), 0.0)
    if time_cv_scale > 0:
        confidence = math.exp(-cv / time_cv_scale)
    else:
        confidence = 1.0
    confidence = max(0.0, min(1.0, confidence))

    adjusted = 0.5 + (raw_time_term - 0.5) * confidence
    adjusted = max(0.0, min(1.0, adjusted))
    return adjusted, confidence


def compute_combined_score(
    raw_weighted_cost: Optional[float],
    ref_weighted_cost: Optional[float],
    *,
    raw_mul_depth: Optional[float] = None,
    ref_mul_depth: Optional[float] = None,
    candidate_time_ms: Optional[float] = None,
    reference_time_ms: Optional[float] = None,
    runtime_cv: Optional[float] = None,
    mul_depth_alpha: float = DEFAULT_MUL_DEPTH_ALPHA,
    structural_weight: float = DEFAULT_STRUCTURAL_SCORE_WEIGHT,
    time_weight: float = DEFAULT_TIME_SCORE_WEIGHT,
    time_relative_scale: float = DEFAULT_TIME_RELATIVE_SCALE,
    time_cv_scale: float = DEFAULT_TIME_CV_SCALE,
) -> Tuple[float, float, Tuple[float, float]]:
    """Return (combined_score, structural_component, (runtime_component, confidence)).

    Passing ``candidate_time_ms=None`` (no compiler run) collapses to
    structural-only: runtime component stays at its neutral 0.5 value but
    contributes with zero confidence, so the blend reduces to
    ``structural_weight * structural + time_weight * 0.5`` — identical to
    the previous structural-only path the evaluator took when the
    compiler was skipped.
    """
    structural = compute_structural_component(
        raw_weighted_cost=raw_weighted_cost,
        ref_weighted_cost=ref_weighted_cost,
        raw_mul_depth=raw_mul_depth,
        ref_mul_depth=ref_mul_depth,
        mul_depth_alpha=mul_depth_alpha,
    )
    time_component, confidence = compute_runtime_component(
        candidate_time_ms=candidate_time_ms,
        reference_time_ms=reference_time_ms,
        runtime_cv=runtime_cv,
        time_relative_scale=time_relative_scale,
        time_cv_scale=time_cv_scale,
    )

    if candidate_time_ms is None or reference_time_ms is None:
        combined = 100.0 * (structural_weight * (structural / 100.0))
    else:
        combined = 100.0 * (
            structural_weight * (structural / 100.0)
            + time_weight * time_component
        )
    return max(combined, 0.0), structural, (time_component, confidence)


def compute_runtime_stats(
    per_run_execution_time_ms: Optional[List[Optional[float]]],
    fallback_mean_execution_time_ms: Optional[float],
) -> Tuple[Optional[float], Optional[float]]:
    """Return (robust_execution_time_ms, runtime_cv).

    Robust estimate: 20%-trimmed mean when n>=5, median otherwise. CV is
    std/mean over the valid samples. Callers should store the returned
    value as ``robust_execution_time_ms`` and use it for scoring.
    """
    valid: List[float] = []
    for t in per_run_execution_time_ms or []:
        if t is None:
            continue
        try:
            tf = float(t)
        except (TypeError, ValueError):
            continue
        if tf >= 0:
            valid.append(tf)

    if not valid and fallback_mean_execution_time_ms is not None:
        try:
            fm = float(fallback_mean_execution_time_ms)
            if fm >= 0:
                valid = [fm]
        except (TypeError, ValueError):
            pass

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
