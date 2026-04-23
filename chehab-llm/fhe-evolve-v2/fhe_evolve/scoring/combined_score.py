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

# Upper bound on the runtime CV input to the damping term. Without a cap, a
# single unstable batch produces cv >> time_cv_scale, which collapses
# exp(-cv/kappa) to ~0 and permanently neutralises the runtime signal. We
# clamp at 5× the default kappa (=0.25), which saturates damping at
# exp(-5) ≈ 0.0067 — enough to suppress noisy batches without nuking the
# signal on the next call.
DEFAULT_RUNTIME_CV_MAX: float = 0.25

# Final combined score is clipped to this range. Structural is bounded by
# construction in [0, 100]; the time component is clipped to [0, 1] inside
# ``compute_runtime_component``. We still apply a final clamp so callers
# can't trip the bound via floating-point drift or mis-configured weights
# (e.g. structural_weight + time_weight > 1.0).
_COMBINED_SCORE_MAX: float = 100.0


FORMULA_DESCRIPTION: str = (
    "combined_score formula (shared across evaluator + reflection):\n"
    "  cost_ratio     = cand_weighted_cost / ref_weighted_cost\n"
    "  md_penalty     = cand_mul_depth / ref_mul_depth  (fallback: 0.3 per level\n"
    "                   when ref has zero mul_depth but candidate has some)\n"
    "  structural     = 100 / (1 + cost_ratio + mul_depth_alpha * md_penalty)\n"
    "                   ∈ (0, 100] by construction\n"
    "  rel            = (ref_time - cand_time) / (time_relative_scale * ref_time)\n"
    "  raw_time_term  = 0.5 + 0.5 * tanh(rel)                      ∈ [0, 1]\n"
    "  cv_clamped     = min(runtime_cv, cv_max)                    (capped)\n"
    "  confidence     = exp(-cv_clamped / time_cv_scale)           ∈ [0, 1]\n"
    "  time_component = clip(0.5 + (raw_time_term-0.5)*confidence, 0, 1)\n"
    "  combined       = clip(100 * (structural_weight * structural/100\n"
    "                               + time_weight * time_component), 0, 100)\n"
    "Invalidation:\n"
    "  - t_ref <= 0, missing candidate/reference time, or non-finite inputs\n"
    "    → (time_component, confidence) = (0.5, 0.0) and the time term is\n"
    "    dropped from the blend (not blended at neutral 0.5).\n"
    "  - mean(samples) ≈ 0 → cv = +inf, collapses confidence.\n"
    "Aggregation: n>=5 → 20%-trimmed mean; n<5 → median; never raw mean.\n"
    f"Defaults: mul_depth_alpha={DEFAULT_MUL_DEPTH_ALPHA}, "
    f"structural_weight={DEFAULT_STRUCTURAL_SCORE_WEIGHT}, "
    f"time_weight={DEFAULT_TIME_SCORE_WEIGHT}, "
    f"time_relative_scale={DEFAULT_TIME_RELATIVE_SCALE}, "
    f"time_cv_scale={DEFAULT_TIME_CV_SCALE}, "
    f"cv_max={DEFAULT_RUNTIME_CV_MAX}.\n"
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
    cv_max: float = DEFAULT_RUNTIME_CV_MAX,
) -> Tuple[float, float]:
    """Runtime component in [0, 1] plus confidence in [0, 1].

    Returns the neutral pair ``(0.5, 0.0)`` — score term 0.5, zero
    confidence — whenever the runtime term is INVALID (missing samples,
    non-positive reference time, degenerate scale). Zero confidence is the
    signal callers use to decide whether to blend or suppress the runtime
    branch.

    ``candidate_time_ms`` is expected to be the robust (trimmed-mean)
    estimate from :func:`compute_runtime_stats`; passing a raw mean breaks
    the single-scorer contract. ``runtime_cv`` receives the CV returned by
    the same function — ``None`` is treated as 0 (no variance info), and a
    positive-infinity CV (produced when the mean sample is ~0) collapses
    confidence to zero, which is the correct behaviour for a degenerate
    batch. ``cv`` is capped at ``cv_max`` so a single unstable batch can't
    permanently nuke the runtime signal.
    """
    # Hard invalidation — identical pair so callers can branch on
    # ``confidence == 0.0`` without caring which precondition tripped.
    if (
        candidate_time_ms is None
        or reference_time_ms is None
        or time_relative_scale <= 0
    ):
        return 0.5, 0.0

    try:
        cand_t = float(candidate_time_ms)
        ref_t = float(reference_time_ms)
    except (TypeError, ValueError):
        return 0.5, 0.0

    if not math.isfinite(cand_t) or not math.isfinite(ref_t) or ref_t <= 0:
        return 0.5, 0.0

    rel = (ref_t - cand_t) / (time_relative_scale * ref_t)
    raw_time_term = 0.5 + 0.5 * math.tanh(rel)

    # CV handling: None → 0; non-finite (+inf signals degenerate mean) →
    # clamp to ``cv_max`` so confidence collapses but doesn't become NaN.
    cv_raw = runtime_cv if runtime_cv is not None else 0.0
    try:
        cv = float(cv_raw)
    except (TypeError, ValueError):
        cv = 0.0
    if not math.isfinite(cv) or cv < 0.0:
        cv = cv_max
    cv = min(cv, max(0.0, cv_max))

    if time_cv_scale > 0:
        confidence = math.exp(-cv / time_cv_scale)
    else:
        confidence = 1.0
    confidence = max(0.0, min(1.0, confidence))

    adjusted = 0.5 + (raw_time_term - 0.5) * confidence
    # Explicit clip — numerical drift from tanh / exp at the edges can
    # push by ~1e-16 and callers rely on the [0, 1] invariant.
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
        # No runtime data → structural-only, dropping the time term
        # entirely rather than letting its neutral 0.5 leak into the blend.
        combined = 100.0 * (structural_weight * (structural / 100.0))
    else:
        combined = 100.0 * (
            structural_weight * (structural / 100.0)
            + time_weight * time_component
        )
    # Explicit final clip: structural is bounded by construction and
    # time_component is clipped upstream, but the convex combination is
    # only in [0, 100] when structural_weight + time_weight <= 1 AND no
    # floating-point drift slipped a ~1e-16 past the intermediate clips.
    # We clamp so callers can rely on the [0, 100] invariant even when
    # the fitness reflection engine proposes a weight set with sum > 1.
    combined = max(0.0, min(_COMBINED_SCORE_MAX, combined))
    return combined, structural, (time_component, confidence)


def compute_runtime_stats(
    per_run_execution_time_ms: Optional[List[Optional[float]]],
    fallback_mean_execution_time_ms: Optional[float],
) -> Tuple[Optional[float], Optional[float]]:
    """Return ``(robust_execution_time_ms, runtime_cv)``.

    Aggregation contract (never the raw mean):

    - ``n >= 5``: 20%-trimmed mean (robust to per-run outliers).
    - ``n <  5``: median.
    - ``n == 0``: returns ``(None, None)`` so the caller explicitly
      invalidates the runtime term instead of silently computing it from
      nothing.

    Coefficient of variation:

    - ``cv = std / mean`` over the valid samples (population std, n
      divisor — we're characterising the batch, not a superpopulation).
    - ``mean ≈ 0`` (within a small epsilon): returns ``cv = +inf`` so
      downstream damping collapses confidence. Previously we silently
      returned 0, which pretended a degenerate batch was perfectly stable.
    - ``n < 2``: ``cv = 0.0`` (single sample has no spread to measure).
    """
    valid: List[float] = []
    for t in per_run_execution_time_ms or []:
        if t is None:
            continue
        try:
            tf = float(t)
        except (TypeError, ValueError):
            continue
        if math.isfinite(tf) and tf >= 0:
            valid.append(tf)

    if not valid and fallback_mean_execution_time_ms is not None:
        try:
            fm = float(fallback_mean_execution_time_ms)
            if math.isfinite(fm) and fm >= 0:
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
    if n < 2:
        cv: float = 0.0
    elif mean_time <= 1e-12:
        cv = float("inf")
    else:
        variance = sum((x - mean_time) ** 2 for x in valid) / n
        cv = math.sqrt(variance) / mean_time

    return robust_time, cv
