"""
Fitness reflection / reward alignment for FHE-Evolve (Phase 4).

The existing ``combined_score`` (from ``evaluate_veclang._compute_combined_score``
and the STRUCTURAL/TIME blend) is a proxy for real FHE runtime. Empirical
evidence (see ``project_grpo_constrained_nocod_results``) shows this proxy
can disagree materially with actual HE execution time — 32% of benchmarks that
run faster on a real FHE backend do NOT score higher under the current
formula. Phase 4 closes that loop.

Mechanism:

1. Every ``interval`` iterations we snapshot the top-K programs with both a
   ``combined_score`` AND a measured ``execution_time_ms``.
2. We ask an LLM (evaluator model, Eureka-style prompt) to propose deltas to
   a small set of adaptive weights: ``mul_depth_alpha``, ``structural_weight``,
   ``time_weight``, ``time_relative_scale``, ``time_cv_scale``.
3. The proposal is validated **offline**: we recompute combined_score for the
   held-out programs with the proposed weights and compare Spearman rank
   correlation against real ``execution_time_ms`` ordering (higher = better
   alignment; we flip the sign because lower time ↔ higher score).
4. If rank correlation improves by at least ``min_correlation_gain`` AND the
   proposed deltas stay within ``max_weight_change_fraction``, the proposal is
   marked ``validated=True``. Application is OFF by default — the proposal is
   LOGGED for the user to apply on the next fresh run (avoids mid-run archive
   staleness).

Design mirrors the Phase 2 / Phase 3 engines:

- Gate via ``FitnessReflectionConfig.enabled`` (default OFF).
- Async-first with a sync wrapper for the process-parallel controller.
- Tolerant parser: YAML or ``key: +delta`` pairs.
- Never raises into the evolution loop — failure paths return ``None``.
"""

from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional, Sequence, Tuple

from fhe_evolve.scoring import (
    DEFAULT_MUL_DEPTH_ALPHA,
    DEFAULT_STRUCTURAL_SCORE_WEIGHT,
    DEFAULT_TIME_SCORE_WEIGHT,
    DEFAULT_TIME_RELATIVE_SCALE,
    DEFAULT_TIME_CV_SCALE,
    FORMULA_DESCRIPTION,
    compute_structural_component,
    compute_runtime_component,
)

logger = logging.getLogger(__name__)


# Fields on a program metrics dict that the reflection engine requires.
# Centralised so the validation gate and the prompt-building code stay in
# sync — if the score formula grows new inputs, add them here and every
# consumer picks them up.
_REQUIRED_REFERENCE_FIELDS: Tuple[str, ...] = (
    "raw_weighted_cost",
    "raw_mul_depth",
    "robust_execution_time_ms",
)


# ---------------------------------------------------------------------------
# Weights + formula
# ---------------------------------------------------------------------------
#
# These defaults mirror ``evaluate_veclang.py`` exactly so that recomputing
# combined_score from raw metrics reproduces what the evaluator returned.


@dataclass
class FitnessWeights:
    """Adaptive coefficients in the combined-score formula.

    Every field is a scalar. The formula is

        structural = 100 / (1 + cost_ratio + mul_depth_alpha * md_penalty)
        time_component = time_score(candidate_time, reference_time, cv,
                                    time_relative_scale, time_cv_scale)
        combined = 100 * (structural_weight * structural/100 + time_weight * time_component)
    """

    mul_depth_alpha: float = DEFAULT_MUL_DEPTH_ALPHA
    structural_weight: float = DEFAULT_STRUCTURAL_SCORE_WEIGHT
    time_weight: float = DEFAULT_TIME_SCORE_WEIGHT
    time_relative_scale: float = DEFAULT_TIME_RELATIVE_SCALE
    time_cv_scale: float = DEFAULT_TIME_CV_SCALE

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)

    @classmethod
    def adaptive_field_names(cls) -> Tuple[str, ...]:
        return tuple(f.name for f in fields(cls))

    def copy_with(self, deltas: Dict[str, float]) -> "FitnessWeights":
        """Return a new ``FitnessWeights`` with each ``delta[name]`` added to
        the current value. Unknown delta keys are ignored with a log warning.
        """
        out = FitnessWeights(**self.to_dict())
        for name, delta in deltas.items():
            if not hasattr(out, name):
                logger.debug("Unknown weight key in deltas: %s", name)
                continue
            setattr(out, name, float(getattr(out, name)) + float(delta))
        return out


def _runtime_input(metrics: Dict[str, Any]) -> Optional[float]:
    """Return the canonical runtime input (robust estimate) from a metrics dict.

    Reflection and scoring share the same runtime signal: the robust
    (trimmed-mean) per-run estimate, stored as ``robust_execution_time_ms``
    by the evaluator. ``execution_time_ms`` is a diagnostic mean and must
    not leak into scoring.
    """
    val = metrics.get("robust_execution_time_ms")
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def recompute_combined_score(
    raw_metrics: Dict[str, Any],
    weights: FitnessWeights,
    reference: Dict[str, Any],
) -> Optional[float]:
    """Recompute ``combined_score`` from raw metrics + reference + weights.

    Returns ``None`` when the inputs are insufficient (missing cost, bad ref)
    so the caller can skip the program rather than fabricate a zero.
    Delegates to ``fhe_evolve.scoring`` so the formula is single-sourced.
    """
    raw_cost = raw_metrics.get("raw_weighted_cost")
    ref_cost = reference.get("raw_weighted_cost")
    if raw_cost is None or ref_cost is None:
        return None

    structural = compute_structural_component(
        raw_weighted_cost=raw_cost,
        ref_weighted_cost=ref_cost,
        raw_mul_depth=raw_metrics.get("raw_mul_depth"),
        ref_mul_depth=reference.get("raw_mul_depth"),
        mul_depth_alpha=weights.mul_depth_alpha,
    )

    cand_time = _runtime_input(raw_metrics)
    ref_time = _runtime_input(reference)
    if cand_time is None or ref_time is None:
        # No runtime data → drop the time term rather than fall back to the
        # neutral 0.5 the shared runtime helper returns; reflection is
        # evaluating ranking under actual measured data, and a neutral 0.5
        # would pull missing-time programs toward the middle of the blend.
        blended = 100.0 * weights.structural_weight * (structural / 100.0)
        return max(blended, 0.0)

    time_c, _ = compute_runtime_component(
        candidate_time_ms=cand_time,
        reference_time_ms=ref_time,
        runtime_cv=raw_metrics.get("runtime_cv"),
        time_relative_scale=weights.time_relative_scale,
        time_cv_scale=weights.time_cv_scale,
    )

    blended = 100.0 * (
        weights.structural_weight * (structural / 100.0)
        + weights.time_weight * time_c
    )
    return max(blended, 0.0)


# ---------------------------------------------------------------------------
# Spearman rank correlation
# ---------------------------------------------------------------------------


def _ranks(xs: Sequence[float]) -> List[float]:
    """Average-rank transform; handles ties by averaging their positions."""
    n = len(xs)
    indexed = sorted(range(n), key=lambda i: xs[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[indexed[j + 1]] == xs[indexed[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0  # ranks are 1-based by convention
        for k in range(i, j + 1):
            ranks[indexed[k]] = avg_rank
        i = j + 1
    return ranks


def spearman_rank_correlation(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Spearman's ρ between two equal-length sequences.

    Returns 0.0 for pathological inputs (length < 2 or constant rank vectors)
    so the caller can reason about "no correlation" without special-casing.
    """
    n = len(xs)
    if n < 2 or n != len(ys):
        return 0.0
    rx = _ranks(xs)
    ry = _ranks(ys)
    mean_rx = sum(rx) / n
    mean_ry = sum(ry) / n
    num = sum((rx[i] - mean_rx) * (ry[i] - mean_ry) for i in range(n))
    denom_x = sum((r - mean_rx) ** 2 for r in rx) ** 0.5
    denom_y = sum((r - mean_ry) ** 2 for r in ry) ** 0.5
    if denom_x == 0.0 or denom_y == 0.0:
        return 0.0
    return num / (denom_x * denom_y)


# ---------------------------------------------------------------------------
# Config + proposal dataclasses
# ---------------------------------------------------------------------------


@dataclass
class FitnessReflectionConfig:
    """Configuration for :class:`FitnessReflectionEngine`."""

    enabled: bool = False
    interval: int = 50                        # fire every N iterations
    min_programs: int = 8                     # need this many before firing
    validation_fraction: float = 0.4          # held-out split for validation
    # Deltas larger than ``max_weight_change_fraction * abs(current)`` are
    # rejected as destabilising (e.g. a 0.3 alpha cannot move by more than 0.09
    # in one reflection with the default 0.3 fraction).
    max_weight_change_fraction: float = 0.30
    # A validated proposal must improve Spearman correlation by at least this
    # much on the validation split. Small positive default avoids rubber-stamp
    # noise-level improvements.
    min_correlation_gain: float = 0.05
    # Apply the proposal to the live weights dict when validated. Default OFF
    # because mid-run weight changes invalidate the archive's cached scores.
    apply_mid_run: bool = False
    timeout: float = 30.0
    max_tokens: int = 800


@dataclass
class FitnessWeightProposal:
    """Outcome of one reflection call. Serialisable for persistence."""

    iteration: int
    before_weights: Dict[str, float]
    proposed_deltas: Dict[str, float]
    proposed_weights: Dict[str, float]
    reasoning: str = ""
    correlation_before: float = 0.0
    correlation_after: float = 0.0
    validated: bool = False
    applied: bool = False
    rejected_reason: str = ""
    raw_response: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "iteration": self.iteration,
            "before_weights": dict(self.before_weights),
            "proposed_deltas": dict(self.proposed_deltas),
            "proposed_weights": dict(self.proposed_weights),
            "reasoning": self.reasoning,
            "correlation_before": self.correlation_before,
            "correlation_after": self.correlation_after,
            "validated": self.validated,
            "applied": self.applied,
            "rejected_reason": self.rejected_reason,
        }


# ---------------------------------------------------------------------------
# LLM prompt + parser
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are calibrating the fitness formula of an FHE optimisation search. "
    "The current formula blends a structural proxy (weighted cost + mul_depth "
    "penalty) with a runtime component measured on a real FHE backend.\n\n"
    + FORMULA_DESCRIPTION
    + "\n\nYou will see a small table of recent top programs with their "
      "robust_execution_time_ms, their current combined_score, and the raw "
      "inputs that feed the formula. Some programs run FASTER yet score "
      "LOWER — your job is to propose small weight deltas that reduce that "
      "disagreement."
) + """



Constraints:
- Only adjust the five weights: mul_depth_alpha, structural_weight, time_weight,
  time_relative_scale, time_cv_scale.
- structural_weight + time_weight should stay in [0.5, 1.2] and their SUM
  should remain near 1.0 (the blend is a convex combination in spirit).
- Keep individual deltas small: no more than 30% of the current value.
- If the data does not justify a change, propose zero deltas and explain why.

Respond with EXACTLY this shape (YAML block, no surrounding prose, no fences):

reasoning: <one or two sentences explaining the mismatch you observed and the intended fix>
deltas:
  mul_depth_alpha: <signed float>
  structural_weight: <signed float>
  time_weight: <signed float>
  time_relative_scale: <signed float>
  time_cv_scale: <signed float>\
"""


def _build_reflection_user_prompt(
    programs: Sequence[Dict[str, Any]],
    reference: Dict[str, Any],
    current_weights: FitnessWeights,
) -> str:
    """Build the per-program table shown to the LLM.

    ``programs`` is a list of dicts each carrying at minimum
    ``combined_score``, ``raw_weighted_cost``, ``raw_mul_depth``,
    ``execution_time_ms``, ``runtime_cv``.
    """
    lines: List[str] = ["## Current weights"]
    for k, v in current_weights.to_dict().items():
        lines.append(f"- {k}: {v:.4f}")

    lines.append("\n## Reference metrics")
    lines.append(
        f"- weighted_cost: {reference.get('raw_weighted_cost', '?')}"
        f"  mul_depth: {reference.get('raw_mul_depth', '?')}"
        f"  robust_exec_time_ms: {reference.get('robust_execution_time_ms', '?')}"
    )

    lines.append("\n## Top programs (combined_score vs robust HE exec time)")
    lines.append(
        "| # | combined_score | robust_exec_time_ms | runtime_cv | weighted_cost | mul_depth | rotations |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for i, p in enumerate(programs, 1):
        lines.append(
            f"| {i} | {p.get('combined_score', '?')}"
            f" | {p.get('robust_execution_time_ms', '?')}"
            f" | {p.get('runtime_cv', '?')}"
            f" | {p.get('raw_weighted_cost', '?')}"
            f" | {p.get('raw_mul_depth', '?')}"
            f" | {p.get('raw_rotation_count', '?')} |"
        )

    lines.append(
        "\nAnalyse the ordering mismatch between combined_score (descending) "
        "and robust_exec_time_ms (ascending). Propose small signed deltas that "
        "make the two orderings agree better. Respond now with the YAML block."
    )
    return "\n".join(lines)


def _parse_reflection_response(response: str) -> Tuple[str, Dict[str, float]]:
    """Parse the LLM's YAML response into ``(reasoning, deltas)``.

    Accepts bare YAML, YAML wrapped in fences, and a simple ``key: value``
    key-per-line fallback. Returns ``("", {})`` when the response is too
    malformed to recover anything.
    """
    if not response or not response.strip():
        return "", {}

    text = response.strip()
    if text.startswith("```"):
        tail_lines = text.splitlines()
        if tail_lines and tail_lines[-1].strip().startswith("```"):
            tail_lines = tail_lines[1:-1]
        else:
            tail_lines = tail_lines[1:]
        text = "\n".join(tail_lines)

    try:
        import yaml  # type: ignore

        parsed = yaml.safe_load(text)
    except Exception as exc:
        logger.warning("Fitness reflection YAML parse failed: %s", exc)
        parsed = None

    reasoning = ""
    deltas: Dict[str, float] = {}

    if isinstance(parsed, dict):
        reasoning = str(parsed.get("reasoning") or "").strip()
        raw_deltas = parsed.get("deltas") or {}
        if isinstance(raw_deltas, dict):
            for k, v in raw_deltas.items():
                try:
                    deltas[str(k)] = float(v)
                except (TypeError, ValueError):
                    continue

    # Fallback: line-by-line "key: value" scan restricted to known weight names.
    if not deltas:
        allowed = set(FitnessWeights.adaptive_field_names())
        for line in text.splitlines():
            if ":" not in line:
                continue
            key, _, value = line.partition(":")
            key = key.strip().lstrip("-").strip()
            if key not in allowed:
                continue
            try:
                deltas[key] = float(value.strip())
            except ValueError:
                continue

    return reasoning, deltas


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


def _filter_eligible_programs(
    programs: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Return programs with both a fitness score AND a robust runtime recorded.

    A program is eligible iff:
    - ``correctness`` is ``1.0`` (otherwise its score is a penalty, not an
      actual evaluation of the formula),
    - ``robust_execution_time_ms`` is a positive float — the robust signal
      is what the evaluator blended into the score, so the reflection must
      validate against the same input,
    - ``raw_weighted_cost`` is not None (so the formula is recomputable).
    """
    out: List[Dict[str, Any]] = []
    for p in programs:
        if not isinstance(p, dict):
            continue
        if float(p.get("correctness", 0.0) or 0.0) < 1.0:
            continue
        exec_t = p.get("robust_execution_time_ms")
        if exec_t is None:
            continue
        try:
            exec_t_f = float(exec_t)
        except (TypeError, ValueError):
            continue
        if exec_t_f <= 0.0:
            continue
        if p.get("raw_weighted_cost") is None:
            continue
        out.append(p)
    return out


def _validate_reference(reference: Dict[str, Any]) -> Optional[str]:
    """Return ``None`` if the reference is usable, else a short reason string.

    Reflection compares validation proposals against a baseline recomputed
    from ``reference``. If that baseline is already broken (missing fields
    or non-finite values) the correlation delta is meaningless, so we skip
    the call entirely and surface a structured reason in the logs.
    """
    if not isinstance(reference, dict):
        return "reference is not a dict"
    for field_name in _REQUIRED_REFERENCE_FIELDS:
        val = reference.get(field_name)
        if val is None:
            return f"missing reference field: {field_name}"
        try:
            fval = float(val)
        except (TypeError, ValueError):
            return f"non-numeric reference field: {field_name}={val!r}"
        if not math.isfinite(fval):
            return f"non-finite reference field: {field_name}={fval}"
        if field_name == "robust_execution_time_ms" and fval <= 0.0:
            return f"non-positive reference {field_name}={fval}"
    return None


def _split_eligible(
    programs: Sequence[Dict[str, Any]], validation_fraction: float
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministic train/validation split by index (no shuffling).

    The split is deterministic so two reflections on the same top-K see the
    same validation partition — important when comparing correlation
    improvements across reflections.
    """
    n = len(programs)
    if n < 2:
        return list(programs), []
    n_val = max(1, int(round(n * max(0.0, min(1.0, validation_fraction)))))
    train = list(programs[: n - n_val])
    val = list(programs[n - n_val:])
    return train, val


def _score_correlation(
    programs: Sequence[Dict[str, Any]],
    weights: FitnessWeights,
    reference: Dict[str, Any],
) -> Optional[float]:
    """Compute Spearman ρ(recomputed_score, -execution_time_ms).

    Higher ρ = fitness ordering better matches "faster-is-better" HE runtime.
    Returns ``None`` when fewer than 2 programs are scoreable.
    """
    scores: List[float] = []
    times: List[float] = []
    for p in programs:
        s = recompute_combined_score(p, weights, reference)
        if s is None:
            continue
        t = _runtime_input(p)
        if t is None:
            continue
        scores.append(s)
        times.append(-t)  # negated so "higher-is-better" on both axes
    if len(scores) < 2:
        return None
    return spearman_rank_correlation(scores, times)


class FitnessReflectionEngine:
    """Periodic LLM-driven weight reflection with offline validation.

    Holds the current :class:`FitnessWeights` and a log of past proposals.
    """

    def __init__(
        self,
        llm_ensemble,
        config: FitnessReflectionConfig,
        initial_weights: Optional[FitnessWeights] = None,
    ) -> None:
        self.llm = llm_ensemble
        self.config = config
        self.current_weights = initial_weights or FitnessWeights()
        self.history: List[FitnessWeightProposal] = []
        self._last_fired_iteration: int = -1

    # ------------------------------------------------------------------
    # Triggering
    # ------------------------------------------------------------------

    def should_reflect(self, iteration: int, num_eligible_programs: int) -> bool:
        """Return True iff the interval gate + min-programs gate both pass.

        Uses ``_last_fired_iteration`` as a second guard so re-entering the
        same result-handler call (e.g. if two programs finish on the same
        iteration number under race conditions) cannot double-fire.
        """
        if not self.config.enabled:
            return False
        if iteration <= 0:
            return False
        if self.config.interval <= 0:
            return False
        if iteration == self._last_fired_iteration:
            return False
        if iteration % self.config.interval != 0:
            return False
        if num_eligible_programs < self.config.min_programs:
            return False
        return True

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _vet_deltas(self, deltas: Dict[str, float]) -> Tuple[Dict[str, float], str]:
        """Clamp deltas to ``max_weight_change_fraction`` and drop unknowns.

        Returns ``(vetted_deltas, rejected_reason)`` — ``rejected_reason`` is
        a short explanation string, empty if nothing was rejected.
        """
        allowed = set(FitnessWeights.adaptive_field_names())
        vetted: Dict[str, float] = {}
        rejected: List[str] = []
        current = self.current_weights.to_dict()
        frac = max(0.0, self.config.max_weight_change_fraction)
        for k, delta in deltas.items():
            if k not in allowed:
                rejected.append(f"{k}=unknown")
                continue
            limit = frac * max(abs(current.get(k, 0.0)), 1e-6)
            if abs(delta) > limit and limit > 0:
                vetted[k] = limit if delta > 0 else -limit
                rejected.append(f"{k}_clamped")
            else:
                vetted[k] = float(delta)
        return vetted, ", ".join(rejected)

    # ------------------------------------------------------------------
    # Reflection call
    # ------------------------------------------------------------------

    async def reflect_async(
        self,
        iteration: int,
        programs: Sequence[Dict[str, Any]],
        reference: Dict[str, Any],
    ) -> Optional[FitnessWeightProposal]:
        """Fire one reflection call. Returns the proposal (validated or not)
        or ``None`` on hard failure (timeout, API error, unparseable response).
        """
        if not self.config.enabled:
            return None

        bad_ref = _validate_reference(reference)
        if bad_ref is not None:
            logger.info("Fitness reflection skipped | invalid reference: %s", bad_ref)
            return None

        eligible = _filter_eligible_programs(programs)
        if len(eligible) < self.config.min_programs:
            logger.info(
                "Fitness reflection skipped | eligible=%d < min=%d",
                len(eligible), self.config.min_programs,
            )
            return None

        # Sort by combined_score descending so "top programs" is stable.
        eligible.sort(
            key=lambda p: -float(p.get("combined_score", 0.0) or 0.0)
        )
        train, val = _split_eligible(eligible, self.config.validation_fraction)
        if not val:
            val = train[:]

        user_prompt = _build_reflection_user_prompt(
            programs=eligible, reference=reference, current_weights=self.current_weights
        )

        try:
            response = await asyncio.wait_for(
                self.llm.generate_with_context(
                    system_message=_SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": user_prompt}],
                    temperature=0.2,
                    max_tokens=self.config.max_tokens,
                ),
                timeout=self.config.timeout,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "Fitness reflection timed out after %.1fs", self.config.timeout
            )
            return None
        except Exception as exc:
            logger.warning("Fitness reflection LLM call failed: %s", exc)
            return None

        reasoning, raw_deltas = _parse_reflection_response(response or "")
        vetted_deltas, rejected_reason = self._vet_deltas(raw_deltas)
        proposed_weights = self.current_weights.copy_with(vetted_deltas)

        corr_before = _score_correlation(val, self.current_weights, reference) or 0.0
        corr_after = _score_correlation(val, proposed_weights, reference) or 0.0

        validated = (
            bool(vetted_deltas)
            and (corr_after - corr_before) >= self.config.min_correlation_gain
        )
        applied = False

        proposal = FitnessWeightProposal(
            iteration=iteration,
            before_weights=self.current_weights.to_dict(),
            proposed_deltas=vetted_deltas,
            proposed_weights=proposed_weights.to_dict(),
            reasoning=reasoning,
            correlation_before=corr_before,
            correlation_after=corr_after,
            validated=validated,
            applied=False,
            # rejected_reason captures delta-level adjustments (clamping,
            # unknown-key drops). It is ORTHOGONAL to ``validated``: a
            # proposal can have clamped deltas AND still validate on the
            # held-out correlation, and vice versa. Record it either way.
            rejected_reason=rejected_reason,
            raw_response=response or "",
        )

        if validated and self.config.apply_mid_run:
            self.current_weights = proposed_weights
            applied = True
            proposal.applied = True

        self.history.append(proposal)
        self._last_fired_iteration = iteration
        logger.info(
            "Fitness reflection | iter=%d corr %.3f->%.3f validated=%s applied=%s deltas=%s",
            iteration, corr_before, corr_after, validated, applied, vetted_deltas,
        )
        return proposal

    def reflect_sync(
        self,
        iteration: int,
        programs: Sequence[Dict[str, Any]],
        reference: Dict[str, Any],
    ) -> Optional[FitnessWeightProposal]:
        """Synchronous wrapper."""
        coro = self.reflect_async(iteration, programs, reference)
        try:
            asyncio.get_running_loop()
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(asyncio.run, coro).result(timeout=self.config.timeout + 5)
        except RuntimeError:
            return asyncio.run(coro)
        except Exception as exc:
            logger.warning("Fitness reflection sync wrapper failed: %s", exc)
            return None

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "current_weights": self.current_weights.to_dict(),
            "history": [p.to_dict() for p in self.history],
            "last_fired_iteration": self._last_fired_iteration,
        }
