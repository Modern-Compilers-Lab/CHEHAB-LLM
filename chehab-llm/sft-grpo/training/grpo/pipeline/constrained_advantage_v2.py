"""Constrained advantage reward — v2, structural (Option 5a).

Drop-in replacement for ``constrained_advantage`` with an
fhe-evolve-inspired structural reward that combines cost,
multiplicative depth, rotation count, and vectorization ratio,
instead of using the opt-loop cost alone.

Motivation
==========

The v1 (:mod:`constrained_advantage`) reward uses the opt-loop
`weighted_cost` only:

    improvement = clip(-1, 1, (before_cost - after_cost) / max(1, before_cost))

Post-hoc analysis of the v1 GRPO nocod policy against real HE
execution showed that the opt-loop cost is *anti-correlated* with
actual HE time on several benchmark families:

    * hamming_dist : cost "regressed" (+16%) but HE time -75%  (big win)
    * max, sort    : cost "regressed" but HE time -45%         (big win)
    * box_blur     : cost "improved" but HE time +40%          (loss)
    * roberts_cross: cost neutral but HE time +35%             (loss)

The mismatch comes from weights that don't prioritize the FHE-specific
bottlenecks (multiplicative depth, rotation count, vectorization).
fhe-evolve's fitness function combines these structural signals into
a composite score; this module implements the same idea as the per-step
reward for GRPO.

The Lagrangian layer, validity/format floors, diversity bonus, and
z-scoring are all inherited unchanged from v1 — only the
``cost_improvement`` component of ``RewardComponent`` is redefined to
be a weighted combination of structural deltas.

Weights (tunable via ``StructuralRewardWeights``):

    w_cost       = 0.3   # normalized Δ weighted-cost
    w_mul_depth  = 0.4   # normalized Δ multiplicative depth
    w_rotations  = 0.2   # normalized Δ rotation count
    w_vec_ratio  = 0.1   # absolute Δ vectorization ratio (already in [-1, 1])

The four weights sum to 1.0 by default so the resulting improvement
stays in the same magnitude range as v1, keeping z-scores comparable
and allowing the existing Lagrangian dual dynamics to tune without
re-tuning its lr/thresholds.

Configuration knob
==================

``ConstrainedAdvantageConfigV2`` extends ``ConstrainedAdvantageConfig``
with an additional ``structural_weights`` field. Selecting this
reward version in ``train.py`` is done via ``--reward_version v2_structural``;
v1 remains the default and its code path is untouched.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    from transformers.trainer_callback import TrainerCallback
except Exception:  # Optional in local/unit-test environments.
    class TrainerCallback:  # type: ignore[no-redef]
        @staticmethod
        def _noop_event(args=None, state=None, control=None, **kwargs):
            return control

        def __getattr__(self, name: str):
            if name.startswith("on_"):
                return self._noop_event
            raise AttributeError(name)

try:
    from .. import rewards as rewards_mod
    from ..environment import GRPOEnvironment
    from ..prompting_config import resolve_action_mode
    from .lagrangian import LagrangianConfig, LagrangianState, update_lagrangian
    from .reward_model import RewardComponent, ScalarizedRewardConfig, scalarized_advantage
    from .expr_metrics import structural_metrics
except ImportError:  # Supports running with training/grpo on PYTHONPATH.
    import rewards as rewards_mod
    from environment import GRPOEnvironment
    from prompting_config import resolve_action_mode
    from pipeline.lagrangian import LagrangianConfig, LagrangianState, update_lagrangian
    from pipeline.reward_model import RewardComponent, ScalarizedRewardConfig, scalarized_advantage
    from pipeline.expr_metrics import structural_metrics


# ---------------------------------------------------------------------------
# Structural reward weights (Option 5a — fhe-evolve inspired)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StructuralRewardWeights:
    """Weights for combining per-action structural deltas into a single
    ``cost_improvement`` scalar that the downstream z-score +
    Lagrangian pipeline can consume unchanged.

    Each delta is clamped to ``[-1, +1]`` before weighting so a single
    pathological rewrite (e.g., mul_depth exploding from 2 → 200)
    cannot dominate the advantage and destabilize training the way
    unclamped outliers have in past runs.

    Defaults follow the initial guess from the v2 design discussion:
    mul_depth gets the largest share because it's the dominant HE-time
    driver, rotations are second, weighted_cost third, vectorization
    ratio fourth (small because it's already bounded in [0, 1]).
    """
    w_cost: float = 0.3
    w_mul_depth: float = 0.4
    w_rotations: float = 0.2
    w_vec_ratio: float = 0.1

    # No-op penalty (applied when the rewrite was valid but all
    # structural metrics are unchanged — wasted step).
    noop_penalty: float = -0.05

    # Clamp individual per-metric deltas to this range before weighting.
    clip_lo: float = -1.0
    clip_hi: float = 1.0


@dataclass(frozen=True)
class ConstrainedAdvantageConfigV2:
    """Config for the v2 structural reward.

    Mirrors v1's ``ConstrainedAdvantageConfig`` so train.py can swap
    one for the other without changing its Lagrangian setup code.
    """
    group_size: int
    lagrangian: LagrangianConfig = field(default_factory=LagrangianConfig)
    lagrangian_state: LagrangianState = field(default_factory=LagrangianState)
    structural_weights: StructuralRewardWeights = field(
        default_factory=StructuralRewardWeights
    )


# ---------------------------------------------------------------------------
# Lagrangian plumbing — IDENTICAL to v1 (copied so v2 is standalone)
# ---------------------------------------------------------------------------

@dataclass
class _LagrangianContext:
    state: LagrangianState
    config: LagrangianConfig
    pending_obs: Optional[Tuple[float, float]] = None
    pending_obs_step: Optional[int] = None
    last_applied_step: Optional[int] = None

    def record_obs(
        self,
        *,
        trainer_state: Any,
        obs_invalid_rate: float,
        obs_format_rate: float,
    ) -> None:
        if trainer_state is None:
            return
        self.pending_obs = (float(obs_invalid_rate), float(obs_format_rate))
        self.pending_obs_step = int(getattr(trainer_state, "global_step", 0))

    def maybe_apply_pending(self, *, trainer_state: Any) -> None:
        if trainer_state is None or self.pending_obs is None or self.pending_obs_step is None:
            return
        global_step = int(getattr(trainer_state, "global_step", 0))
        if global_step <= self.pending_obs_step:
            return
        if self.last_applied_step == global_step:
            return
        obs_invalid_rate, obs_format_rate = self.pending_obs
        self.state = update_lagrangian(
            self.state,
            obs_invalid_rate=float(obs_invalid_rate),
            obs_format_rate=float(obs_format_rate),
            config=self.config,
        )
        self.last_applied_step = global_step
        self.pending_obs = None
        self.pending_obs_step = None

    def step_end(self, *, trainer_state: Any) -> None:
        if trainer_state is None or self.pending_obs is None or self.pending_obs_step is None:
            return
        global_step = int(getattr(trainer_state, "global_step", 0))
        if global_step != self.pending_obs_step + 1:
            return
        if self.last_applied_step == global_step:
            return
        obs_invalid_rate, obs_format_rate = self.pending_obs
        self.state = update_lagrangian(
            self.state,
            obs_invalid_rate=float(obs_invalid_rate),
            obs_format_rate=float(obs_format_rate),
            config=self.config,
        )
        self.last_applied_step = global_step
        self.pending_obs = None
        self.pending_obs_step = None


class ConstrainedLagrangianCallbackV2(TrainerCallback):
    def __init__(self, ctx: _LagrangianContext) -> None:
        self._ctx = ctx

    @staticmethod
    def _noop_event(args=None, state=None, control=None, **kwargs):
        return control

    def __getattr__(self, name: str):
        if name.startswith("on_"):
            return self._noop_event
        raise AttributeError(name)

    def on_step_end(self, args, state, control, **kwargs):
        self._ctx.step_end(trainer_state=state)
        return control


# ---------------------------------------------------------------------------
# Alignment helpers — IDENTICAL to v1 (copied so v2 is standalone)
# ---------------------------------------------------------------------------

def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _align_expressions(
    expressions: Any,
    *,
    n_completions: int,
    group_size: int,
    n_prompts: Optional[int],
) -> List[Optional[str]]:
    exprs = _as_list(expressions)
    if not exprs:
        raise ValueError(
            "Constrained reward function expects an 'expression' column in the dataset "
            "(or a compatible alias like 'expressions')."
        )

    if len(exprs) == n_completions:
        return [None if e is None else str(e) for e in exprs]

    if n_prompts is not None and len(exprs) == n_prompts and n_completions == n_prompts * group_size:
        expanded: List[Optional[str]] = []
        for expr in exprs:
            expanded.extend([None if expr is None else str(expr)] * group_size)
        return expanded

    if len(exprs) * group_size == n_completions:
        expanded = []
        for expr in exprs:
            expanded.extend([None if expr is None else str(expr)] * group_size)
        return expanded

    raise ValueError(
        "Unable to align 'expression' values with completions. "
        f"Got expressions={len(exprs)}, completions={n_completions}, "
        f"group_size={group_size}, prompts={n_prompts}."
    )


def _align_action_candidates(
    action_candidates: Any,
    *,
    n_completions: int,
    group_size: int,
    n_prompts: Optional[int],
) -> List[Optional[Sequence[Dict[str, object]]]]:
    if action_candidates is None:
        return [None for _ in range(n_completions)]

    candidates = _as_list(action_candidates)
    if not candidates:
        return [None for _ in range(n_completions)]

    if len(candidates) == n_completions:
        return [None if c is None else c for c in candidates]

    if n_prompts is not None and len(candidates) == n_prompts and n_completions == n_prompts * group_size:
        expanded: List[Optional[Sequence[Dict[str, object]]]] = []
        for cand in candidates:
            expanded.extend([None if cand is None else cand] * group_size)
        return expanded

    if len(candidates) * group_size == n_completions:
        expanded = []
        for cand in candidates:
            expanded.extend([None if cand is None else cand] * group_size)
        return expanded

    return [None for _ in range(n_completions)]


def _format_violation(completion_text: str, *, action_mode: str) -> float:
    if action_mode == "indexed":
        has_action = rewards_mod.parse_action_index(completion_text) is not None
        return 0.0 if has_action else 1.0

    has_think = "<think>" in completion_text and "</think>" in completion_text
    has_json_fence = (
        "```json" in completion_text and "```" in completion_text.split("```json")[-1]
    )
    return 0.0 if (has_think and has_json_fence) else 1.0


# ---------------------------------------------------------------------------
# Structural improvement — the core v2 change
# ---------------------------------------------------------------------------

def _structural_improvement(
    before_metrics: Dict[str, float],
    after_metrics: Dict[str, float],
    weights: StructuralRewardWeights,
) -> float:
    """Combine per-metric deltas into a single scalar in ``[-1, 1]``.

    Each metric contributes a *normalized improvement* (higher is
    better — i.e. reduction for cost/depth/rotations, increase for
    vec_ratio). Per-metric deltas are individually clamped to
    ``[clip_lo, clip_hi]`` to prevent a single exploded metric from
    dominating the weighted sum; the final weighted sum is clamped
    again to the same range so it's directly comparable to v1's
    ``improvement`` in z-score / Lagrangian downstream.

    Returns ``weights.noop_penalty`` when every per-metric delta is
    effectively zero (within 1e-9) — applied to a valid-but-wasteful
    rewrite, same treatment as v1.
    """
    # Proportional improvements for metrics where lower = better.
    # Guard each denominator with max(1, x) so a "before" value of 0
    # (trivial expression or already-minimal) doesn't blow up.
    cost_before = before_metrics["weighted_cost"]
    cost_after = after_metrics["weighted_cost"]
    cost_imp = (cost_before - cost_after) / max(1.0, cost_before)

    md_before = before_metrics["mul_depth"]
    md_after = after_metrics["mul_depth"]
    md_imp = (md_before - md_after) / max(1.0, float(md_before))

    rot_before = before_metrics["rotation_count"]
    rot_after = after_metrics["rotation_count"]
    if rot_before > 0:
        rot_imp = (rot_before - rot_after) / rot_before
    elif rot_after > 0:
        # Went from 0 rotations to >0 — strictly bad.
        rot_imp = -1.0
    else:
        rot_imp = 0.0

    # vectorization_ratio is already in [0, 1]; delta is already a
    # directly-usable "improvement" value in [-1, 1].
    vec_before = before_metrics["vectorization_ratio"]
    vec_after = after_metrics["vectorization_ratio"]
    vec_imp = vec_after - vec_before

    # Clamp each component independently BEFORE weighting — prevents
    # a single outlier (e.g. md went 0 → 1000 somehow) from swamping
    # everything else.
    lo, hi = weights.clip_lo, weights.clip_hi
    cost_imp = max(lo, min(hi, cost_imp))
    md_imp   = max(lo, min(hi, md_imp))
    rot_imp  = max(lo, min(hi, rot_imp))
    vec_imp  = max(lo, min(hi, vec_imp))

    # Weighted sum. Weights default to sum-to-1.0 so the result stays
    # in [-1, +1] naturally, but we clamp explicitly for robustness to
    # user-tuned weights that don't sum to 1.
    combined = (
        weights.w_cost       * cost_imp +
        weights.w_mul_depth  * md_imp   +
        weights.w_rotations  * rot_imp  +
        weights.w_vec_ratio  * vec_imp
    )
    combined = max(lo, min(hi, combined))

    # No-op gate: if the rewrite changed *nothing* structurally, apply
    # the penalty (same role as v1's ``_NOOP_PENALTY`` for invisible
    # rewrites). Any individual non-zero component exits this branch.
    if (
        abs(cost_imp)  < 1e-9 and
        abs(md_imp)   < 1e-9 and
        abs(rot_imp)  < 1e-9 and
        abs(vec_imp)  < 1e-9
    ):
        return float(weights.noop_penalty)

    return float(combined)


def _action_and_structural_improvement(
    expression: Optional[str],
    completion_text: str,
    *,
    action_mode: str,
    structural_weights: StructuralRewardWeights,
    action_candidates: Optional[Sequence[Dict[str, object]]] = None,
) -> Tuple[bool, float]:
    """Parse the completion, apply its action, return ``(valid, improvement)``.

    Same contract as v1's ``_action_and_improvement`` — the caller
    gates the improvement signal on validity and floors invalid
    rollouts to -1.0. The only difference is that ``improvement`` here
    is the structural weighted combo instead of the cost-only delta.
    """
    if not expression:
        return False, 0.0

    if action_mode == "indexed":
        idx = rewards_mod.parse_action_index(completion_text)
        action = rewards_mod._action_from_index(  # type: ignore[attr-defined]
            expression,
            idx,
            action_candidates=action_candidates,
        )
    else:
        pred = rewards_mod.extract_json_block(completion_text)
        action = rewards_mod._action_from_prediction(pred)  # type: ignore[attr-defined]

    if action is None:
        return False, 0.0

    try:
        env = GRPOEnvironment(
            cost_weights=rewards_mod.RewardWeights().cost_weights,
            max_steps=1,
            stop_on_invalid=False,
            stop_on_noop=False,
        )
        before_state = env.reset(expression)
    except Exception:
        return False, 0.0

    # Before-state structural metrics (computed on the pre-action root).
    before_metrics = structural_metrics(
        before_state.root,
        weights=env.cost_weights,
    )

    result = env.step(action)
    applied = bool(result.info.get("applied"))
    if not applied:
        return False, 0.0

    # After-state structural metrics — ``result.state`` is the new
    # RewriteState returned by env.step (see environment.py:137).
    after_metrics = structural_metrics(
        result.state.root,
        weights=env.cost_weights,
    )

    improvement = _structural_improvement(
        before_metrics,
        after_metrics,
        structural_weights,
    )
    return True, improvement


def _extract_action_index(text: str, *, action_mode: str) -> Optional[int]:
    if action_mode != "indexed":
        return None
    return rewards_mod.parse_action_index(text)


def _diversity_bonus(
    action_indices: Sequence[Optional[int]],
    *,
    weight: float = 0.1,
) -> List[float]:
    """Per-rollout novelty bonus — same as v1."""
    n = len(action_indices)
    if n == 0:
        return []
    counts: Dict[Any, int] = {}
    for idx in action_indices:
        counts[idx] = counts.get(idx, 0) + 1
    return [weight * (1.0 - counts[idx] / n) for idx in action_indices]


# ---------------------------------------------------------------------------
# Main factory — drop-in replacement for v1's build_constrained_reward_fn
# ---------------------------------------------------------------------------

def build_constrained_reward_fn_v2(
    config: ConstrainedAdvantageConfigV2,
    *,
    _ctx: Optional[_LagrangianContext] = None,
) -> Callable[[Iterable[str], Sequence[Any]], List[float]]:
    """Same interface as v1's ``build_constrained_reward_fn``.

    Returns a TRL-compatible reward function that emits scalarized
    advantages:

      1. Per rollout, parse its ``Action: N`` output → apply the
         rewrite → compute structural metrics on both before- and
         after-state → combine into a weighted improvement scalar.
      2. Per prompt-group, z-score the improvement / validity /
         format components independently.
      3. Combine via Lagrange-weighted sum
         (``λ_r·z(imp) − λ_v·z(valid) − λ_f·z(fmt)``).
      4. Update Lagrange multipliers once per optimizer step via the
         callback ctx (one-step-delayed fallback if the callback isn't
         wired).

    Only the per-rollout improvement signal changes between v1 and
    v2; everything else — validity/format floors, no-op penalty,
    diversity bonus, z-score, Lagrangian — is preserved.
    """

    if config.group_size <= 0:
        raise ValueError(f"group_size must be positive (got {config.group_size}).")

    ctx = _ctx or _LagrangianContext(state=config.lagrangian_state, config=config.lagrangian)
    structural_weights = config.structural_weights

    def _maybe_allreduce_mean(sum_value: float, count: int) -> float:
        try:
            import torch
            import torch.distributed as dist

            if count <= 0 or not dist.is_available() or not dist.is_initialized():
                return 0.0 if count <= 0 else sum_value / float(count)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            tensor = torch.tensor([sum_value, float(count)], dtype=torch.float32, device=device)
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            total_sum = float(tensor[0].item())
            total_count = float(tensor[1].item())
            if total_count <= 0:
                return 0.0
            return total_sum / total_count
        except Exception:
            return 0.0 if count <= 0 else sum_value / float(count)

    def reward_fn(
        prompts: Iterable[str],
        completions: Sequence[Any],
        trainer_state: Any = None,
        **kwargs,
    ) -> List[float]:
        ctx.maybe_apply_pending(trainer_state=trainer_state)

        if not completions:
            return []

        action_mode = resolve_action_mode()
        completion_texts = [
            rewards_mod._completion_to_text(c)  # type: ignore[attr-defined]
            for c in completions
        ]
        n = len(completion_texts)
        if n % config.group_size != 0:
            raise ValueError(
                "Expected number of completions to be divisible by group_size. "
                f"Got completions={n}, group_size={config.group_size}."
            )

        expressions = kwargs.get("expression") or kwargs.get("expressions")
        action_candidates = (
            kwargs.get("action_candidates")
            or kwargs.get("action_candidate")
            or kwargs.get("available_actions")
        )
        prompts_list = list(prompts) if not isinstance(prompts, list) else prompts
        aligned_exprs = _align_expressions(
            expressions,
            n_completions=n,
            group_size=config.group_size,
            n_prompts=len(prompts_list) if prompts_list else None,
        )
        aligned_candidates = _align_action_candidates(
            action_candidates,
            n_completions=n,
            group_size=config.group_size,
            n_prompts=len(prompts_list) if prompts_list else None,
        )

        components: List[RewardComponent] = []
        action_indices: List[Optional[int]] = []
        invalid_sum = 0.0
        format_sum = 0.0
        for expr, text, candidates in zip(
            aligned_exprs, completion_texts, aligned_candidates
        ):
            fmt_violation = _format_violation(text, action_mode=action_mode)
            valid = False
            improvement = 0.0
            validity_violation = 0.0
            if action_mode == "indexed" and fmt_violation > 0.0:
                # Same treatment as v1: format-broken indexed rollouts
                # are floored to -1.0 so they cannot outrank
                # valid-but-cost-increasing rollouts after independent
                # z-scoring of validity vs improvement.
                validity_violation = 0.0
                improvement = -1.0
            else:
                valid, improvement = _action_and_structural_improvement(
                    expr,
                    text,
                    action_mode=action_mode,
                    structural_weights=structural_weights,
                    action_candidates=candidates,
                )
                validity_violation = 0.0 if valid else 1.0
                if validity_violation:
                    improvement = -1.0
            components.append(
                RewardComponent(
                    cost_improvement=float(improvement),
                    validity_violation=float(validity_violation),
                    format_violation=float(fmt_violation),
                )
            )
            action_indices.append(
                _extract_action_index(text, action_mode=action_mode)
            )
            invalid_sum += float(validity_violation)
            format_sum += float(fmt_violation)

        obs_invalid_rate = _maybe_allreduce_mean(invalid_sum, len(components))
        obs_format_rate = _maybe_allreduce_mean(format_sum, len(components))

        scalar_cfg = ScalarizedRewardConfig(
            lambda_r=float(ctx.state.lambda_r),
            lambda_validity=float(ctx.state.lambda_validity),
            lambda_format=float(ctx.state.lambda_format),
        )

        advantages = np.zeros((n,), dtype=np.float32)
        for start in range(0, n, config.group_size):
            group = components[start : start + config.group_size]
            group_indices = action_indices[start : start + config.group_size]
            bonuses = _diversity_bonus(group_indices)
            boosted = [
                RewardComponent(
                    cost_improvement=float(c.cost_improvement + b),
                    validity_violation=c.validity_violation,
                    format_violation=c.format_violation,
                )
                for c, b in zip(group, bonuses)
            ]
            advantages[start : start + config.group_size] = scalarized_advantage(
                boosted, scalar_cfg
            )

        ctx.record_obs(
            trainer_state=trainer_state,
            obs_invalid_rate=float(obs_invalid_rate),
            obs_format_rate=float(obs_format_rate),
        )

        log_extra = kwargs.get("log_extra")
        if callable(log_extra):
            log_extra("lagrangian/obs_invalid_rate", float(obs_invalid_rate))
            log_extra("lagrangian/obs_format_rate", float(obs_format_rate))
            log_extra("lagrangian/lambda_r", float(ctx.state.lambda_r))
            log_extra("lagrangian/lambda_validity", float(ctx.state.lambda_validity))
            log_extra("lagrangian/lambda_format", float(ctx.state.lambda_format))
            # v2-specific telemetry: mean per-metric weight contribution
            log_extra("structural/w_cost", float(structural_weights.w_cost))
            log_extra("structural/w_mul_depth", float(structural_weights.w_mul_depth))
            log_extra("structural/w_rotations", float(structural_weights.w_rotations))
            log_extra("structural/w_vec_ratio", float(structural_weights.w_vec_ratio))

        return advantages.astype(np.float32).tolist()

    return reward_fn


def build_constrained_reward_fn_and_callback_v2(
    config: ConstrainedAdvantageConfigV2,
) -> Tuple[
    Callable[[Iterable[str], Sequence[Any]], List[float]],
    ConstrainedLagrangianCallbackV2,
]:
    if config.group_size <= 0:
        raise ValueError(f"group_size must be positive (got {config.group_size}).")
    ctx = _LagrangianContext(state=config.lagrangian_state, config=config.lagrangian)

    reward_fn = build_constrained_reward_fn_v2(config, _ctx=ctx)
    return reward_fn, ConstrainedLagrangianCallbackV2(ctx)


__all__ = [
    "StructuralRewardWeights",
    "ConstrainedAdvantageConfigV2",
    "ConstrainedLagrangianCallbackV2",
    "build_constrained_reward_fn_v2",
    "build_constrained_reward_fn_and_callback_v2",
]
