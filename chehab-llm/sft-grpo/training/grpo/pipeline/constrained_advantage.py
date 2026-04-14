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
except ImportError:  # Supports running with training/grpo on PYTHONPATH.
    import rewards as rewards_mod
    from environment import GRPOEnvironment
    from prompting_config import resolve_action_mode
    from pipeline.lagrangian import LagrangianConfig, LagrangianState, update_lagrangian
    from pipeline.reward_model import RewardComponent, ScalarizedRewardConfig, scalarized_advantage


@dataclass(frozen=True)
class ConstrainedAdvantageConfig:
    group_size: int
    lagrangian: LagrangianConfig = field(default_factory=LagrangianConfig)
    lagrangian_state: LagrangianState = field(default_factory=LagrangianState)


@dataclass
class _LagrangianContext:
    state: LagrangianState
    config: LagrangianConfig
    pending_obs: Optional[Tuple[float, float]] = None
    pending_obs_step: Optional[int] = None
    last_applied_step: Optional[int] = None

    def record_obs(self, *, trainer_state: Any, obs_invalid_rate: float, obs_format_rate: float) -> None:
        if trainer_state is None:
            return
        self.pending_obs = (float(obs_invalid_rate), float(obs_format_rate))
        # Note: trainer_state.global_step is the step *before* the optimizer update.
        self.pending_obs_step = int(getattr(trainer_state, "global_step", 0))

    def maybe_apply_pending(self, *, trainer_state: Any) -> None:
        # Fallback path when callbacks aren't wired: apply the previous step's update
        # at the start of the next reward computation (one-step delayed).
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
        # In HF Trainer, global_step is incremented after the optimizer step.
        # Apply the Lagrangian update exactly once for the completed step.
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


class ConstrainedLagrangianCallback(TrainerCallback):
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
        f"Got expressions={len(exprs)}, completions={n_completions}, group_size={group_size}, prompts={n_prompts}."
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


_NOOP_PENALTY: float = -0.05


def _action_and_improvement(
    expression: Optional[str],
    completion_text: str,
    *,
    action_mode: str,
    action_candidates: Optional[Sequence[Dict[str, object]]] = None,
) -> Tuple[bool, float]:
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
        env.reset(expression)
    except Exception:
        return False, 0.0

    result = env.step(action)
    applied = bool(result.info.get("applied"))
    if not applied:
        return False, 0.0

    before_cost = float(result.info.get("before_cost", 0.0))
    after_cost = float(result.info.get("after_cost", before_cost))
    raw = (before_cost - after_cost) / max(1.0, before_cost)
    # Terminal-style shaping: an applied rewrite that did not change cost is a
    # wasted step. Penalize it so the policy learns "don't act if you can't
    # improve" — this is the per-decision proxy for an episode-level cost-delta
    # reward (training is single-step, so we cannot credit a multi-step return).
    if abs(raw) < 1e-6:
        return True, _NOOP_PENALTY
    improvement = max(-1.0, min(1.0, raw))
    return True, float(improvement)


def _extract_action_index(text: str, *, action_mode: str) -> Optional[int]:
    if action_mode != "indexed":
        return None
    return rewards_mod.parse_action_index(text)


def _diversity_bonus(
    action_indices: Sequence[Optional[int]],
    *,
    weight: float = 0.1,
) -> List[float]:
    """Per-rollout novelty bonus: rarer actions in the group get higher reward.

    Bonus = weight * (1 - count_of_my_action / group_size).
    Identical groups produce a flat bonus that z-scoring will wipe out (no harm
    done); diverse groups give the rare picks a real edge, so the policy learns
    to break out of the SFT prior's action collapse.
    """
    n = len(action_indices)
    if n == 0:
        return []
    counts: Dict[Any, int] = {}
    for idx in action_indices:
        counts[idx] = counts.get(idx, 0) + 1
    return [weight * (1.0 - counts[idx] / n) for idx in action_indices]


def build_constrained_reward_fn(
    config: ConstrainedAdvantageConfig,
    *,
    _ctx: Optional[_LagrangianContext] = None,
) -> Callable[[Iterable[str], Sequence[Any]], List[float]]:
    """
    Build a TRL-compatible reward function that returns *scalarized advantages*:

    - Per prompt-group of `group_size`, normalize each component separately (z-score).
    - Combine with Lagrange weights (lambda_r / lambda_validity / lambda_format).
    - Update Lagrange multipliers once per *optimizer* step (one-step delayed) using
      observed violation rates vs thresholds.
    """

    if config.group_size <= 0:
        raise ValueError(f"group_size must be positive (got {config.group_size}).")

    ctx = _ctx or _LagrangianContext(state=config.lagrangian_state, config=config.lagrangian)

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
        # Apply the Lagrangian update for the previous step (callback path clears pending,
        # otherwise this is a one-step-delayed fallback).
        ctx.maybe_apply_pending(trainer_state=trainer_state)

        if not completions:
            return []

        action_mode = resolve_action_mode()
        completion_texts = [rewards_mod._completion_to_text(c) for c in completions]  # type: ignore[attr-defined]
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
        for expr, text, candidates in zip(aligned_exprs, completion_texts, aligned_candidates):
            fmt_violation = _format_violation(text, action_mode=action_mode)
            valid = False
            improvement = 0.0
            validity_violation = 0.0
            if action_mode == "indexed" and fmt_violation > 0.0:
                # In indexed mode, "format" means "Action: <index>" is present.
                # Don't also count this as a validity violation; validity should measure
                # invalid / non-applicable actions *given a correctly formatted output*.
                # Floor improvement to -1.0 so format-broken rollouts cannot outrank
                # valid-but-cost-increasing rollouts after independent z-scoring.
                validity_violation = 0.0
                improvement = -1.0
            else:
                valid, improvement = _action_and_improvement(
                    expr,
                    text,
                    action_mode=action_mode,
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
            action_indices.append(_extract_action_index(text, action_mode=action_mode))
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
            # Per-group novelty bonus: rare action picks get a bonus on
            # cost_improvement before z-scoring, so the policy is rewarded for
            # diversifying away from the SFT prior's collapsed action.
            bonuses = _diversity_bonus(group_indices)
            boosted = [
                RewardComponent(
                    cost_improvement=float(c.cost_improvement + b),
                    validity_violation=c.validity_violation,
                    format_violation=c.format_violation,
                )
                for c, b in zip(group, bonuses)
            ]
            advantages[start : start + config.group_size] = scalarized_advantage(boosted, scalar_cfg)

        # Record obs rates for step-end Lagrangian update (after optimizer step).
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

        return advantages.astype(np.float32).tolist()

    return reward_fn


def build_constrained_reward_fn_and_callback(
    config: ConstrainedAdvantageConfig,
) -> Tuple[Callable[[Iterable[str], Sequence[Any]], List[float]], ConstrainedLagrangianCallback]:
    if config.group_size <= 0:
        raise ValueError(f"group_size must be positive (got {config.group_size}).")
    ctx = _LagrangianContext(state=config.lagrangian_state, config=config.lagrangian)

    reward_fn = build_constrained_reward_fn(config, _ctx=ctx)
    return reward_fn, ConstrainedLagrangianCallback(ctx)


__all__ = [
    "ConstrainedAdvantageConfig",
    "build_constrained_reward_fn",
    "build_constrained_reward_fn_and_callback",
    "ConstrainedLagrangianCallback",
]
