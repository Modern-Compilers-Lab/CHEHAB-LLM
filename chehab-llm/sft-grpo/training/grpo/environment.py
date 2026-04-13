"""RL-oriented environment wrapper around expression utilities."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Callable, Dict, Optional

try:
    from . import expr_utils as _expr
except ImportError:  # Support running as a script.
    try:
        _expr = import_module("training.grpo.expr_utils")
    except ImportError:
        repo_root = Path(__file__).resolve().parents[2]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        _expr = import_module("training.grpo.expr_utils")

CostWeights = _expr.CostWeights
ExprNode = _expr.ExprNode
RewriteAction = _expr.RewriteAction
RewriteState = _expr.RewriteState

apply_action = _expr.apply_action
compute_cost = _expr.compute_cost
expression_from_root = _expr.expression_from_root
format_available_actions = _expr.format_available_actions
format_available_actions_for_state = _expr.format_available_actions_for_state
format_available_actions_block = _expr.format_available_actions_block
format_available_actions_block_for_state = _expr.format_available_actions_block_for_state
list_applicable_actions = _expr.list_applicable_actions
list_applicable_actions_for_state = _expr.list_applicable_actions_for_state
parse_state = _expr.parse_state
state_from_root = _expr.state_from_root


@dataclass(frozen=True)
class StepResult:
    state: RewriteState
    expression: str
    reward: float
    done: bool
    info: Dict[str, object]


class GRPOEnvironment:
    """Stateful rewrite environment with reward/cost tracking."""

    def __init__(
        self,
        *,
        cost_weights: Optional[CostWeights] = None,
        max_steps: Optional[int] = None,
        stop_on_invalid: bool = True,
        stop_on_noop: bool = True,
        reward_fn: Optional[Callable[..., float]] = None,
    ) -> None:
        self.cost_weights = cost_weights or CostWeights()
        self.max_steps = max_steps
        self.stop_on_invalid = stop_on_invalid
        self.stop_on_noop = stop_on_noop
        self.reward_fn = reward_fn
        self.current_expr: Optional[str] = None
        self.state: Optional[RewriteState] = None
        self.steps = 0

    def reset(self, expression: str) -> RewriteState:
        state = parse_state(expression)
        if state is None:
            raise ValueError("Failed to parse expression")
        self.current_expr = expression
        self.state = state
        self.steps = 0
        return state

    def available_actions(self):
        if self.state is None:
            raise ValueError("Environment has not been reset")
        return list_applicable_actions_for_state(self.state)

    def _should_stop(self, *, applied: bool, new_expr: str) -> bool:
        if self.max_steps is not None and self.steps >= self.max_steps:
            return True
        if self.stop_on_invalid and not applied:
            return True
        if self.stop_on_noop and self.current_expr is not None and new_expr == self.current_expr:
            return True
        return False

    def step(self, action: RewriteAction) -> StepResult:
        if self.state is None or self.current_expr is None:
            raise ValueError("Environment has not been reset")

        before_cost = compute_cost(self.state.root, self.cost_weights)
        new_root, applied = apply_action(self.state, action)
        self.steps += 1

        info: Dict[str, object] = {
            "applied": applied,
            "before_cost": before_cost,
            "action": action,
        }

        if not applied or new_root is None:
            done = self._should_stop(applied=False, new_expr=self.current_expr)
            reward = 0.0
            info["after_cost"] = before_cost
            return StepResult(self.state, self.current_expr, reward, done, info)

        new_expr = expression_from_root(new_root)
        new_state = state_from_root(new_root, expression=new_expr)
        after_cost = compute_cost(new_state.root, self.cost_weights)

        if self.reward_fn is None:
            improvement = max(0.0, (before_cost - after_cost) / max(1.0, before_cost))
            reward = improvement
        else:
            reward = float(
                self.reward_fn(
                    before_cost=before_cost,
                    after_cost=after_cost,
                    applied=applied,
                    action=action,
                    state=self.state,
                    new_state=new_state,
                )
            )

        info["after_cost"] = after_cost
        done = self._should_stop(applied=True, new_expr=new_expr)

        self.state = new_state
        self.current_expr = new_expr
        return StepResult(new_state, new_expr, reward, done, info)


__all__ = [
    "CostWeights",
    "ExprNode",
    "RewriteAction",
    "RewriteState",
    "StepResult",
    "GRPOEnvironment",
    "apply_action",
    "compute_cost",
    "expression_from_root",
    "format_available_actions",
    "format_available_actions_for_state",
    "format_available_actions_block",
    "format_available_actions_block_for_state",
    "list_applicable_actions",
    "list_applicable_actions_for_state",
    "parse_state",
    "state_from_root",
]
