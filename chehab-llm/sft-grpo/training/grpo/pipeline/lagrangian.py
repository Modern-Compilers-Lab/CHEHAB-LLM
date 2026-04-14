from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LagrangianState:
    lambda_r: float = 0.7
    lambda_validity: float = 0.2
    lambda_format: float = 0.1


@dataclass(frozen=True)
class LagrangianConfig:
    lr: float = 0.01
    validity_threshold: float = 0.05
    format_threshold: float = 0.01
    lambda_max: float = 0.5


def normalize_lambdas(state: LagrangianState) -> LagrangianState:
    total = state.lambda_r + state.lambda_validity + state.lambda_format
    if total <= 0:
        return LagrangianState(lambda_r=1.0, lambda_validity=0.0, lambda_format=0.0)
    state.lambda_r /= total
    state.lambda_validity /= total
    state.lambda_format /= total
    return state


def update_lagrangian(
    state: LagrangianState,
    obs_invalid_rate: float,
    obs_format_rate: float,
    config: LagrangianConfig,
) -> LagrangianState:
    # Keep the main reward weight fixed before normalization.
    # (After normalization it will no longer be 1.0, but it remains the stable baseline.)
    state.lambda_r = 1.0
    # Clamp dual variables to lambda_max so the penalty terms can never starve
    # the improvement signal post-normalization.
    state.lambda_validity = min(
        config.lambda_max,
        max(
            0.0,
            state.lambda_validity + config.lr * (obs_invalid_rate - config.validity_threshold),
        ),
    )
    state.lambda_format = min(
        config.lambda_max,
        max(
            0.0,
            state.lambda_format + config.lr * (obs_format_rate - config.format_threshold),
        ),
    )
    return normalize_lambdas(state)
