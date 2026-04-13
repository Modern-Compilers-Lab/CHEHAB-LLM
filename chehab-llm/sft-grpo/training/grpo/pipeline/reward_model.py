from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np


@dataclass(frozen=True)
class RewardComponent:
    cost_improvement: float
    validity_violation: float
    format_violation: float


@dataclass(frozen=True)
class ScalarizedRewardConfig:
    lambda_r: float = 0.7
    lambda_validity: float = 0.2
    lambda_format: float = 0.1


def _zscore(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    std = values.std()
    if std < 1e-8:
        return np.zeros_like(values)
    return (values - values.mean()) / (std + 1e-8)


def scalarized_advantage(
    components: Sequence[RewardComponent],
    config: ScalarizedRewardConfig,
) -> np.ndarray:
    if not components:
        return np.asarray([], dtype=np.float32)

    improvements = np.asarray([c.cost_improvement for c in components], dtype=np.float32)
    validity = np.asarray([c.validity_violation for c in components], dtype=np.float32)
    fmt = np.asarray([c.format_violation for c in components], dtype=np.float32)

    z_impr = _zscore(improvements)
    z_valid = _zscore(validity)
    z_fmt = _zscore(fmt)

    return (
        config.lambda_r * z_impr
        - config.lambda_validity * z_valid
        - config.lambda_format * z_fmt
    )


def group_reward_std(group_rewards: Sequence[Sequence[float]]) -> List[float]:
    stds: List[float] = []
    for group in group_rewards:
        arr = np.asarray(list(group), dtype=np.float32)
        if arr.size == 0:
            stds.append(0.0)
        else:
            stds.append(float(arr.std()))
    return stds


def summarize_components(components: Sequence[RewardComponent]) -> Dict[str, float]:
    if not components:
        return {
            "count": 0.0,
            "avg_cost_improvement": 0.0,
            "invalid_rate": 0.0,
            "format_error_rate": 0.0,
        }

    n = float(len(components))
    return {
        "count": n,
        "avg_cost_improvement": float(sum(c.cost_improvement for c in components) / n),
        "invalid_rate": float(sum(c.validity_violation for c in components) / n),
        "format_error_rate": float(sum(c.format_violation for c in components) / n),
    }
