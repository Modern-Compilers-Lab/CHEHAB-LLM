import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Callable

try:
    from .environment import CostWeights, RewriteAction, GRPOEnvironment
    from .expr_utils import list_applicable_actions
    from .prompting_config import resolve_action_mode
    from ..common.action_formats import parse_action_index as _parse_action_index
except ImportError:  # Supports running as a script.
    from environment import CostWeights, RewriteAction, GRPOEnvironment
    from expr_utils import list_applicable_actions
    from prompting_config import resolve_action_mode
    from training.common.action_formats import parse_action_index as _parse_action_index


JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class RewardWeights:
    # Base format + decision correctness
    valid_json: float = 0.1
    # Penalty applied when a parsed action is invalid or not applicable.
    invalid_action: float = -0.1
    # Optimization tiers
    applicable: float = 0.1
    improvement: float = 0.5
    # Format reward for <think> and JSON block structure
    format_reward: float = 0.1
    # Cost model
    cost_weights: CostWeights = field(default_factory=CostWeights)


def extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    """Extract a JSON object from a markdown ```json``` block or raw text."""
    if not text:
        return None
    for match in JSON_BLOCK_RE.finditer(text):
        try:
            obj = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def parse_action_index(text: str) -> Optional[int]:
    return _parse_action_index(text)


def _completion_to_text(completion: Any) -> str:
    if completion is None:
        return ""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        for key in ("content", "text", "generated_text"):
            if key in completion:
                return completion[key]
        return str(completion)
    if isinstance(completion, (list, tuple)):
        if not completion:
            return ""
        if all(isinstance(item, dict) for item in completion):
            for msg in reversed(completion):
                if "content" in msg:
                    return msg["content"]
                if "text" in msg:
                    return msg["text"]
            return str(completion)
        if all(isinstance(item, str) for item in completion):
            return "\n".join(completion)
        return str(completion)
    return str(completion)


def _extract_action_payload(
    prediction: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if not prediction or not isinstance(prediction, dict):
        return None
    for key in ("action", "rewrite", "rewrite_action"):
        nested = prediction.get(key)
        if isinstance(nested, dict):
            return nested
    return prediction


def _action_from_prediction(prediction: Dict[str, Any]) -> Optional[RewriteAction]:
    payload = _extract_action_payload(prediction)
    if not payload:
        return None

    rule = (
        payload.get("rule") or payload.get("rewrite_rule") or payload.get("rule_name")
    )
    if "target_id" in payload:
        target_id = payload.get("target_id")
    elif "target" in payload:
        target_id = payload.get("target")
    else:
        target_id = payload.get("node_id")
    direction = payload.get("direction") or payload.get("dir")
    if not rule or target_id is None:
        return None

    try:
        target_id_int = int(target_id)
    except (TypeError, ValueError):
        return None

    dir_norm = str(direction).lower() if direction is not None else "forward"
    if dir_norm not in {"forward", "backward"}:
        return None

    return RewriteAction(rule=rule, target_id=target_id_int, direction=dir_norm)


def _action_from_index(
    expression: Optional[str],
    index: Optional[int],
    *,
    action_candidates: Optional[Sequence[Dict[str, object]]] = None,
) -> Optional[RewriteAction]:
    if index is None:
        return None

    actions: Optional[Sequence[Dict[str, object]]] = None
    if action_candidates is not None:
        # HF datasets may surface nested columns as JSON strings depending on storage/format.
        if isinstance(action_candidates, str):
            try:
                decoded = json.loads(action_candidates)
                if isinstance(decoded, list):
                    actions = decoded  # type: ignore[assignment]
                else:
                    actions = None
            except Exception:
                actions = None
        else:
            actions = action_candidates
    else:
        if not expression:
            return None
        actions = list_applicable_actions(expression)

    if not actions or index < 1 or index > len(actions):
        return None
    payload = actions[index - 1]
    rule = payload.get("rule")
    target_id = payload.get("target_id")
    direction = payload.get("direction", "forward")
    if rule is None or target_id is None:
        return None
    try:
        target_id_int = int(target_id)
    except (TypeError, ValueError):
        return None
    dir_norm = str(direction).lower()
    if dir_norm not in {"forward", "backward"}:
        return None
    return RewriteAction(rule=str(rule), target_id=target_id_int, direction=dir_norm)


def _optimization_reward(
    expression: Optional[str],
    prediction: Optional[Dict[str, Any]],
    weights: RewardWeights,
) -> float:
    if not expression or not prediction:
        return 0.0

    action = _action_from_prediction(prediction)
    if action is None:
        return 0.0

    try:
        env = GRPOEnvironment(
            cost_weights=weights.cost_weights,
            max_steps=1,
            stop_on_invalid=False,
            stop_on_noop=False,
        )
        env.reset(expression)
    except Exception:
        return 0.0

    result = env.step(action)
    if not result.info.get("applied"):
        return weights.invalid_action

    before_cost = float(result.info.get("before_cost", 0.0))
    after_cost = float(result.info.get("after_cost", before_cost))
    # Signed continuous delta: positive = improvement, negative = degradation.
    # This ensures every candidate gets a distinct reward, giving GRPO
    # within-group variance to compute meaningful advantages.
    delta = (before_cost - after_cost) / max(1.0, before_cost)
    return weights.applicable + weights.improvement * delta


def _optimization_reward_indexed(
    expression: Optional[str],
    completion_text: Optional[str],
    weights: RewardWeights,
    *,
    action_candidates: Optional[Sequence[Dict[str, object]]] = None,
) -> float:
    if not expression or not completion_text:
        return 0.0

    idx = parse_action_index(completion_text)
    action = _action_from_index(expression, idx, action_candidates=action_candidates)
    if action is None:
        return 0.0

    try:
        env = GRPOEnvironment(
            cost_weights=weights.cost_weights,
            max_steps=1,
            stop_on_invalid=False,
            stop_on_noop=False,
        )
        env.reset(expression)
    except Exception:
        return 0.0

    result = env.step(action)
    if not result.info.get("applied"):
        return weights.invalid_action

    before_cost = float(result.info.get("before_cost", 0.0))
    after_cost = float(result.info.get("after_cost", before_cost))
    delta = (before_cost - after_cost) / max(1.0, before_cost)
    return weights.applicable + weights.improvement * delta


def score_prediction(
    prediction: Optional[Dict[str, Any]],
    weights: RewardWeights,
) -> float:
    payload = _extract_action_payload(prediction)
    if not payload:
        return 0.0
    if _action_from_prediction(payload) is not None:
        return weights.valid_json

    has_rule = any(k in payload for k in ("rule", "rewrite_rule", "rule_name"))
    has_target = any(k in payload for k in ("target_id", "target", "node_id"))
    has_direction = any(k in payload for k in ("direction", "dir"))
    # Provide a small shaping reward for JSON structure without overpowering the optimization reward.
    score = weights.valid_json * 0.25
    if has_rule:
        score += weights.valid_json * 0.35
    if has_target:
        score += weights.valid_json * 0.35
    if has_direction:
        score += weights.valid_json * 0.05
    return min(weights.valid_json, score)


def score_prediction_indexed(
    completion_text: Optional[str],
    weights: RewardWeights,
) -> float:
    idx = parse_action_index(completion_text or "")
    if idx is None:
        return 0.0
    return weights.valid_json


def _ensure_list(value: Any, count: int) -> List[Any]:
    if isinstance(value, list):
        return value
    return [value for _ in range(count)]


def _align_list(value: Any, count: int) -> List[Any]:
    if value is None:
        return [None for _ in range(count)]
    if isinstance(value, list):
        if len(value) == count:
            return value
        if len(value) == 1:
            return value * count
        if count % len(value) == 0:
            repeat = count // len(value)
            return [v for v in value for _ in range(repeat)]
        padded = list(value)
        while len(padded) < count:
            padded.append(padded[-1])
        return padded[:count]
    return [value for _ in range(count)]


def format_reward_func(
    completions: Sequence[Any], reward_weights: RewardWeights
) -> List[float]:
    """
    Reward for strictly following the <think>...</think> and JSON block format.
    """
    rewards = []
    base_weight = reward_weights.format_reward
    if base_weight == 0.0:
        return [0.0] * len(completions)

    for completion_item in completions:
        completion_text = _completion_to_text(completion_item)
        # Require <think> block
        has_think = "<think>" in completion_text and "</think>" in completion_text
        # Require JSON block
        has_json = (
            "```json" in completion_text
            and "```" in completion_text.split("```json")[-1]
        )

        reward = 0.0
        if has_think:
            reward += base_weight * 0.5
        if has_json:
            reward += base_weight * 0.5

        rewards.append(reward)
    return rewards


def format_reward_func_indexed(
    completions: Sequence[Any], reward_weights: RewardWeights
) -> List[float]:
    rewards = []
    base_weight = reward_weights.format_reward
    if base_weight == 0.0:
        return [0.0] * len(completions)

    for completion_item in completions:
        completion_text = _completion_to_text(completion_item)
        has_action = parse_action_index(completion_text) is not None
        rewards.append(base_weight if has_action else 0.0)
    return rewards


def compute_rewards(
    completions: Sequence[Any],
    expressions: Any,
    weights: RewardWeights,
    *,
    action_candidates: Any = None,
) -> List[float]:
    if not completions:
        return []

    action_mode = resolve_action_mode()
    if action_mode == "indexed":
        fmt_rewards = format_reward_func_indexed(completions, weights)
    else:
        fmt_rewards = format_reward_func(completions, weights)

    action_candidates_list = None
    if action_candidates is not None:
        action_candidates_list = _align_list(action_candidates, len(completions))

    if isinstance(completions[0], list):
        grouped_rewards: List[float] = []
        expressions = _ensure_list(expressions, len(completions))
        if action_candidates_list is None:
            action_candidates_list = [None for _ in range(len(completions))]
        for i, (group, expr, candidates) in enumerate(
            zip(completions, expressions, action_candidates_list)
        ):
            for completion in group:
                completion_text = _completion_to_text(completion)
                if action_mode == "indexed":
                    reward = score_prediction_indexed(completion_text, weights)
                    reward += _optimization_reward_indexed(
                        expr,
                        completion_text,
                        weights,
                        action_candidates=candidates,
                    )
                else:
                    pred = extract_json_block(completion_text)
                    reward = score_prediction(pred, weights)
                    reward += _optimization_reward(expr, pred, weights)
                # Add format reward for the group (assuming it applies to all in group or first)
                grouped_rewards.append(reward + fmt_rewards[i])
        return grouped_rewards

    expressions_list = _align_list(expressions, len(completions))
    if action_candidates_list is None:
        action_candidates_list = [None for _ in range(len(completions))]

    rewards: List[float] = []
    for i, (completion, expr, candidates) in enumerate(
        zip(completions, expressions_list, action_candidates_list)
    ):
        completion_text = _completion_to_text(completion)
        if action_mode == "indexed":
            reward = score_prediction_indexed(completion_text, weights)
            reward += _optimization_reward_indexed(
                expr,
                completion_text,
                weights,
                action_candidates=candidates,
            )
        else:
            pred = extract_json_block(completion_text)
            reward = score_prediction(pred, weights)
            reward += _optimization_reward(expr, pred, weights)
        reward += fmt_rewards[i]  # Add format reward
        rewards.append(reward)

    return rewards


def build_reward_fn(weights: Optional[RewardWeights] = None) -> Callable:
    weights = weights or RewardWeights()

    def reward_fn(
        prompts: Iterable[str], completions: Sequence[Any], **kwargs
    ) -> List[float]:
        expressions = kwargs.get("expression") or kwargs.get("expressions")
        if expressions is None:
            raise ValueError(
                "Reward function expects an 'expression' column in the dataset "
                "(or a compatible alias like 'expressions')."
            )
        candidates = (
            kwargs.get("action_candidates")
            or kwargs.get("action_candidate")
            or kwargs.get("available_actions")
        )
        return compute_rewards(
            completions,
            expressions,
            weights,
            action_candidates=candidates,
        )

    return reward_fn


__all__ = [
    "CostWeights",
    "RewardWeights",
    "build_reward_fn",
    "compute_rewards",
    "extract_json_block",
    "score_prediction",
    "score_prediction_indexed",
]
