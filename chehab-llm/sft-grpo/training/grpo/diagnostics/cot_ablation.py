from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from training.grpo.prompts import (
    ACTION_ONLY_SYSTEM_PROMPT,
    COT_INDEX_USER_PROMPT_TEMPLATE,
    NO_COT_INDEX_USER_PROMPT_TEMPLATE,
)
from training.grpo.studies.common import format_numbered_actions, generate_once, parse_action_index


@dataclass(frozen=True)
class CotAblationMetrics:
    total_examples: int
    cot_valid_rate: float
    no_cot_valid_rate: float
    same_action_rate: float


def run_cot_ablation(model, tokenizer, expr_actions: Iterable[tuple[str, list[dict]]], max_new_tokens: int) -> CotAblationMetrics:
    cot_valid = 0
    no_cot_valid = 0
    same_action = 0
    total = 0

    for expression, actions in expr_actions:
        if not actions:
            continue
        total += 1
        action_block = format_numbered_actions(actions)

        cot_output, _ = generate_once(
            model,
            tokenizer,
            ACTION_ONLY_SYSTEM_PROMPT,
            COT_INDEX_USER_PROMPT_TEMPLATE.format(
                input_code=expression, available_actions_block=action_block
            ),
            max_new_tokens=max_new_tokens,
            temperature=0.0,
        )
        no_cot_output, _ = generate_once(
            model,
            tokenizer,
            ACTION_ONLY_SYSTEM_PROMPT,
            NO_COT_INDEX_USER_PROMPT_TEMPLATE.format(
                input_code=expression, available_actions_block=action_block
            ),
            max_new_tokens=max_new_tokens,
            temperature=0.0,
        )

        cot_idx = parse_action_index(cot_output)
        no_cot_idx = parse_action_index(no_cot_output)
        cot_ok = cot_idx is not None and 1 <= cot_idx <= len(actions)
        no_cot_ok = no_cot_idx is not None and 1 <= no_cot_idx <= len(actions)

        cot_valid += int(cot_ok)
        no_cot_valid += int(no_cot_ok)
        same_action += int(cot_idx is not None and cot_idx == no_cot_idx)

    denom = total if total else 1
    return CotAblationMetrics(
        total_examples=total,
        cot_valid_rate=cot_valid / denom,
        no_cot_valid_rate=no_cot_valid / denom,
        same_action_rate=same_action / denom,
    )
