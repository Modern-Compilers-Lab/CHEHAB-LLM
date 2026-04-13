from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from training.grpo.prompting_config import resolve_include_cot
from training.grpo.prompts import (
    COT_INDEX_USER_PROMPT_TEMPLATE,
    INDEX_SYSTEM_PROMPT,
    NO_COT_INDEX_USER_PROMPT_TEMPLATE,
)
from training.grpo.studies.common import format_numbered_actions, generate_once, parse_action_index


@dataclass(frozen=True)
class ActionSanityMetrics:
    total_examples: int
    valid_count: int
    valid_rate: float
    decision: str
    threshold: float


def run_action_sanity(
    model,
    tokenizer,
    expr_actions: Iterable[tuple[str, list[dict]]],
    max_new_tokens: int,
    valid_threshold: float,
) -> ActionSanityMetrics:
    valid = 0
    total = 0
    include_cot = resolve_include_cot()
    user_template = (
        COT_INDEX_USER_PROMPT_TEMPLATE if include_cot else NO_COT_INDEX_USER_PROMPT_TEMPLATE
    )

    for expression, actions in expr_actions:
        if not actions:
            continue
        total += 1
        action_block = format_numbered_actions(actions)
        prompt = user_template.format(
            input_code=expression,
            available_actions_block=action_block,
        )
        output, _ = generate_once(
            model,
            tokenizer,
            INDEX_SYSTEM_PROMPT,
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
        )
        idx = parse_action_index(output)
        if idx is not None and 1 <= idx <= len(actions):
            valid += 1

    denom = total if total else 1
    valid_rate = valid / denom
    decision = "prompt_only" if valid_rate >= valid_threshold else "reformat_sft_data"
    return ActionSanityMetrics(
        total_examples=total,
        valid_count=valid,
        valid_rate=valid_rate,
        decision=decision,
        threshold=valid_threshold,
    )
