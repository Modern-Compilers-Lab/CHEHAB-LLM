from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable

from training.grpo.prompting_config import resolve_include_cot
from training.grpo.prompts import (
    COT_INDEX_USER_PROMPT_TEMPLATE,
    INDEX_SYSTEM_PROMPT,
    NO_COT_INDEX_USER_PROMPT_TEMPLATE,
)
from training.grpo.studies.common import (
    apply_index_action,
    format_numbered_actions,
    generate_once,
    parse_action_index,
)


@dataclass(frozen=True)
class FinalEvalMetrics:
    total_examples: int
    valid_action_rate: float
    avg_cost_improvement_model: float
    avg_cost_improvement_random_valid: float
    model_minus_random_gap: float


def run_final_eval(
    model,
    tokenizer,
    expr_actions: Iterable[tuple[str, list[dict]]],
    max_new_tokens: int,
    seed: int,
) -> FinalEvalMetrics:
    model_improvements = []
    random_improvements = []
    valid = 0
    total = 0

    rng = random.Random(seed)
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
        model_eval = apply_index_action(expression, -1 if idx is None else idx, actions)
        valid += int(model_eval["valid"])
        model_improvements.append(float(model_eval["cost_improvement"]))

        rnd_eval = apply_index_action(expression, rng.randint(1, len(actions)), actions)
        random_improvements.append(float(rnd_eval["cost_improvement"]))

    denom = total if total else 1
    avg_model = (sum(model_improvements) / len(model_improvements)) if model_improvements else 0.0
    avg_random = (sum(random_improvements) / len(random_improvements)) if random_improvements else 0.0

    return FinalEvalMetrics(
        total_examples=total,
        valid_action_rate=valid / denom,
        avg_cost_improvement_model=avg_model,
        avg_cost_improvement_random_valid=avg_random,
        model_minus_random_gap=avg_model - avg_random,
    )
