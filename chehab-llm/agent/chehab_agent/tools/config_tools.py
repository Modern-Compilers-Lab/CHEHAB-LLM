"""Proposer for Chehab optimization configs.

Strategy follows the staged skill runbook:
  Stage A: the 2x2 cross of (optimization_method, vectorize_code).
  Stage B: for top-k configs that survived Stage A, sweep tuning flags.

``propose_configs`` returns candidates in a deterministic order so the
evaluator can reproduce results across runs.
"""

from __future__ import annotations

from itertools import product

from chehab_agent.models import ConfigSpec


def propose_stage_a(
    *,
    vector_width: int = 4,
    initial_ruleset: int = 2,
) -> list[ConfigSpec]:
    """The canonical 2x2 starting grid."""
    configs: list[ConfigSpec] = []
    for method, vectorize in product((0, 1), (True, False)):
        configs.append(
            ConfigSpec(
                optimization_method=method,
                vector_width=vector_width,
                initial_ruleset=initial_ruleset,
                vectorize_code=vectorize,
            )
        )
    return configs


def propose_stage_b(
    seed: ConfigSpec,
    *,
    windows: tuple[int, ...] = (0, 4),
    rulesets: tuple[int, ...] = (0, 2),
    toggle_cse: bool = True,
    toggle_const_folding: bool = True,
    toggle_call_quantifier: bool = True,
) -> list[ConfigSpec]:
    """Local neighborhood around one Stage-A winner."""
    configs: list[ConfigSpec] = []
    for w in windows:
        for rs in rulesets:
            base_updates = {"window": w, "initial_ruleset": rs}
            for cse, cf, cq in product(
                (True, False) if toggle_cse else (seed.cse,),
                (True, False) if toggle_const_folding else (seed.const_folding,),
                (True, False) if toggle_call_quantifier else (seed.call_quantifier,),
            ):
                spec = seed.model_copy(
                    update={
                        **base_updates,
                        "cse": cse,
                        "const_folding": cf,
                        "call_quantifier": cq,
                    }
                )
                if spec not in configs:
                    configs.append(spec)
    return configs


def expression_run_args(
    expression: str,
    config: ConfigSpec,
    *,
    input_slot_count: int = 1,
    default_input_value: int = 1,
    input_values: dict | None = None,
    execution_runs: int = 5,
) -> dict:
    """Build the kwargs for ``chehab.run_veclang_expression_repeated``.

    The caller must keep these values identical across all candidates to obey
    the calibration rule from the optimization runbook.
    """
    return {
        "expression": expression,
        "vector_width": config.vector_width,
        "initial_ruleset": config.initial_ruleset,
        "input_slot_count": input_slot_count,
        "default_input_value": default_input_value,
        "input_values": input_values or {},
        "execution_runs": execution_runs,
    }
