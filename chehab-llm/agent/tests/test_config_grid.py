from chehab_agent.models import ConfigSpec
from chehab_agent.tools.config_tools import (
    expression_run_args,
    propose_stage_a,
    propose_stage_b,
)


def test_stage_a_has_four_configs_covering_method_and_vectorize() -> None:
    configs = propose_stage_a()
    assert len(configs) == 4
    pairs = {(c.optimization_method, c.vectorize_code) for c in configs}
    assert pairs == {(0, True), (0, False), (1, True), (1, False)}


def test_stage_a_respects_vector_width_and_ruleset_overrides() -> None:
    configs = propose_stage_a(vector_width=8, initial_ruleset=0)
    assert all(c.vector_width == 8 and c.initial_ruleset == 0 for c in configs)


def test_stage_b_produces_unique_configs_around_seed() -> None:
    seed = ConfigSpec()
    configs = propose_stage_b(seed)
    assert len({id(c) for c in configs}) == len(configs)
    # Should include at least one config with each (window, ruleset) pair.
    wr_pairs = {(c.window, c.initial_ruleset) for c in configs}
    assert {(0, 0), (0, 2), (4, 0), (4, 2)}.issubset(wr_pairs)


def test_stage_b_without_toggles_returns_single_config_per_wr_pair() -> None:
    seed = ConfigSpec()
    configs = propose_stage_b(
        seed,
        toggle_cse=False,
        toggle_const_folding=False,
        toggle_call_quantifier=False,
    )
    # 2 windows x 2 rulesets x 1 flag combo = 4 configs.
    assert len(configs) == 4


def test_expression_run_args_preserves_calibration_fields() -> None:
    cfg = ConfigSpec(vector_width=8, initial_ruleset=0)
    args = expression_run_args(
        "(+ a b)", cfg, input_slot_count=2, default_input_value=3, execution_runs=7
    )
    assert args["expression"] == "(+ a b)"
    assert args["vector_width"] == 8
    assert args["initial_ruleset"] == 0
    assert args["input_slot_count"] == 2
    assert args["default_input_value"] == 3
    assert args["execution_runs"] == 7
