from chehab_agent.models import CompilerConfig
from chehab_agent.tools.compiler_config_tools import (
    propose_configs_for,
    propose_full_grid,
    propose_ofat,
    propose_stage_a_compiler,
    propose_stage_b_compiler,
)


def test_stage_a_has_four_configs_method_x_vectorize():
    configs = propose_stage_a_compiler(slot_count=4)
    assert len(configs) == 4
    pairs = {(c.optimization_method, c.vectorize_code) for c in configs}
    assert pairs == {(0, True), (0, False), (1, True), (1, False)}
    assert all(c.slot_count == 4 for c in configs)


def test_stage_b_covers_all_flag_windows_around_seed():
    seed = CompilerConfig(slot_count=4)
    configs = propose_stage_b_compiler(seed, windows=(0, 4), toggle_cse=True, toggle_const_folding=True, toggle_call_quantifier=True)
    # 2 windows x 2 cse x 2 cf x 2 cq = 16 configs, deduped
    assert len(configs) == 16


def test_ofat_returns_baseline_plus_variants():
    seed = CompilerConfig(slot_count=4)
    configs = propose_ofat(seed)
    assert seed in configs
    # At minimum one variant per toggle (method, vectorize, cse, const_folding, call_quantifier) + windows
    assert len(configs) >= 8


def test_full_grid_is_cartesian_product():
    configs = propose_full_grid(slot_count=4, windows=(0, 4))
    # 2 vectorize × 2 method × 2 windows × 2 cq × 2 cse × 2 cf = 64
    assert len(configs) == 64


def test_dispatcher_stage_a():
    r = propose_configs_for(strategy="stage_a", slot_count=4)
    assert len(r) == 4


def test_dispatcher_stage_b_requires_seed():
    import pytest

    with pytest.raises(ValueError, match="stage_a_winner"):
        propose_configs_for(strategy="stage_b", slot_count=4)


def test_dispatcher_rejects_unknown_strategy():
    import pytest

    with pytest.raises(ValueError, match="Unknown strategy"):
        propose_configs_for(strategy="totally_made_up", slot_count=4)  # type: ignore[arg-type]


def test_compiler_config_as_compile_args_shape():
    cfg = CompilerConfig(slot_count=16, optimization_method=1, window=4, cse=False)
    args = cfg.as_compile_args()
    assert args == {
        "vectorize_code": True,
        "slot_count": 16,
        "optimization_method": 1,
        "window": 4,
        "call_quantifier": True,
        "cse": False,
        "const_folding": True,
    }
