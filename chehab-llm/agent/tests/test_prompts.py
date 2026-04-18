import pytest

from chehab_agent.prompts import load_prompt, prompt_path


def test_agent_system_loads_and_is_non_empty():
    # Since the refactor the top-level agent prompt is the orchestrator.
    # Check for stable orchestrator phrases and that the shared MCP surface
    # was expanded inline via ``{{include: shared/mcp_surface}}``.
    text = load_prompt("agent_system")
    assert "You are the Chehab orchestrator" in text
    assert "chehab.run_veclang_expression_repeated" in text
    assert "{{include" not in text, "include directive left unresolved"


def test_selector_system_loads_and_is_non_empty():
    text = load_prompt("selector_system")
    assert "final-decision selector" in text
    assert "LLMSelection" in text


def test_veclang_proposer_system_expands_shared_fragments():
    # Grammar / cost-model / objectives / verification all live under
    # prompts/shared/ and are composed into veclang_proposer_system.md at
    # load time. Missing expansion or drift would break the proposer.
    text = load_prompt("veclang_proposer_system")
    assert "{{include" not in text, "include directive left unresolved"
    # Grammar tokens (from shared/veclang_grammar.md):
    assert "VecAddRot" in text
    assert "VecMulRot" in text
    # Cost-model weights (from shared/cost_model.md):
    assert "Weighted proxy cost" in text or "weighted_proxy_cost" in text
    # Verification stack (from shared/verification_stack.md):
    assert "Random testing" in text
    assert "SMT" in text


def test_load_prompt_rejects_missing_file():
    with pytest.raises(FileNotFoundError):
        load_prompt("does_not_exist")


def test_load_prompt_missing_substitution_raises_keyerror():
    # Iteration fragments carry `{placeholder}` slots; missing ones must
    # raise so silent prompt corruption doesn't hit the LLM.
    with pytest.raises(KeyError):
        load_prompt("fragments/iteration_history", wrong_key="x")


def test_shared_fragment_load_directly():
    """Shared blocks are addressable via subpath; needed by every composer."""
    text = load_prompt("shared/veclang_grammar")
    assert "Prefix S-expressions only" in text
    # The shared grammar file itself has no unresolved includes.
    assert "{{include" not in text


def test_prompt_path_points_at_a_real_file():
    from pathlib import Path

    path = Path(prompt_path("agent_system"))
    assert path.is_file()
    assert path.suffix == ".md"


def test_extension_accepted_in_name():
    a = load_prompt("agent_system")
    b = load_prompt("agent_system.md")
    assert a == b
