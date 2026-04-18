import pytest

from chehab_agent.prompts import load_prompt, prompt_path


def test_agent_system_loads_and_is_non_empty():
    text = load_prompt("agent_system")
    assert text.startswith("You are the Chehab optimization agent")
    assert "chehab.run_veclang_expression_repeated" in text


def test_selector_system_loads_and_is_non_empty():
    text = load_prompt("selector_system")
    assert "final-decision selector" in text
    assert "LLMSelection" in text


def test_proposer_system_substitutes_grammar_block():
    block = "  FAKEHEAD  arity 1..2\n  OTHER  arity 0..inf"
    text = load_prompt("proposer_system", grammar_block=block)
    assert block in text
    assert "{grammar_block}" not in text


def test_load_prompt_rejects_missing_file():
    with pytest.raises(FileNotFoundError):
        load_prompt("does_not_exist")


def test_load_prompt_missing_substitution_raises_keyerror():
    with pytest.raises(KeyError):
        load_prompt("proposer_system", wrong_key="x")


def test_prompt_path_points_at_a_real_file():
    from pathlib import Path

    path = Path(prompt_path("agent_system"))
    assert path.is_file()
    assert path.suffix == ".md"


def test_extension_accepted_in_name():
    a = load_prompt("agent_system")
    b = load_prompt("agent_system.md")
    assert a == b
