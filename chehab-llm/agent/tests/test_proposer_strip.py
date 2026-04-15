from chehab_agent.llm.proposer import _strip_wrappers


def test_plain_passthrough():
    assert _strip_wrappers("(+ a b)") == "(+ a b)"


def test_strips_triple_backtick_fence_with_lang():
    src = "```veclang\n(+ a b)\n```"
    assert _strip_wrappers(src) == "(+ a b)"


def test_strips_triple_backtick_fence_no_lang():
    src = "```\n(+ a b)\n```"
    assert _strip_wrappers(src) == "(+ a b)"


def test_strips_single_backticks():
    assert _strip_wrappers("`(+ a b)`") == "(+ a b)"


def test_trims_whitespace():
    assert _strip_wrappers("   (+ a b)\n\t") == "(+ a b)"
