import pytest

from chehab_agent.veclang import ParseError, parse_veclang
from chehab_agent.veclang.parser import collect_symbols


GOOD_EXPRS = [
    "(+ a b)",
    "(+ (+ a b) c)",
    "(* a b)",
    "(- a b)",    # binary minus
    "(- a)",      # unary neg (same head)
    "(<< a 1)",
    "(Vec a b c d)",
    "(VecAdd (Vec a b) (Vec c d))",
    "(VecMul (Vec a b) (VecNeg (Vec c d)))",
    "(+ (+ (+ in_0_0 in_0_1) (+ in_0_2 in_0_3)) 0)",
]

BAD_EXPRS = [
    ("", "Empty"),
    ("(+ a)", "Arity"),            # Add requires 2 args
    ("(Vec)", "Arity"),            # Vec requires >=1
    ("(VecAdd (Vec a))", "Arity"),
    ("(Foo a b)", "Unknown"),
    ("(+ a b))", "Unexpected"),    # extra close paren
    ("(+ a b", "Missing"),         # unterminated
    ("()", r"Empty '\(\)'"),
]


@pytest.mark.parametrize("expr", GOOD_EXPRS)
def test_accepts_valid_expressions(expr: str) -> None:
    node = parse_veclang(expr)
    assert node.head is not None


@pytest.mark.parametrize("expr,needle", BAD_EXPRS)
def test_rejects_invalid_expressions(expr: str, needle: str) -> None:
    with pytest.raises(ParseError, match=needle):
        parse_veclang(expr)


def test_collect_symbols_ignores_literals() -> None:
    node = parse_veclang("(+ (+ a 0) (- b -3))")
    assert collect_symbols(node) == {"a", "b"}


def test_accepts_negative_integer_literal() -> None:
    node = parse_veclang("(+ -1 2)")
    assert node.head == "+"
