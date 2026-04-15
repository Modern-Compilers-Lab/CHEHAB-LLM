import pytest

from chehab_agent.veclang.evaluator import EvalError, evaluate


def test_scalar_add():
    assert evaluate("(+ a b)", {"a": 3, "b": 4}, slot_count=1) == (7,)


def test_broadcast_scalar_to_slot_count():
    # `a` is 3 broadcast over 4 slots; `b` is [1,2,3,4]; result = [4,5,6,7]
    assert evaluate("(+ a b)", {"a": 3, "b": [1, 2, 3, 4]}, slot_count=4) == (4, 5, 6, 7)


def test_unary_minus():
    assert evaluate("(- a)", {"a": [5, -2, 0, 1]}, slot_count=4) == (-5, 2, 0, -1)


def test_binary_minus():
    assert evaluate("(- a b)", {"a": 10, "b": 3}, slot_count=1) == (7,)


def test_multiply():
    assert evaluate("(* a b)", {"a": [1, 2, 3], "b": [4, 5, 6]}, slot_count=3) == (4, 10, 18)


def test_rotate_cyclic():
    # (<< a 1) on [1,2,3,4] -> [2,3,4,1]
    assert evaluate("(<< a 1)", {"a": [1, 2, 3, 4]}, slot_count=4) == (2, 3, 4, 1)


def test_rotate_wraps():
    assert evaluate("(<< a 5)", {"a": [1, 2, 3, 4]}, slot_count=4) == (2, 3, 4, 1)


def test_vec_packs_scalars_and_pads_zero():
    out = evaluate("(Vec a b)", {"a": 7, "b": 9}, slot_count=4)
    # only 2 children -> last 2 slots are zero
    assert out == (7, 9, 0, 0)


def test_vec_add_elementwise():
    out = evaluate(
        "(VecAdd (Vec a b c d) (Vec b c d a))",
        {"a": 1, "b": 2, "c": 3, "d": 4},
        slot_count=4,
    )
    # lhs = [1,2,3,4]; rhs = [2,3,4,1]; sum = [3,5,7,5]
    assert out == (3, 5, 7, 5)


def test_vec_mul_elementwise():
    out = evaluate(
        "(VecMul (Vec a b) (Vec c d))",
        {"a": 2, "b": 3, "c": 5, "d": 7},
        slot_count=4,
    )
    assert out == (10, 21, 0, 0)


def test_vec_add_rot_fuses_rotate_by_1():
    # VecAddRot(a, b) = a + rotate(b, 1)
    out = evaluate(
        "(VecAddRot a b)",
        {"a": [1, 1, 1, 1], "b": [10, 20, 30, 40]},
        slot_count=4,
    )
    assert out == (21, 31, 41, 11)


def test_unbound_symbol_raises():
    with pytest.raises(EvalError):
        evaluate("(+ a b)", {"a": 1}, slot_count=1)


def test_integer_literal_nested():
    # (+ (* a 2) 1) with a = 5 -> 11
    assert evaluate("(+ (* a 2) 1)", {"a": 5}, slot_count=1) == (11,)


def test_constant_fold_identity_add_zero():
    # (+ x 0) == x
    assert evaluate("(+ x 0)", {"x": [2, 4, 6, 8]}, slot_count=4) == (2, 4, 6, 8)


def test_constant_fold_identity_mul_one():
    assert evaluate("(* x 1)", {"x": [9, 0, -3, 7]}, slot_count=4) == (9, 0, -3, 7)
