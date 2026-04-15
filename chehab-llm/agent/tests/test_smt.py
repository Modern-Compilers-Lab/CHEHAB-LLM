import pytest

from chehab_agent.veclang.smt import smt_equivalence

pytest.importorskip("z3", reason="z3-solver is required for SMT tests")


def test_smt_proves_commutativity():
    r = smt_equivalence("(+ a b)", "(+ b a)", slot_count=4)
    assert r.status == "equivalent"


def test_smt_proves_distributivity():
    r = smt_equivalence(
        "(* (+ a b) c)",
        "(+ (* a c) (* b c))",
        slot_count=4,
    )
    assert r.status == "equivalent"


def test_smt_proves_add_zero_identity():
    r = smt_equivalence("(+ x 0)", "x", slot_count=4)
    assert r.status == "equivalent"


def test_smt_proves_mul_one_identity():
    r = smt_equivalence("(* x 1)", "x", slot_count=4)
    assert r.status == "equivalent"


def test_smt_rejects_inequivalent_pair_with_counterexample():
    r = smt_equivalence("(+ a b)", "(* a b)", slot_count=4)
    assert r.status == "not_equivalent"
    assert r.counterexample is not None
    assert "a" in r.counterexample and "b" in r.counterexample


def test_smt_rejects_sign_flip():
    r = smt_equivalence("(- a b)", "(- b a)", slot_count=2)
    assert r.status == "not_equivalent"


def test_smt_proves_vecadd_commutativity():
    r = smt_equivalence(
        "(VecAdd (Vec a b) (Vec c d))",
        "(VecAdd (Vec c d) (Vec a b))",
        slot_count=4,
    )
    assert r.status == "equivalent"


def test_smt_proves_rotate_roundtrip_equivalent_to_identity_under_even_shift_on_len4():
    # (<< (<< a 2) 2) == a on length-4 vectors (2+2 = 4 == len)
    r = smt_equivalence("(<< (<< a 2) 2)", "a", slot_count=4)
    assert r.status == "equivalent"
