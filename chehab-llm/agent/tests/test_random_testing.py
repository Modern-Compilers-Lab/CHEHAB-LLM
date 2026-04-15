from chehab_agent.veclang.random_testing import random_equivalence


def test_self_equivalent():
    r = random_equivalence("(+ a b)", "(+ a b)", num_trials=8, slot_count=4)
    assert r.equivalent and r.trials_run == 8


def test_commutativity_is_equivalent():
    r = random_equivalence("(+ a b)", "(+ b a)", num_trials=16, slot_count=4)
    assert r.equivalent


def test_multiply_by_one_identity():
    r = random_equivalence("(* x 1)", "x", num_trials=16, slot_count=4)
    assert r.equivalent


def test_add_zero_identity():
    r = random_equivalence("(+ x 0)", "x", num_trials=16, slot_count=4)
    assert r.equivalent


def test_distributivity_is_equivalent():
    r = random_equivalence(
        "(* (+ a b) c)",
        "(+ (* a c) (* b c))",
        num_trials=16,
        slot_count=4,
    )
    assert r.equivalent


def test_inequivalent_pair_rejected():
    r = random_equivalence("(+ a b)", "(* a b)", num_trials=16, slot_count=4)
    assert not r.equivalent
    assert r.first_disagreement is not None


def test_inequivalent_sign_flip_rejected():
    r = random_equivalence("(- a b)", "(+ a b)", num_trials=8, slot_count=4)
    assert not r.equivalent


def test_vec_add_elementwise_equivalent_reorder():
    r = random_equivalence(
        "(VecAdd (Vec a b) (Vec c d))",
        "(VecAdd (Vec c d) (Vec a b))",
        num_trials=8,
        slot_count=4,
    )
    assert r.equivalent


def test_error_on_parse_failure():
    r = random_equivalence("(+ a)", "(+ a b)", num_trials=4, slot_count=4)
    assert not r.equivalent
    assert r.error is not None
