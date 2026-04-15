from chehab_agent.veclang.objective import compute_objective_metrics


def test_single_multiply_has_depth_1():
    m = compute_objective_metrics("(* a b)")
    assert m.multiplicative_depth == 1
    assert m.num_muls == 1
    assert m.num_adds == 0
    assert m.total_ops == 1
    assert m.num_symbols == 2


def test_add_tree_has_depth_0():
    m = compute_objective_metrics("(+ a (+ b c))")
    assert m.multiplicative_depth == 0
    assert m.num_muls == 0
    assert m.num_adds == 2
    assert m.total_ops == 2


def test_nested_mul_bumps_depth():
    # (* a (* b c)) -> depth 2
    m = compute_objective_metrics("(* a (* b c))")
    assert m.multiplicative_depth == 2
    assert m.num_muls == 2


def test_distributivity_reduces_depth_vs_expanded_form():
    expanded = compute_objective_metrics("(+ (* a c) (* b c))")
    factored = compute_objective_metrics("(* (+ a b) c)")
    assert expanded.num_muls == 2
    assert factored.num_muls == 1
    assert factored.multiplicative_depth == 1
    assert expanded.multiplicative_depth == 1  # both are depth-1 trees


def test_vec_mul_rot_counts_rotation():
    m = compute_objective_metrics("(VecMulRot (Vec a b) (Vec c d))")
    assert m.num_muls == 1
    assert m.num_rotates >= 1  # fused rotation
    assert m.multiplicative_depth == 1


def test_tree_depth_reflects_ast_height():
    m_flat = compute_objective_metrics("(+ a b)")
    m_deep = compute_objective_metrics("(+ a (+ b (+ c d)))")
    assert m_deep.tree_depth > m_flat.tree_depth


def test_pure_literal_has_no_ops():
    m = compute_objective_metrics("a")
    assert m.total_ops == 0
    assert m.multiplicative_depth == 0
    assert m.num_symbols == 1
