from __future__ import annotations

import unittest

from tools.parser import parse_sexpr
from tools.smt import check_equivalence
from tools.verify import verify_equivalence


class SmtModeTests(unittest.TestCase):
    def test_strict_rejects_shape_mismatch(self) -> None:
        expr_a = parse_sexpr("(+ a b)")
        expr_b = parse_sexpr("(Vec (+ a b) 0 0)")

        smt_res = check_equivalence(expr_a, expr_b, equivalence_mode="strict")
        self.assertFalse(smt_res.equivalent)
        self.assertIn("Shape mismatch under strict equivalence", smt_res.message)

        verify_res = verify_equivalence("(+ a b)", "(Vec (+ a b) 0 0)", equivalence_mode="strict")
        self.assertFalse(verify_res.ok)
        self.assertIn("Shape mismatch under strict equivalence", verify_res.message)

    def test_lane0_projection_accepts_matching_lane0(self) -> None:
        expr_a = parse_sexpr("(+ a b)")
        expr_b = parse_sexpr("(Vec (+ a b) 7 9)")

        smt_res = check_equivalence(expr_a, expr_b, equivalence_mode="lane0_projection")
        self.assertTrue(smt_res.equivalent)
        self.assertIn("lane0 projection", smt_res.message)

        verify_res = verify_equivalence(
            "(+ a b)",
            "(Vec (+ a b) 7 9)",
            equivalence_mode="lane0_projection",
        )
        self.assertTrue(verify_res.ok)
        self.assertIn("lane0 projection", verify_res.message)

    def test_lane0_projection_rejects_mismatched_lane0(self) -> None:
        expr_a = parse_sexpr("(+ a b)")
        expr_b = parse_sexpr("(Vec (+ (+ a b) 1) 7 9)")

        smt_res = check_equivalence(expr_a, expr_b, equivalence_mode="lane0_projection")
        self.assertFalse(smt_res.equivalent)
        self.assertIn("counterexample under lane0 projection", smt_res.message)

        verify_res = verify_equivalence(
            "(+ a b)",
            "(Vec (+ (+ a b) 1) 7 9)",
            equivalence_mode="lane0_projection",
        )
        self.assertFalse(verify_res.ok)

    def test_strict_checks_all_lanes_for_same_width_vectors(self) -> None:
        expr_a = parse_sexpr("(Vec x y)")
        expr_b = parse_sexpr("(Vec x (+ y 1))")

        smt_res = check_equivalence(expr_a, expr_b, equivalence_mode="strict")
        self.assertFalse(smt_res.equivalent)
        self.assertIn("counterexample", smt_res.message)

        verify_res = verify_equivalence("(Vec x y)", "(Vec x (+ y 1))", equivalence_mode="strict")
        self.assertFalse(verify_res.ok)

    def test_invalid_mode_is_reported(self) -> None:
        expr_a = parse_sexpr("(+ a b)")
        expr_b = parse_sexpr("(+ b a)")

        smt_res = check_equivalence(expr_a, expr_b, equivalence_mode="bad_mode")
        self.assertFalse(smt_res.equivalent)
        self.assertIn("Invalid equivalence_mode", smt_res.message)

        verify_res = verify_equivalence("(+ a b)", "(+ b a)", equivalence_mode="bad_mode")
        self.assertFalse(verify_res.ok)
        self.assertIn("Invalid equivalence_mode", verify_res.message)


if __name__ == "__main__":
    unittest.main()
