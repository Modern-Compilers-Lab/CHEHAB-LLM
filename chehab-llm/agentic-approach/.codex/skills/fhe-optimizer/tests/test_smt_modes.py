from __future__ import annotations

import unittest
from unittest.mock import patch

from tools import smt as smt_module
from tools.contracts import input_projection_contract, strict_contract
from tools.normal_form import SymbolicComplexityError
from tools.parser import parse_sexpr
from tools.smt import check_equivalence
from tools.verify import verify_equivalence


class _FakeUnknownSolver:
    def set(self, *_args, **_kwargs) -> None:
        return None

    def add(self, *_args, **_kwargs) -> None:
        return None

    def check(self):
        return "unknown"

    def reason_unknown(self) -> str:
        return "timeout"


class _FakeUnknownZ3:
    unsat = "unsat"
    sat = "sat"

    @staticmethod
    def IntVal(value):
        return value

    @staticmethod
    def Int(_name):
        return 0

    @staticmethod
    def BoolVal(value):
        return value

    @staticmethod
    def Or(values):
        return any(values)

    @staticmethod
    def Solver():
        return _FakeUnknownSolver()


class ContractVerifierTests(unittest.TestCase):
    def test_strict_contract_rejects_shape_mismatch(self) -> None:
        expr_a = parse_sexpr("(+ a b)")
        expr_b = parse_sexpr("(Vec (+ a b) 0 0)")

        smt_res = check_equivalence(expr_a, expr_b, contract=strict_contract())
        self.assertEqual(smt_res.status, "invalid")
        self.assertIn("Contract resolution failed", smt_res.message)

        verify_res = verify_equivalence("(+ a b)", "(Vec (+ a b) 0 0)", contract=strict_contract())
        self.assertEqual(verify_res.status, "invalid")
        self.assertIn("Contract/type validation failed", verify_res.message)

    def test_input_projection_contract_accepts_matching_scalar_prefix(self) -> None:
        expr_a = parse_sexpr("(+ a b)")
        expr_b = parse_sexpr("(Vec (+ a b) 7 9)")

        smt_res = check_equivalence(expr_a, expr_b, contract=input_projection_contract())
        self.assertEqual(smt_res.status, "proved")

        verify_res = verify_equivalence(
            "(+ a b)",
            "(Vec (+ a b) 7 9)",
            contract=input_projection_contract(),
        )
        self.assertTrue(verify_res.ok)

    def test_input_projection_contract_rejects_mismatched_scalar_prefix(self) -> None:
        expr_a = parse_sexpr("(+ a b)")
        expr_b = parse_sexpr("(Vec (+ (+ a b) 1) 7 9)")

        smt_res = check_equivalence(expr_a, expr_b, contract=input_projection_contract())
        self.assertEqual(smt_res.status, "disproved")
        self.assertIn("counterexample", smt_res.message)

        verify_res = verify_equivalence(
            "(+ a b)",
            "(Vec (+ (+ a b) 1) 7 9)",
            contract=input_projection_contract(),
        )
        self.assertEqual(verify_res.status, "disproved")

    def test_input_projection_contract_accepts_matching_vector_prefix(self) -> None:
        expr_a = parse_sexpr("(Vec a b c d)")
        expr_b = parse_sexpr("(Vec a b c d u v)")

        smt_res = check_equivalence(expr_a, expr_b, contract=input_projection_contract())
        self.assertEqual(smt_res.status, "proved")

        verify_res = verify_equivalence(
            "(Vec a b c d)",
            "(Vec a b c d u v)",
            contract=input_projection_contract(),
        )
        self.assertTrue(verify_res.ok)

    def test_input_projection_contract_rejects_mismatched_vector_prefix(self) -> None:
        expr_a = parse_sexpr("(Vec a b c d)")
        expr_b = parse_sexpr("(Vec a b (+ c 1) d u v)")

        smt_res = check_equivalence(expr_a, expr_b, contract=input_projection_contract())
        self.assertEqual(smt_res.status, "disproved")

        verify_res = verify_equivalence(
            "(Vec a b c d)",
            "(Vec a b (+ c 1) d u v)",
            contract=input_projection_contract(),
        )
        self.assertEqual(verify_res.status, "disproved")

    def test_strict_checks_all_lanes_for_same_width_vectors(self) -> None:
        expr_a = parse_sexpr("(Vec x y)")
        expr_b = parse_sexpr("(Vec x (+ y 1))")

        smt_res = check_equivalence(expr_a, expr_b, contract=strict_contract())
        self.assertEqual(smt_res.status, "disproved")

        verify_res = verify_equivalence("(Vec x y)", "(Vec x (+ y 1))", contract=strict_contract())
        self.assertEqual(verify_res.status, "disproved")

    def test_missing_z3_is_inconclusive(self) -> None:
        expr_a = parse_sexpr("(+ a b)")
        expr_b = parse_sexpr("(+ b a)")

        with patch(
            "tools.smt._require_z3",
            side_effect=smt_module.SmtError("z3-solver is required for SMT verification"),
        ):
            smt_res = check_equivalence(expr_a, expr_b, contract=strict_contract())
            self.assertEqual(smt_res.status, "inconclusive")
            self.assertIn("SMT unavailable", smt_res.message)

        with patch(
            "tools.verify.encode_polynomial_expr",
            side_effect=SymbolicComplexityError("forced symbolic skip"),
        ), patch(
            "tools.smt._require_z3",
            side_effect=smt_module.SmtError("z3-solver is required for SMT verification"),
        ):
            verify_res = verify_equivalence(
                "(+ a b)",
                "(+ b a)",
                contract=strict_contract(),
                trials=5,
                seed=0,
            )
            self.assertEqual(verify_res.status, "inconclusive")
            self.assertIn("SMT unavailable", verify_res.message)
            self.assertIn("random contract checks passed", verify_res.message)

    def test_unknown_solver_result_is_inconclusive(self) -> None:
        expr = parse_sexpr("(+ 1 2)")

        with patch("tools.smt._require_z3", return_value=_FakeUnknownZ3()):
            smt_res = check_equivalence(expr, expr, contract=strict_contract())

        self.assertEqual(smt_res.status, "inconclusive")
        self.assertIn("unknown", smt_res.message.lower())
        self.assertIn("timeout", smt_res.message)


if __name__ == "__main__":
    unittest.main()
