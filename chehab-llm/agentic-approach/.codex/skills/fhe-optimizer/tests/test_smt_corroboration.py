from __future__ import annotations

import subprocess
import unittest
from unittest.mock import patch

from tools.parser import parse_sexpr
from tools.smt import ExternalSolverResult, _run_external_solver, check_equivalence


class SmtCorroborationTests(unittest.TestCase):
    def test_invalid_corroborate_with_is_rejected(self) -> None:
        expr = parse_sexpr("(+ a b)")

        res = check_equivalence(expr, expr, corroborate_with="cvc5")
        self.assertEqual(res.status, "invalid")
        self.assertIn("sequence", res.message)

        res = check_equivalence(expr, expr, corroborate_with=("cvc5", 1))
        self.assertEqual(res.status, "invalid")
        self.assertIn("strings", res.message)

    def test_disproved_conflict_is_downgraded_to_inconclusive(self) -> None:
        expr_a = parse_sexpr("(+ a b)")
        expr_b = parse_sexpr("(+ (+ a b) 1)")
        with patch(
            "tools.smt._run_corroboration",
            return_value=[ExternalSolverResult(solver="fake", status="unsat")],
        ):
            res = check_equivalence(expr_a, expr_b, corroborate_with=("fake",))
        self.assertEqual(res.status, "inconclusive")
        self.assertIn("disagreement", res.message)

    def test_non_conflicting_unavailable_corroboration_keeps_result(self) -> None:
        expr = parse_sexpr("(+ a b)")
        with patch(
            "tools.smt._run_corroboration",
            return_value=[ExternalSolverResult(solver="fake", status="unavailable")],
        ):
            res = check_equivalence(expr, expr, corroborate_with=("fake",))
        self.assertEqual(res.status, "proved")
        self.assertIn("corroboration", res.message)
        self.assertIsNotNone(res.smt2_query)

    def test_external_solver_runner_statuses(self) -> None:
        unsupported = _run_external_solver("bogus", "(check-sat)", 1000)
        self.assertEqual(unsupported.status, "error")
        self.assertIn("unsupported", str(unsupported.error))

        with patch("tools.smt.shutil.which", return_value=None):
            unavailable = _run_external_solver("cvc5", "(check-sat)", 1000)
        self.assertEqual(unavailable.status, "unavailable")

        with patch("tools.smt.shutil.which", return_value="/usr/bin/cvc5"), patch(
            "tools.smt.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd=["cvc5"], timeout=1),
        ):
            timeout = _run_external_solver("cvc5", "(check-sat)", 1000)
        self.assertEqual(timeout.status, "timeout")


if __name__ == "__main__":
    unittest.main()

