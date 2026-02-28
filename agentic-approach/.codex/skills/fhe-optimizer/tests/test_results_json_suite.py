from __future__ import annotations

import unittest
from typing import Iterable

from tools.ast import to_sexpr
from tools.contracts import singleton_broadcast_contract, strict_contract
from tools.metrics import compute_metrics
from tools.parser import parse_sexpr
from tools.semantics import evaluate_expr, generate_random_assignments, validate_chehab
from tools.smt import check_equivalence
from tools.verify import verify_equivalence

from results_cases import RESULTS_CASES


class ResultsJsonToolingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = RESULTS_CASES

    def _all_expression_pairs(self) -> Iterable[tuple[str, str, str]]:
        for row in self.rows:
            benchmark = row["benchmark_name"]
            yield benchmark, row["actual_expression"], row["optimized_expression"]

    def test_dataset_shape_and_uniqueness(self) -> None:
        self.assertEqual(len(self.rows), 55, "Expected fixed benchmark suite size")
        names = [row["benchmark_name"] for row in self.rows]
        self.assertEqual(len(names), len(set(names)), "Benchmark names must be unique")

    def test_parser_roundtrip_and_type_validation_for_all_expressions(self) -> None:
        for benchmark, actual, optimized in self._all_expression_pairs():
            with self.subTest(benchmark=benchmark, side="actual"):
                expr = parse_sexpr(actual)
                self.assertEqual(parse_sexpr(to_sexpr(expr)), expr)
                validate_chehab(expr)

            with self.subTest(benchmark=benchmark, side="optimized"):
                expr = parse_sexpr(optimized)
                self.assertEqual(parse_sexpr(to_sexpr(expr)), expr)
                validate_chehab(expr)

    def test_metrics_match_recorded_symbolic_metrics(self) -> None:
        for row in self.rows:
            benchmark = row["benchmark_name"]
            for expr_key, metric_key in (
                ("actual_expression", "before"),
                ("optimized_expression", "after"),
            ):
                with self.subTest(benchmark=benchmark, expr=expr_key):
                    expr = parse_sexpr(row[expr_key])
                    got = compute_metrics(expr)
                    expected = row["symbolic_before"] if metric_key == "before" else row["symbolic_after"]

                    self.assertEqual(got.multiplicative_depth, expected["multiplicative_depth"])
                    self.assertEqual(got.expression_depth, expected["expression_depth"])
                    self.assertEqual(got.total_operations, expected["total_operations"])
                    self.assertEqual(got.operation_counts, expected["operation_counts"])

    def test_semantics_evaluator_runs_for_all_expressions(self) -> None:
        for benchmark, actual, optimized in self._all_expression_pairs():
            for side, expr_text in (("actual", actual), ("optimized", optimized)):
                with self.subTest(benchmark=benchmark, side=side):
                    expr = parse_sexpr(expr_text)
                    type_info = validate_chehab(expr)
                    env = generate_random_assignments(expr, seed=1337)
                    value = evaluate_expr(expr, env)

                    if type_info.kind == "vector":
                        self.assertIsInstance(value, list)
                        self.assertEqual(len(value), type_info.vec_len)
                    else:
                        self.assertIsInstance(value, int)

    def test_strict_and_lane0_equivalence_policies_over_dataset(self) -> None:
        for benchmark, actual, optimized in self._all_expression_pairs():
            expr_a = parse_sexpr(actual)
            expr_b = parse_sexpr(optimized)
            type_a = validate_chehab(expr_a)
            type_b = validate_chehab(expr_b)
            same_shape = (
                type_a.kind == type_b.kind and
                (type_a.kind != "vector" or type_a.vec_len == type_b.vec_len)
            )

            if same_shape:
                with self.subTest(benchmark=benchmark, mode="strict_verify"):
                    verify_res = verify_equivalence(
                        actual,
                        optimized,
                        contract=strict_contract(),
                        trials=20,
                        seed=0,
                        smt_timeout_ms=5000,
                    )
                    self.assertTrue(verify_res.ok, verify_res.message)

                with self.subTest(benchmark=benchmark, mode="strict_smt"):
                    smt_res = check_equivalence(
                        expr_a,
                        expr_b,
                        contract=strict_contract(),
                        timeout_ms=5000,
                    )
                    self.assertEqual(smt_res.status, "proved", smt_res.message)
            else:
                singleton_side = "left" if (type_a.kind == "scalar" or type_a.vec_len == 1) else "right"
                broadcast_contract = singleton_broadcast_contract(singleton_side)

                with self.subTest(benchmark=benchmark, mode="strict_verify"):
                    verify_res = verify_equivalence(
                        actual,
                        optimized,
                        contract=strict_contract(),
                        trials=20,
                        seed=0,
                        smt_timeout_ms=5000,
                    )
                    self.assertEqual(verify_res.status, "invalid")
                    self.assertIn("Contract/type validation failed", verify_res.message)

                with self.subTest(benchmark=benchmark, mode="strict_smt"):
                    smt_res = check_equivalence(
                        expr_a,
                        expr_b,
                        contract=strict_contract(),
                        timeout_ms=5000,
                    )
                    self.assertEqual(smt_res.status, "invalid")
                    self.assertIn("Contract resolution failed", smt_res.message)

                with self.subTest(benchmark=benchmark, mode="broadcast_verify"):
                    verify_res = verify_equivalence(
                        actual,
                        optimized,
                        contract=broadcast_contract,
                        trials=20,
                        seed=0,
                        smt_timeout_ms=5000,
                    )
                    self.assertTrue(verify_res.ok, verify_res.message)

                with self.subTest(benchmark=benchmark, mode="broadcast_smt"):
                    smt_res = check_equivalence(
                        expr_a,
                        expr_b,
                        contract=broadcast_contract,
                        timeout_ms=5000,
                    )
                    self.assertEqual(smt_res.status, "proved", smt_res.message)


if __name__ == "__main__":
    unittest.main()
