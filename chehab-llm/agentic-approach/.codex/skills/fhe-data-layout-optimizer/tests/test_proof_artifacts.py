from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.contracts import strict_contract
from tools.normal_form import SymbolicComplexityError
from tools.parser import parse_sexpr
from tools.replay_proof import replay_manifest
from tools.smt import ExternalSolverResult, check_equivalence
from tools.verify import verify_equivalence


class ProofArtifactTests(unittest.TestCase):
    def test_verify_writes_manifest_and_replay_succeeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            res = verify_equivalence(
                "(+ a b)",
                "(+ b a)",
                contract=strict_contract(),
                trials=5,
                seed=0,
                smt_corroborate_with=(),
                proof_output_dir=tmpdir,
            )
            self.assertEqual(res.status, "proved")
            self.assertIsNotNone(res.proof_manifest_path)

            manifest_path = Path(str(res.proof_manifest_path))
            self.assertTrue(manifest_path.exists())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["result"]["status"], "proved")
            self.assertIn("inputs", manifest)
            self.assertEqual(manifest["files"].get("manifest"), "manifest.json")

            replay = replay_manifest(manifest_path)
            self.assertTrue(replay["hash_checks"]["left_expression"])
            self.assertTrue(replay["hash_checks"]["right_expression"])
            self.assertTrue(replay["status_match"])

    def test_smt_artifact_contains_query_when_symbolic_is_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, patch(
            "tools.verify.encode_polynomial_expr",
            side_effect=SymbolicComplexityError("forced symbolic skip"),
        ):
            res = verify_equivalence(
                "(+ a b)",
                "(+ b a)",
                contract=strict_contract(),
                trials=5,
                seed=0,
                smt_corroborate_with=(),
                proof_output_dir=tmpdir,
            )
            self.assertEqual(res.status, "proved")
            self.assertIsNotNone(res.proof_manifest_path)

            manifest_path = Path(str(res.proof_manifest_path))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            query_name = manifest["files"].get("smt2_query")
            self.assertIsNotNone(query_name)
            query_path = manifest_path.parent / str(query_name)
            self.assertTrue(query_path.exists())
            self.assertIn("(check-sat)", query_path.read_text(encoding="utf-8"))

    def test_conflicting_corroboration_forces_inconclusive(self) -> None:
        expr = "(+ a b)"
        with patch(
            "tools.smt._run_corroboration",
            return_value=[ExternalSolverResult(solver="fake", status="sat")],
        ):
            smt_res = check_equivalence(
                expr_a=parse_sexpr(expr),
                expr_b=parse_sexpr(expr),
                contract=strict_contract(),
                timeout_ms=1000,
                corroborate_with=("fake",),
            )
        self.assertEqual(smt_res.status, "inconclusive")
        self.assertIn("disagreement", smt_res.message)


if __name__ == "__main__":
    unittest.main()
