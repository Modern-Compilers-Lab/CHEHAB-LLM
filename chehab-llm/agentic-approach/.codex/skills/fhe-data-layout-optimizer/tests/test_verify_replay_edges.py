from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.contracts import strict_contract
from tools.normal_form import SymbolicComplexityError
from tools.replay_proof import replay_manifest
from tools.smt import ExternalSolverResult
from tools.verify import verify_equivalence


class VerifyReplayEdgeTests(unittest.TestCase):
    def test_verify_rejects_invalid_parameters(self) -> None:
        base = ("(+ a b)", "(+ b a)")
        self.assertEqual(
            verify_equivalence(*base, contract=strict_contract(), trials=-1).status,
            "invalid",
        )
        self.assertEqual(
            verify_equivalence(*base, contract=strict_contract(), seed="x").status,  # type: ignore[arg-type]
            "invalid",
        )
        self.assertEqual(
            verify_equivalence(*base, contract=strict_contract(), smt_timeout_ms=-5).status,
            "invalid",
        )
        self.assertEqual(
            verify_equivalence(
                *base,
                contract=strict_contract(),
                smt_corroborate_with="cvc5",  # type: ignore[arg-type]
            ).status,
            "invalid",
        )

    def test_artifact_emission_failure_is_reported(self) -> None:
        with patch("tools.verify.write_artifacts", side_effect=RuntimeError("disk failure")):
            res = verify_equivalence(
                "(+ a b)",
                "(+ b a)",
                contract=strict_contract(),
                proof_output_dir="/tmp/fhe_proofs",
                smt_corroborate_with=(),
            )
        self.assertEqual(res.status, "proved")
        self.assertIn("proof artifact emission failed", res.message)
        self.assertIsNone(res.proof_manifest_path)

    def test_symbolic_artifact_contains_certificate(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            res = verify_equivalence(
                "(+ a b)",
                "(+ b a)",
                contract=strict_contract(),
                proof_output_dir=tmpdir,
                smt_corroborate_with=(),
            )
            self.assertEqual(res.status, "proved")
            self.assertIsNotNone(res.proof_manifest_path)

            manifest_path = Path(str(res.proof_manifest_path))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            cert_name = manifest["files"].get("symbolic_certificate")
            self.assertIsNotNone(cert_name)
            cert_path = manifest_path.parent / str(cert_name)
            self.assertTrue(cert_path.exists())

    def test_replay_schema_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_manifest = Path(tmpdir) / "manifest.json"
            bad_manifest.write_text(
                json.dumps({"schema_version": "unknown", "inputs": {}, "config": {}, "result": {}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                replay_manifest(bad_manifest)

    def test_replay_hash_mismatch_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            res = verify_equivalence(
                "(+ a b)",
                "(+ b a)",
                contract=strict_contract(),
                proof_output_dir=tmpdir,
                smt_corroborate_with=(),
            )
            manifest_path = Path(str(res.proof_manifest_path))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["inputs"]["left_sha256"] = "0" * 64
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            replay = replay_manifest(manifest_path)
            self.assertFalse(replay["hash_checks"]["left_expression"])

    def test_replay_query_solver_replay_runs_when_query_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, patch(
            "tools.verify.encode_polynomial_expr",
            side_effect=SymbolicComplexityError("force smt"),
        ):
            res = verify_equivalence(
                "(+ a b)",
                "(+ b a)",
                contract=strict_contract(),
                proof_output_dir=tmpdir,
                smt_corroborate_with=("fake",),
            )
            manifest_path = Path(str(res.proof_manifest_path))

            with patch(
                "tools.replay_proof._run_external_solver",
                return_value=ExternalSolverResult(solver="fake", status="unknown"),
            ):
                replay = replay_manifest(manifest_path)

            self.assertGreaterEqual(len(replay["query_solver_replay"]), 1)
            self.assertEqual(replay["query_solver_replay"][0]["solver"], "fake")
            self.assertIsNone(replay["query_solver_match"])

    def test_replay_rejects_invalid_solver_config_type(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            res = verify_equivalence(
                "(+ a b)",
                "(+ b a)",
                contract=strict_contract(),
                proof_output_dir=tmpdir,
                smt_corroborate_with=(),
            )
            manifest_path = Path(str(res.proof_manifest_path))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["config"]["smt_corroborate_with"] = "cvc5"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            with self.assertRaises(ValueError):
                replay_manifest(manifest_path)

    def test_replay_validates_saved_counterexample_when_disproved(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            res = verify_equivalence(
                "(+ a b)",
                "(+ (+ a b) 1)",
                contract=strict_contract(),
                proof_output_dir=tmpdir,
                smt_corroborate_with=(),
            )
            self.assertEqual(res.status, "disproved")
            manifest_path = Path(str(res.proof_manifest_path))
            replay = replay_manifest(manifest_path)
            self.assertTrue(replay["status_match"])
            self.assertTrue(replay["counterexample_match"])


if __name__ == "__main__":
    unittest.main()
