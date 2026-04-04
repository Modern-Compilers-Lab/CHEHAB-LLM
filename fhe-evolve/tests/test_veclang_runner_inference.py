"""
Regression tests for VecLang runner calibration defaults.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

_TOOLS_ROOT = Path(__file__).resolve().parents[1] / "fhe_evolve"
if str(_TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(_TOOLS_ROOT))

from veclang_tools.parser import parse_sexpr
from veclang_tools import veclang_runner


def _load_evaluator_module():
    evaluator_path = Path(__file__).resolve().parents[1] / "evaluate_veclang.py"
    spec = importlib.util.spec_from_file_location(
        "evaluate_veclang_under_test",
        evaluator_path,
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TestVecLangRunnerInference(unittest.TestCase):
    """Tests for vector width inference from VecLang expressions."""

    def test_infers_width_from_outer_vec(self):
        expr = parse_sexpr("(Vec a b c d)")
        self.assertEqual(veclang_runner._infer_vector_width(expr), 4)

    def test_scalar_expression_defaults_to_width_one(self):
        expr = parse_sexpr("(+ a b)")
        self.assertEqual(veclang_runner._infer_vector_width(expr), 1)

    def test_mixed_vec_widths_are_rejected(self):
        expr = parse_sexpr("(VecAdd (Vec a b) (Vec c d e))")
        with self.assertRaises(ValueError):
            veclang_runner._infer_vector_width(expr)


class TestEvaluatorRunnerConfig(unittest.TestCase):
    """Tests for evaluator-side runner config defaults."""

    def test_defaults_to_single_input_slot_and_inferred_width(self):
        with patch.dict(
            os.environ,
            {"CHEHAB_WORKSPACE_ROOT": "/tmp/chehab-workspace"},
            clear=False,
        ):
            os.environ.pop("VECLANG_VECTOR_WIDTH", None)
            os.environ.pop("VECLANG_INPUT_SLOT_COUNT", None)
            module = _load_evaluator_module()
            module._RUNNER_CONFIG = None
            config = module._get_runner_config()

        self.assertIsNone(config.vector_width)
        self.assertEqual(config.input_slot_count, 1)

    def test_explicit_overrides_are_preserved(self):
        with patch.dict(
            os.environ,
            {
                "CHEHAB_WORKSPACE_ROOT": "/tmp/chehab-workspace",
                "VECLANG_VECTOR_WIDTH": "16",
                "VECLANG_INPUT_SLOT_COUNT": "8",
            },
            clear=False,
        ):
            module = _load_evaluator_module()
            module._RUNNER_CONFIG = None
            config = module._get_runner_config()

        self.assertEqual(config.vector_width, 16)
        self.assertEqual(config.input_slot_count, 8)


if __name__ == "__main__":
    unittest.main()
