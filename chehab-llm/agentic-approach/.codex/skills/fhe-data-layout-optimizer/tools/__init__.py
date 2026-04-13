"""Verification and execution tooling for Chehab VecLang expressions."""

from .veclang_execution import (
    VecLangExecutionError,
    infer_vector_width,
    parse_he_metrics,
    run_veclang_expression,
    run_veclang_expression_repeated,
)

__all__ = [
    "VecLangExecutionError",
    "infer_vector_width",
    "parse_he_metrics",
    "run_veclang_expression",
    "run_veclang_expression_repeated",
]
