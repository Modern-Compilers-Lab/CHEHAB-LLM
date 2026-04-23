"""Shared scoring primitives for FHE-Evolve.

One module owns the combined_score formula so the evaluator, reflection,
ranking, and stopping logic cannot drift apart.
"""

from fhe_evolve.scoring.combined_score import (
    DEFAULT_MUL_DEPTH_ALPHA,
    DEFAULT_STRUCTURAL_SCORE_WEIGHT,
    DEFAULT_TIME_SCORE_WEIGHT,
    DEFAULT_TIME_RELATIVE_SCALE,
    DEFAULT_TIME_CV_SCALE,
    DEFAULT_RUNTIME_CV_MAX,
    FORMULA_DESCRIPTION,
    compute_structural_component,
    compute_runtime_component,
    compute_combined_score,
    compute_runtime_stats,
)

__all__ = [
    "DEFAULT_MUL_DEPTH_ALPHA",
    "DEFAULT_STRUCTURAL_SCORE_WEIGHT",
    "DEFAULT_TIME_SCORE_WEIGHT",
    "DEFAULT_TIME_RELATIVE_SCALE",
    "DEFAULT_TIME_CV_SCALE",
    "DEFAULT_RUNTIME_CV_MAX",
    "FORMULA_DESCRIPTION",
    "compute_structural_component",
    "compute_runtime_component",
    "compute_combined_score",
    "compute_runtime_stats",
]
