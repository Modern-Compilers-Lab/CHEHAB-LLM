"""
Safe calculation utilities for metrics containing mixed types.

Extended with MOQD-aware helpers: ``get_objective_vector`` extracts the
objectives used for Pareto comparison, and ``get_fitness_score`` remains
available for backward-compatible scalar ranking.
"""

from typing import Any, Dict, List, Optional


def safe_numeric_average(metrics: Dict[str, Any]) -> float:
    """
    Calculate the average of numeric values in a metrics dictionary,
    safely ignoring non-numeric values like strings.

    Args:
        metrics: Dictionary of metric names to values

    Returns:
        Average of numeric values, or 0.0 if no numeric values found
    """
    if not metrics:
        return 0.0

    numeric_values = []
    for value in metrics.values():
        if isinstance(value, (int, float)):
            try:
                # Convert to float and check if it's a valid number
                float_val = float(value)
                if not (float_val != float_val):  # Check for NaN (NaN != NaN is True)
                    numeric_values.append(float_val)
            except (ValueError, TypeError, OverflowError):
                # Skip invalid numeric values
                continue

    if not numeric_values:
        return 0.0

    return sum(numeric_values) / len(numeric_values)


def safe_numeric_sum(metrics: Dict[str, Any]) -> float:
    """
    Calculate the sum of numeric values in a metrics dictionary,
    safely ignoring non-numeric values like strings.

    Args:
        metrics: Dictionary of metric names to values

    Returns:
        Sum of numeric values, or 0.0 if no numeric values found
    """
    if not metrics:
        return 0.0

    numeric_sum = 0.0
    for value in metrics.values():
        if isinstance(value, (int, float)):
            try:
                # Convert to float and check if it's a valid number
                float_val = float(value)
                if not (float_val != float_val):  # Check for NaN (NaN != NaN is True)
                    numeric_sum += float_val
            except (ValueError, TypeError, OverflowError):
                # Skip invalid numeric values
                continue

    return numeric_sum


# ---------------------------------------------------------------------------
# MOQD objective vector extraction
# ---------------------------------------------------------------------------

def get_objective_vector(
    metrics: Dict[str, Any],
    objectives: List[str],
) -> Optional[List[float]]:
    """Extract the objective vector from *metrics* for Pareto comparison.

    Parameters
    ----------
    metrics : evaluation metrics dict (keys like ``raw_mul_depth``, ``raw_weighted_cost``).
    objectives : ordered list of metric keys that constitute the objectives
                 (e.g. ``["raw_mul_depth", "raw_weighted_cost"]``).

    Returns
    -------
    A list of floats in the same order as *objectives*, or ``None`` if any
    required objective is missing from *metrics*.

    All objectives are **minimised** — lower values are better.
    """
    if not metrics or not objectives:
        return None

    vec: List[float] = []
    for obj_key in objectives:
        val = metrics.get(obj_key)
        if val is None:
            return None
        try:
            fval = float(val)
            if fval != fval:  # NaN
                return None
            vec.append(fval)
        except (ValueError, TypeError):
            return None
    return vec


# ---------------------------------------------------------------------------
# Scalar fitness (backward-compatible)
# ---------------------------------------------------------------------------

def get_fitness_score(
    metrics: Dict[str, Any],
    feature_dimensions: Optional[List[str]] = None,
    objectives: Optional[List[str]] = None,
) -> float:
    """Fitness score used by scalar ranking and parent sampling.

    Explicit fallback order (averaging is NOT used — averaging heterogeneous
    metrics mixes lower-is-better and higher-is-better fields and can invert
    quality signals):

    1. ``combined_score`` if present and numeric.
    2. Objective-derived scalar: sum of ``1 / (1 + x)`` across declared
       objectives. Each objective is minimised (lower is better), so the
       transform is monotonically decreasing — higher fitness ↔ lower
       objectives. Requires every objective to be present and finite.
    3. ``0.0`` (hard fail) so pathological programs cannot pull selection
       pressure just because they carry a lot of numeric diagnostics.

    ``feature_dimensions`` is accepted for API compatibility; we no longer
    average non-feature metrics, so it no longer affects the result.
    """
    if not metrics:
        return 0.0

    # 1. combined_score (or the legacy ``score`` fallback used by some
    #    synthetic test fixtures that do not go through the evaluator).
    for key in ("combined_score", "score"):
        if key in metrics:
            try:
                val = float(metrics[key])
            except (ValueError, TypeError):
                continue
            if val == val:  # finite (NaN != NaN)
                return val

    # 2. Objective-derived scalar
    if objectives:
        total = 0.0
        ok = True
        for obj in objectives:
            raw = metrics.get(obj)
            if raw is None:
                ok = False
                break
            try:
                fv = float(raw)
            except (ValueError, TypeError):
                ok = False
                break
            if fv != fv:  # NaN
                ok = False
                break
            total += 1.0 / (1.0 + max(fv, 0.0))
        if ok:
            return total

    # 3. Hard fail
    return 0.0


def format_feature_coordinates(metrics: Dict[str, Any], feature_dimensions: List[str]) -> str:
    """
    Format feature coordinates for display in prompts

    Args:
        metrics: All metrics from evaluation
        feature_dimensions: List of MAP-Elites feature dimensions

    Returns:
        Formatted string showing feature coordinates
    """
    feature_values = []
    for dim in feature_dimensions:
        if dim in metrics:
            value = metrics[dim]
            if isinstance(value, (int, float)):
                try:
                    float_val = float(value)
                    if not (float_val != float_val):  # Check for NaN
                        feature_values.append(f"{dim}={float_val:.2f}")
                except (ValueError, TypeError, OverflowError):
                    feature_values.append(f"{dim}={value}")
            else:
                feature_values.append(f"{dim}={value}")

    if not feature_values:  # No valid feature coordinates found will return empty string
        return ""

    return ", ".join(feature_values)
