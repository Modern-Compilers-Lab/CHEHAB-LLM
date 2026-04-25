"""
Utility functions for formatting output.

This module hosts small, dependency-free helpers used to render program
metric dictionaries into human-readable, log-friendly strings.

The FHE-Evolve evaluator (``fhe_evolve.evaluator``) and the main
evolutionary loop (``fhe_evolve.controller``) attach a ``metrics`` dict
to every ``Program`` object, where keys are metric names (e.g.
``correctness``, ``raw_mul_depth``, ``raw_weighted_cost``,
``rotation_share``) and values may be **numeric** (int/float) or
**non-numeric** (strings such as error messages, status flags, etc.).
A naive ``f"{name}={value:.4f}"`` formatter therefore raises ``TypeError``
or ``ValueError`` on string-valued metrics. The two helpers in this
module isolate the formatting concern from the calling code so logging
remains crash-safe regardless of metric value types.

The helpers are intentionally:
    * Pure (no I/O, no global state).
    * Tolerant (silently fall back to ``str(value)`` on bad inputs).
    * Side-effect free (return the formatted string; caller decides where
      to send it — normally ``logger.info`` / ``logger.warning``).

Public API:
    - ``format_metrics_safe(metrics)``: render a single metrics dict.
    - ``format_improvement_safe(parent_metrics, child_metrics)``: render
      the per-key delta (child - parent) for numeric metrics only.

The module is also re-exported through ``fhe_evolve.utils.__init__`` so
external callers can import it as ``from fhe_evolve.utils import
format_metrics_safe``.
"""

from typing import Any, Dict


def format_metrics_safe(metrics: Dict[str, Any]) -> str:
    """
    Safely format metrics dictionary for logging, handling both numeric and string values.

    Iterates over the ``metrics`` mapping and produces a comma-separated
    ``key=value`` string. Numeric values (``int`` / ``float``) are formatted
    with four decimal places (``%.4f``). Anything else (strings, ``None``,
    nested dicts/lists, ...) is rendered with the default ``str()`` so the
    caller never has to worry about ``TypeError`` from format-spec mismatch.
    If ``%.4f`` itself fails for an unexpected numeric subclass, the function
    falls back to plain string conversion.

    The function is the canonical "log this metrics dict" helper used by
    the controller's status banners and the evaluator's per-program
    summary lines.

    Args:
        metrics: Dictionary of metric names to values. May be ``None`` /
            empty, in which case an empty string is returned. Values may
            be of any type; only numeric types receive ``%.4f`` formatting.

    Returns:
        Formatted string representation of metrics. Empty string when the
        input is empty or falsy. Otherwise of the form
        ``"name1=0.1234, name2=foo, name3=42.0000"``.

    Raises:
        Nothing. The function is intentionally crash-proof: any per-value
        formatting failure is caught and falls back to ``str(value)``.

    Called by:
        - ``fhe_evolve.evaluator`` (line ~203): per-program metrics log line.
        - ``fhe_evolve.controller`` (lines ~271, ~367, ~372, ~529):
          initial-program log, best-program selection log, and
          checkpoint-save log.
        - Re-exported via ``fhe_evolve.utils.__init__``.

    Calls:
        Only Python builtins (``isinstance``, ``str``, f-strings, ``join``).
    """
    # Defensive early exit: ``None`` and empty dicts both render as "".
    # This keeps log lines clean when an evaluator returns no metrics
    # (e.g. a hard-failed compilation that produced no measurable values).
    if not metrics:
        return ""

    # Accumulate per-metric "key=value" pieces; we will join with ", " at end.
    formatted_parts = []
    for name, value in metrics.items():
        # Check if value is numeric (int, float)
        # NOTE: ``bool`` is a subclass of ``int`` in Python, so booleans
        # will land in the numeric branch and render as ``1.0000`` /
        # ``0.0000``. Callers that need True/False rendering should
        # pre-stringify the value before passing it in.
        if isinstance(value, (int, float)):
            try:
                # Only apply float formatting to numeric values
                # The ``%.4f`` width matches the precision used by the
                # rest of the project (controller status banners,
                # evaluator metrics line) so logs remain visually aligned.
                formatted_parts.append(f"{name}={value:.4f}")
            except (ValueError, TypeError):
                # Fallback to string representation if formatting fails
                # This branch is defensive: it triggers for exotic
                # numeric subclasses (e.g. numpy NaN/Inf in pathological
                # configurations) where ``%.4f`` raises.
                formatted_parts.append(f"{name}={value}")
        else:
            # For non-numeric values (strings, etc.), just convert to string
            # Examples: ``status="failed"``, ``error="timeout"``,
            # ``language="veclang"`` — passed through verbatim.
            formatted_parts.append(f"{name}={value}")

    return ", ".join(formatted_parts)


def format_improvement_safe(parent_metrics: Dict[str, Any], child_metrics: Dict[str, Any]) -> str:
    """
    Safely format improvement metrics for logging.

    Computes the per-metric delta ``child - parent`` for every key that
    exists in **both** dictionaries **and** whose values are both numeric.
    Non-numeric values, missing keys, and asymmetric keys are silently
    skipped (they cannot form a meaningful delta). The deltas are
    rendered with sign (``%+.4f``) so a positive delta reads ``+0.1234``
    and a regression reads ``-0.5000`` — important for at-a-glance
    interpretation in mixed-objective logs.

    Note: ``+`` always means "child > parent" — whether that is a
    *good* outcome depends on the metric's optimization direction
    (e.g. ``correctness`` is maximized, but ``raw_mul_depth`` is
    minimized). The renderer is direction-agnostic and reports raw
    arithmetic difference only.

    Args:
        parent_metrics: Parent program metrics. Keys are metric names,
            values may be of any type. ``None`` / empty triggers an
            early empty-string return.
        child_metrics: Child program metrics. Same shape as
            ``parent_metrics``. ``None`` / empty triggers an empty-string
            return.

    Returns:
        Formatted string representation of improvements. Empty string
        when either input is empty or when no metrics overlap on
        numeric values. Otherwise of the form
        ``"correctness=+0.0500, raw_mul_depth=-2.0000"``.

    Raises:
        Nothing. Per-key arithmetic failures (very rare) are caught and
        the offending metric is dropped from the output.

    Called by:
        - Re-exported via ``fhe_evolve.utils.__init__`` (``__all__``).
        - Available to log sites in the evolutionary loop, although the
          current callers (controller / evaluator) prefer
          ``format_metrics_safe`` and let
          ``EvolutionTrace.calculate_improvement()`` handle the
          structured-delta path.

    Calls:
        Only Python builtins (``isinstance``, arithmetic, f-strings,
        ``join``).
    """
    # Either side missing/empty -> there is nothing to compare; bail early.
    if not parent_metrics or not child_metrics:
        return ""

    # Collect "metric=+/-delta" fragments; we walk the *child* keyset on
    # purpose: any new metric the child has that the parent doesn't is
    # ignored (we cannot compute a delta against a missing baseline),
    # and any metric the parent had that the child dropped is also
    # ignored (it doesn't appear in the iteration).
    improvement_parts = []
    for metric, child_value in child_metrics.items():
        if metric in parent_metrics:
            parent_value = parent_metrics[metric]
            # Only calculate improvement for numeric values
            # Type check is intentionally on BOTH sides -- a metric that
            # was numeric in the parent but became a status string in
            # the child (or vice versa) cannot form an arithmetic delta
            # and is silently skipped.
            if isinstance(child_value, (int, float)) and isinstance(parent_value, (int, float)):
                try:
                    diff = child_value - parent_value
                    # ``%+.4f`` forces an explicit sign so the reader
                    # immediately sees direction (improvement vs
                    # regression in raw arithmetic terms).
                    improvement_parts.append(f"{metric}={diff:+.4f}")
                except (ValueError, TypeError):
                    # Skip non-numeric comparisons
                    # Defensive: shouldn't normally trigger because the
                    # ``isinstance`` guard above is strict, but kept for
                    # robustness against odd numeric subclasses.
                    continue

    return ", ".join(improvement_parts)
