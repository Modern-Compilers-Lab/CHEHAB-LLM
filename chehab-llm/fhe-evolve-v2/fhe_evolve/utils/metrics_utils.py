"""
Safe calculation utilities for metrics containing mixed types.

Pareto-MOQD helpers: ``get_objective_vector`` extracts the objectives
used for Pareto comparison, and ``pareto_crowding_sort`` ranks programs
by NSGA-II non-dominated rank (ascending) and crowding distance
(descending). The old scalar ``get_fitness_score`` was deleted as part
of the Pareto-MOQD switch — selection now happens via the Pareto helpers
above.

Module purpose
==============
This module is the *application-level* glue between FHE-Evolve's metric
dictionaries (mixed-type, possibly partial, possibly NaN) and the *pure*
multi-objective math primitives in :mod:`fhe_evolve.utils.moqd`.

Where ``moqd.py`` knows only about ``List[float]`` objective vectors, this
module knows about :class:`fhe_evolve.api.Program` instances and
``operation_counts`` dicts and ``raw_expression_depth`` / ``rotation_share``
fields. It is the layer that *parses* metrics into something the MOQD math
can consume.

Algorithmic role
----------------
The selection pipeline of FHE-Evolve is:

    metrics dict (per program) → get_objective_vector → List[float]
                                                            │
                                                            ▼
                            pareto_crowding_sort  ←  moqd primitives
                                                            │
                                                            ▼
                                          ranked Program list

Plus a separate "structural distance" path used by the prompt sampler to
choose *diverse* parents. That path uses a richer composite metric
(:func:`structural_signature_distance`) that blends op-count cosine
distance, expression-depth gap, and rotation-share gap.

Public API
----------
* :func:`get_objective_vector`         — metrics dict → ordered float list.
* :func:`pareto_crowding_sort`         — NSGA-II rank + crowding sort.
* :func:`structural_signature_distance`— composite [0,1] structural distance.
* :func:`format_feature_coordinates`   — pretty-print MAP-Elites coords.

Used by
-------
* :class:`fhe_evolve.database.Database` — Pareto inserts, sampling, ranking.
* :mod:`fhe_evolve.process_parallel`   — per-island Pareto sort.
* :mod:`fhe_evolve.prompt.sampler`     — feature display, structural distance.
"""

import math
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# MOQD objective vector extraction
# ---------------------------------------------------------------------------

def get_objective_vector(
    metrics: Dict[str, Any],
    objectives: List[str],
) -> Optional[List[float]]:
    """Extract the objective vector from *metrics* for Pareto comparison.

    Validation rules (any failure returns ``None``):
        1. ``metrics`` is falsy or ``objectives`` is empty.
        2. Any required key is missing from ``metrics`` (``.get`` returns
           ``None``).
        3. A value cannot be coerced to ``float`` (raises
           :class:`ValueError`/:class:`TypeError`).
        4. A coerced value is NaN — detected via ``f != f`` (the canonical
           NaN-self-inequality trick).

    Returning ``None`` lets the Pareto sort treat the program as "invalid"
    and shuffle it to the back rather than crash on a partial metrics dict.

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

    Called by:
        * :func:`pareto_crowding_sort` (this module).
        * :class:`fhe_evolve.database.Database` (lines 309, 915, 916, 1016, 1447).
        * :mod:`fhe_evolve.prompt.sampler` (lines 44, 50, 84, 90).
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
            # NaN check: only NaN satisfies `x != x` (per IEEE 754).
            if fval != fval:  # NaN
                return None
            vec.append(fval)
        except (ValueError, TypeError):
            # Value was a string we could not parse, or a non-numeric type.
            return None
    return vec


# ---------------------------------------------------------------------------
# Pareto + crowding-distance ranking (NSGA-II style)
# ---------------------------------------------------------------------------

def pareto_crowding_sort(
    programs: List[Any],
    objectives: List[str],
) -> List[Any]:
    """Sort *programs* with NSGA-II logic: non-dominated rank ascending,
    ties broken by crowding distance descending.

    Programs missing any required objective fall to the back of the list,
    in their original order, so callers can still iterate over the full
    population safely.

    The first front (rank 0) is the global Pareto front of *programs*
    under minimisation of *objectives*. Within each front, boundary points
    receive ``inf`` crowding distance and therefore sort first — this
    preserves spread when callers take a top-K slice.

    Algorithm (NSGA-II, Deb et al. 2002):

        1. Split inputs into *valid* (extractable objective vector) and
           *invalid* (returns ``None``).
        2. Iteratively peel non-dominated fronts off the valid pool:
             rank-0 front = members not dominated by anything.
             rank-1 front = members not dominated by anything outside rank-0.
             …
           A degenerate-ties guard collapses all remaining points into one
           front if no fresh non-dominated point is found in an iteration
           (cannot happen with a strict Pareto definition, but we keep the
           guard to bound the loop deterministically).
        3. Within each front, compute NSGA-II crowding distances and sort
           descending so boundary (inf-distance) members come first — this
           preserves spread when downstream callers take ``[:K]``.

    Final ordering: valid programs in (rank, -crowding_distance) order,
    followed by all invalid programs in their original order.

    Args:
        programs: Iterable of objects with a ``.metrics`` attribute.
        objectives: Ordered list of metric keys (minimised).

    Returns:
        A new list ranked best-first.

    Called by:
        * :class:`fhe_evolve.database.Database` (lines 628, 660, 938, 1337,
          1389, 1432, 1443).
        * :mod:`fhe_evolve.process_parallel` (lines 331, 1866).

    Calls:
        * :func:`get_objective_vector` (this module).
        * :func:`fhe_evolve.utils.moqd.pareto_dominates`.
        * :func:`fhe_evolve.utils.moqd.crowding_distance`.
    """
    if not programs:
        return []

    # Lazy import to avoid a circular dependency between the two utils
    # modules at import time.
    from fhe_evolve.utils.moqd import pareto_dominates, crowding_distance

    # Split into "valid" (parseable objective vector) and "invalid".
    # We track valid_indices so that, after sorting in objective space, we
    # can map back to the original Program objects.
    valid_indices: List[int] = []
    objs: List[List[float]] = []
    invalid: List[Any] = []
    for i, p in enumerate(programs):
        ov = get_objective_vector(getattr(p, "metrics", {}), objectives)
        if ov is None:
            invalid.append(p)
        else:
            valid_indices.append(i)
            objs.append(list(ov))

    if not objs:
        # Nothing to sort by objectives — return invalids untouched.
        return list(invalid)

    # ---- Peel non-dominated fronts iteratively (NSGA-II step 1) ----
    n = len(objs)
    remaining = set(range(n))
    fronts: List[List[int]] = []
    while remaining:
        current_front: List[int] = []
        # A point i belongs to the current front iff no other remaining
        # point j Pareto-dominates it.
        for i in remaining:
            dominated = False
            for j in remaining:
                if i == j:
                    continue
                if pareto_dominates(objs[j], objs[i]):
                    dominated = True
                    break
            if not dominated:
                current_front.append(i)
        if not current_front:
            # Defensive: prevent infinite loop on degenerate ties (e.g. if
            # `pareto_dominates` ever returned a strict-cycle result due to
            # floating-point edge cases). Sweep the rest into one bucket.
            current_front = list(remaining)
        fronts.append(current_front)
        remaining -= set(current_front)

    # ---- Within-front crowding-distance ordering (NSGA-II step 2) ----
    sorted_programs: List[Any] = []
    for front in fronts:
        front_objs = [objs[i] for i in front]
        cds = crowding_distance(front_objs)
        # Higher crowding distance first within a front (boundary points,
        # inf, sort first because of the negation).
        ordered = sorted(zip(front, cds), key=lambda pair: -pair[1])
        for idx, _ in ordered:
            sorted_programs.append(programs[valid_indices[idx]])

    # Tail: invalids in original order — caller may still iterate them.
    sorted_programs.extend(invalid)
    return sorted_programs


# ---------------------------------------------------------------------------
# Structural signature distance (parent-sampling explore signal)
# ---------------------------------------------------------------------------

# Component weights for ``structural_signature_distance``. Tuned for parent
# sampling: op-count signature dominates (it captures the macro-shape of the
# program), expression depth provides a tree-structure signal, rotation share
# adds a small FHE-specific kicker so 0-rotation programs read as different
# from heavy-rotation programs of the same op count.
_STRUCT_W_OPS: float = 0.6
_STRUCT_W_DEPTH: float = 0.3
_STRUCT_W_ROT: float = 0.1


def _cosine_op_distance(ops_a: Dict[str, Any], ops_b: Dict[str, Any]) -> float:
    """Cosine distance over op-count vectors. Range [0, 1] for non-negative
    counts. Returns 0 when either side has no recognised ops (no signal).

    Formula:

        sim     = (Σ_k a_k * b_k) / (sqrt(Σ_k a_k^2) * sqrt(Σ_k b_k^2))
        d_cos   = 1 - sim

    For non-negative count vectors, ``sim ∈ [0, 1]`` so ``d_cos ∈ [0, 1]``;
    we additionally clamp to that range to absorb floating-point drift.

    Why cosine (vs. the min-max-normalised Manhattan distance used by
    :func:`fhe_evolve.utils.code_utils.max_min_structural_selection`)?
    Cosine is *scale-invariant* — two programs with the same op-mix but
    different overall sizes (e.g. unrolling factor) read as *similar*.
    That is the right notion of distance for the parent-sampling explore
    signal where we want different *shapes*, not different sizes.

    Args:
        ops_a: ``operation_counts`` dict for program A. May be empty.
        ops_b: Same for program B.

    Returns:
        Float in ``[0, 1]``. ``0.0`` means cosine-identical (or no signal).

    Called by:
        * :func:`structural_signature_distance` (this module).
    """
    # No ops on either side → no structural signal → distance is 0.
    if not ops_a or not ops_b:
        return 0.0
    keys = set(ops_a) | set(ops_b)
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for k in keys:
        try:
            ca = float(ops_a.get(k, 0) or 0)
            cb = float(ops_b.get(k, 0) or 0)
        except (TypeError, ValueError):
            # Skip keys whose values are non-numeric (defensive).
            continue
        dot += ca * cb
        norm_a += ca * ca
        norm_b += cb * cb
    if norm_a <= 0 or norm_b <= 0:
        # Zero-norm vector → cosine undefined; treat as no signal.
        return 0.0
    sim = dot / (math.sqrt(norm_a) * math.sqrt(norm_b))
    # Clamp to [0,1] to absorb FP drift before subtracting.
    sim = max(0.0, min(1.0, sim))
    return 1.0 - sim


def structural_signature_distance(
    metrics_a: Dict[str, Any],
    metrics_b: Dict[str, Any],
) -> float:
    """Composite structural distance between two programs in [0, 1].

    Components:
      * ``d_ops`` (weight 0.6) — cosine distance over ``operation_counts``
      * ``d_depth`` (weight 0.3) — relative ``raw_expression_depth`` gap
      * ``d_rot`` (weight 0.1) — absolute ``rotation_share`` gap

    Final formula:

        D = 0.6 * d_ops + 0.3 * d_depth + 0.1 * d_rot

    Component derivations:
        * d_ops    = cosine_distance(op_count_vec_a, op_count_vec_b)  ∈ [0,1]
        * d_depth  = min(1, |depth_a - depth_b| / max(|depth_a|, |depth_b|, 1))
        * d_rot    = min(1, |rot_share_a - rot_share_b|)

    Each component is independently clamped to ``[0, 1]`` and the weights
    sum to 1.0, so the composite is also in ``[0, 1]``. Missing values for
    any component contribute 0 (no signal) so the metric degrades smoothly
    on partially populated dicts.

    All three are computed from the cached metrics dict; no AST walk is
    required. Missing components contribute 0 (no signal), so partially
    populated metric dicts degrade gracefully instead of raising.

    Args:
        metrics_a: A program's ``metrics`` dict.
        metrics_b: Another program's ``metrics`` dict.

    Returns:
        Float in ``[0, 1]``; 0 = identical (or no signal), 1 = maximally
        different on every component.

    Called by:
        * :class:`fhe_evolve.database.Database` (lines 526, 1147, 1150).
        * :mod:`fhe_evolve.prompt.sampler` (lines 308, 338).
        * Tests in ``tests/test_structural_distance.py``.

    Calls:
        * :func:`_cosine_op_distance` (this module).
    """
    if not isinstance(metrics_a, dict) or not isinstance(metrics_b, dict):
        return 0.0

    # Component 1: op-mix cosine distance (the dominant signal).
    d_ops = _cosine_op_distance(
        metrics_a.get("operation_counts") or {},
        metrics_b.get("operation_counts") or {},
    )

    # Component 2: relative expression-depth gap, clamped to [0,1].
    da = metrics_a.get("raw_expression_depth")
    db = metrics_b.get("raw_expression_depth")
    if isinstance(da, (int, float)) and isinstance(db, (int, float)):
        # max(..., 1.0) prevents div-by-zero when both depths are 0.
        denom = max(abs(float(da)), abs(float(db)), 1.0)
        d_depth = min(1.0, abs(float(da) - float(db)) / denom)
    else:
        d_depth = 0.0

    # Component 3: rotation-share gap. rotation_share is already in [0,1],
    # so the absolute gap is in [0,1] and the min() is just defensive.
    ra = metrics_a.get("rotation_share")
    rb = metrics_b.get("rotation_share")
    if isinstance(ra, (int, float)) and isinstance(rb, (int, float)):
        d_rot = min(1.0, abs(float(ra) - float(rb)))
    else:
        d_rot = 0.0

    # Weighted sum; weights chosen empirically (see _STRUCT_W_* constants).
    return _STRUCT_W_OPS * d_ops + _STRUCT_W_DEPTH * d_depth + _STRUCT_W_ROT * d_rot


def format_feature_coordinates(metrics: Dict[str, Any], feature_dimensions: List[str]) -> str:
    """Format feature coordinates for display in prompts.

    Renders the program's MAP-Elites coordinates as a single human-readable
    string, e.g. ``"raw_mul_depth=3.00, raw_weighted_cost=12.50"``. The two
    decimal places matter for prompt determinism — the same coordinates
    should always print the same way.

    Args:
        metrics: All metrics from evaluation.
        feature_dimensions: List of MAP-Elites feature dimensions to render
            (rendered in the order they appear here).

    Returns:
        Comma-joined ``"key=value"`` pairs, or ``""`` if no dimensions could
        be formatted (caller can detect "no coords" via empty string).

    Called by:
        * :mod:`fhe_evolve.prompt.sampler` (lines 688, 936) — embeds feature
          coords into LLM prompts so the model knows the program's niche.
    """
    feature_values = []
    for dim in feature_dimensions:
        if dim in metrics:
            value = metrics[dim]
            if isinstance(value, (int, float)):
                try:
                    float_val = float(value)
                    # NaN-safe display: skip NaN values rather than printing
                    # "nan" into the prompt.
                    if not (float_val != float_val):  # Check for NaN
                        feature_values.append(f"{dim}={float_val:.2f}")
                except (ValueError, TypeError, OverflowError):
                    # Fallback to the raw value if float coercion fails.
                    feature_values.append(f"{dim}={value}")
            else:
                # Non-numeric features (rare) stringify directly.
                feature_values.append(f"{dim}={value}")

    if not feature_values:  # No valid feature coordinates found will return empty string
        return ""

    return ", ".join(feature_values)
