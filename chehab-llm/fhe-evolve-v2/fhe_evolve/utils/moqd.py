"""
Multi-Objective Quality-Diversity (MOQD) utilities.

Provides Pareto dominance, crowding distance, 2-D hypervolume, and
MOQD-score computation for the MAP-Elites archive.

Reference:
  Pierrot et al., "Multi-Objective Quality Diversity Optimization", GECCO 2022.
  Janmohamed et al., "MOME-PGX", GECCO 2023.

Design decisions
================
* Objectives are represented as ``List[float]`` where **lower is better**
  (minimisation).  This matches the FHE domain where we minimise
  multiplicative_depth and weighted_execution_cost.
* ``hypervolume_2d`` expects a **reference (nadir) point** that is dominated
  by all solutions (i.e. worse than all on every objective).  The
  hypervolume is the area between the Pareto front and this reference.
* ``crowding_distance`` uses the standard NSGA-II definition: boundary
  solutions receive ``float('inf')``; interior solutions receive the
  normalised Manhattan distance between their neighbours in objective
  space.

Algorithm overview
==================
This module is the *pure-math* layer of FHE-Evolve's selection pipeline.
The application layer (:mod:`fhe_evolve.utils.metrics_utils`,
:class:`fhe_evolve.database.Database`) handles parsing metrics and gluing
to :class:`Program` objects; here we deal only in lists of floats.

The MOQD framework (Pierrot et al. 2022) extends MAP-Elites by storing a
*Pareto front* of solutions in each MAP-Elites cell, instead of a single
elite. The cell is identified by the program's "feature descriptor" (e.g.
``raw_expression_depth``, ``rotation_share`` discretised into a grid).
Within a cell, solutions trade off the optimisation *objectives* (in our
case ``raw_mul_depth`` and ``raw_weighted_cost`` — both minimised).

Key concepts implemented here
-----------------------------
1. **Pareto dominance** (:func:`pareto_dominates`): a partial order over
   objective vectors. Encodes "strictly better" under minimisation.
2. **Non-dominated sort** (:func:`non_dominated_sort`): extract the rank-0
   front from a set of points.
3. **Crowding distance** (:func:`crowding_distance`,
   :func:`min_crowding_index`): NSGA-II diversity metric used both for
   *eviction* (when a Pareto front overflows) and for *spread-aware sorting*
   inside each rank.
4. **2-D hypervolume** (:func:`hypervolume_2d`): exact area integral
   between a Pareto front and a reference (nadir) point. Used as the
   per-cell "quality" measure.
5. **MOQD-score** (:func:`moqd_score`): sum of per-cell hypervolumes —
   the headline scalar that captures coverage × spread × per-cell quality
   in one number.
6. **Pareto-front update** (:func:`update_pareto_front`): MOME-PGX-style
   bounded-size cell update with crowding-distance eviction.

Used by
-------
* :class:`fhe_evolve.database.Database` — every program insertion calls
  :func:`update_pareto_front`; archive metrics call :func:`moqd_score` and
  :func:`global_hypervolume`.
* :mod:`fhe_evolve.utils.metrics_utils` — :func:`pareto_dominates` and
  :func:`crowding_distance` power the program-level NSGA-II sort.
* :mod:`fhe_evolve.prompt.sampler` — :func:`pareto_dominates` filters
  inspirations.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Pareto dominance (minimisation)
# ---------------------------------------------------------------------------

def pareto_dominates(a: List[float], b: List[float]) -> bool:
    """Return True if *a* Pareto-dominates *b* (all objectives minimised).

    *a* dominates *b* iff:
      - a[i] <= b[i] for all i, AND
      - a[i] <  b[i] for at least one i.

    This is the canonical (strict) Pareto dominance relation under
    minimisation. Equivalently: ``a`` is no worse than ``b`` on any axis
    AND strictly better on at least one. The relation is irreflexive,
    asymmetric, and transitive — i.e. a *strict partial order*.

    Mathematical definition (with m objectives):

        a ≺ b   ⇔   (∀i ∈ [0,m). a[i] ≤ b[i])  ∧  (∃i. a[i] < b[i])

    Algorithmic note: the loop short-circuits as soon as we find any
    coordinate where ``a > b`` (cannot dominate) or once we have detected
    at least one strict-less coordinate (which is necessary, not yet
    sufficient — we still need to check the remainder for any violation).

    Args:
        a: First objective vector (lower-is-better).
        b: Second objective vector. Must have ``len(a) == len(b)``.

    Returns:
        ``True`` if ``a`` Pareto-dominates ``b``; else ``False``. Returns
        ``False`` for the equality case (``a == b``) — equal solutions do
        NOT dominate each other.

    Called by:
        * :func:`non_dominated_sort` (this module).
        * :func:`update_pareto_front` (this module).
        * :func:`fhe_evolve.utils.metrics_utils.pareto_crowding_sort`.
        * :class:`fhe_evolve.database.Database` (lines 907, 923, 1445, 1456).
        * :mod:`fhe_evolve.prompt.sampler` (line 53) — filters inspirations.
    """
    at_least_one_strict = False
    # zip stops at the shorter sequence — assumes inputs are equal length.
    for ai, bi in zip(a, b):
        if ai > bi:
            # Any single axis where `a` is worse → cannot dominate.
            return False
        if ai < bi:
            # Mark the strict-less requirement satisfied.
            at_least_one_strict = True
    # All axes ≤; need at least one strict-less to qualify as dominance.
    return at_least_one_strict


def non_dominated_sort(points: List[List[float]]) -> List[int]:
    """Return indices of non-dominated points in *points* (minimisation).

    Extracts the rank-0 Pareto front of ``points``: the set of vectors that
    no other vector dominates. Used directly to compute global hypervolume
    over the union of cell-fronts (see :func:`global_hypervolume`).

    Algorithm (naïve O(n^2) double-loop, but with two micro-optimisations):

        1. ``dominated[i]`` records whether point ``i`` has been found to be
           dominated by *some* other point.
        2. We skip both the outer ``i`` if it is already known dominated
           AND the inner ``j`` if ``j`` is already dominated — there is no
           point in checking whether a known-dominated point dominates ``i``,
           because Pareto dominance is transitive: if ``j`` is dominated by
           some ``k``, and ``j`` would dominate ``i``, then ``k`` would also
           dominate ``i``, so ``i`` will be marked anyway.

    For typical Pareto front sizes used here (tens to low-hundreds of
    points), this is fast enough; replace with Kung's algorithm (O(n log n)
    in 2-D, O(n log^(d-1) n) in higher D) if profiling demands it.

    Args:
        points: List of objective vectors (minimised, equal length).

    Returns:
        Sorted list of indices into ``points`` for the non-dominated set.

    Called by:
        * :func:`global_hypervolume` (this module).
        * :class:`fhe_evolve.database.Database` (line 1023).

    Calls:
        * :func:`pareto_dominates`.
    """
    n = len(points)
    dominated = [False] * n
    for i in range(n):
        if dominated[i]:
            # Already known to be dominated — skip (the result list filters
            # these out anyway).
            continue
        for j in range(n):
            if i == j or dominated[j]:
                # Skip self-comparison and skip already-dominated j (see
                # transitivity argument in the docstring).
                continue
            if pareto_dominates(points[j], points[i]):
                # Mark i as dominated and break (no need to keep scanning).
                dominated[i] = True
                break
    return [i for i in range(n) if not dominated[i]]


# ---------------------------------------------------------------------------
# Crowding distance (NSGA-II style)
# ---------------------------------------------------------------------------

def crowding_distance(objectives: List[List[float]]) -> List[float]:
    """Compute crowding distance for a set of objective vectors.

    Standard NSGA-II crowding distance (Deb et al. 2002). For each
    objective ``m``:

        1. Sort solutions by objective ``m`` ascending.
        2. The boundary solutions (smallest and largest on ``m``) receive
           ``+∞`` distance — they are "infinitely isolated" on this axis.
        3. Each interior solution ``i`` accumulates:

               cd[i] += (m[next(i)] - m[prev(i)]) / (m_max - m_min)

           where ``next(i)`` and ``prev(i)`` are the neighbours in the
           sort. Division by the per-axis span normalises so all
           objectives contribute on the same scale, regardless of unit.

        4. The final crowding distance is the sum across all objectives.

    The metric measures how isolated a solution is along the Pareto front.
    Solutions in sparse regions get higher crowding distance, so evicting
    the *lowest* crowding-distance solution removes from the most crowded
    region — preserving spread (see :func:`min_crowding_index`).

    Edge cases handled:
        * ``n <= 2``: every solution is a boundary, return ``[inf]*n``.
        * ``span < 1e-15`` (all-equal on this axis): skip — division would
          be unstable, and a degenerate axis carries no diversity signal.

    Parameters
    ----------
    objectives : list of objective vectors (each a list of floats, lower-is-better).

    Returns
    -------
    list of float – crowding distance for each solution, same order as input.
    Boundary solutions receive ``float('inf')``.

    Called by:
        * :func:`min_crowding_index` (this module).
        * :func:`fhe_evolve.utils.metrics_utils.pareto_crowding_sort`.
        * :class:`fhe_evolve.database.Database` (lines 1027, 1135).
    """
    n = len(objectives)
    if n <= 2:
        # With ≤2 points every point is a boundary — give all +inf so any
        # downstream eviction step treats them as un-evictable.
        return [float("inf")] * n

    num_obj = len(objectives[0])
    distances = [0.0] * n

    for m in range(num_obj):
        # Sort indices by objective m ascending — gives us the order in
        # which neighbours appear along this axis.
        sorted_idx = sorted(range(n), key=lambda i: objectives[i][m])

        # Range for normalisation: span of this objective across the set.
        obj_min = objectives[sorted_idx[0]][m]
        obj_max = objectives[sorted_idx[-1]][m]
        span = obj_max - obj_min

        # Boundary solutions → infinite distance (NSGA-II convention).
        # Note: this overwrites any prior accumulated value, but that's
        # fine — once a solution is a boundary on ANY axis it is +inf.
        distances[sorted_idx[0]] = float("inf")
        distances[sorted_idx[-1]] = float("inf")

        if span < 1e-15:
            # Degenerate axis (all values equal) — no signal here.
            # Tiny epsilon guards against pathological FP differences.
            continue

        # Interior solutions: accumulate normalised neighbour-gap.
        for k in range(1, n - 1):
            i = sorted_idx[k]
            prev_val = objectives[sorted_idx[k - 1]][m]
            next_val = objectives[sorted_idx[k + 1]][m]
            # NSGA-II crowding contribution from objective m.
            distances[i] += (next_val - prev_val) / span

    return distances


def min_crowding_index(objectives: List[List[float]]) -> int:
    """Return the index of the solution with the smallest crowding distance.

    Used to decide which solution to evict when a Pareto front exceeds its
    size limit. The smallest-crowding-distance solution sits in the most
    crowded region of objective space, so removing it preserves spread.

    Tie-break: ``min(range, key=...)`` returns the *first* index that
    achieves the minimum, giving deterministic behaviour on ties.

    Args:
        objectives: List of objective vectors (lower-is-better).

    Returns:
        Index in ``[0, len(objectives))`` of the most-crowded solution.

    Called by:
        * :func:`update_pareto_front` (this module).

    Calls:
        * :func:`crowding_distance`.
    """
    cd = crowding_distance(objectives)
    return min(range(len(cd)), key=lambda i: cd[i])


# ---------------------------------------------------------------------------
# Hypervolume (2-D, exact)
# ---------------------------------------------------------------------------

def hypervolume_2d(
    front: List[List[float]],
    ref: List[float],
) -> float:
    """Compute the exact 2-D hypervolume of *front* w.r.t. *ref*.

    The 2-D hypervolume indicator (Zitzler & Thiele 1998) measures the
    *area dominated* by the Pareto front in objective space, bounded above
    by the reference (nadir) point. Larger values indicate a better front
    — both *closer to the origin* (better quality on both axes) and *more
    spread out* (more diverse trade-offs).

    Geometric construction (under minimisation, ref is upper-right):

        For points sorted by obj1 ascending, the dominated region is a
        staircase descending in obj2. We decompose it into ``n`` axis-
        aligned rectangles, where rectangle ``i`` has:

            width_i  = (x_{i+1} - x_i)   (or ref.x for the last point)
            height_i = (ref.y - y_i)

        Total area = Σ width_i × height_i.

    Algorithm (sweep-line in 2-D):

        1. Filter out any points that don't dominate the reference (they
           contribute zero to the dominated region).
        2. Sort by obj1 ascending.
        3. Keep only the 2-D Pareto front via :func:`_extract_2d_front`
           (a single left-to-right pass that drops anything not strictly
           better on obj2 than its predecessor).
        4. Sweep across the sorted front: each point ``p_i`` contributes
           a rectangle from ``p_i.x`` to ``p_{i+1}.x`` (or ``ref.x`` for
           the last point), with height ``ref.y - p_i.y``.

    Parameters
    ----------
    front : non-dominated set, each element is ``[obj1, obj2]`` (minimised).
    ref : reference (nadir) point ``[r1, r2]`` that is worse than every point
          in *front* on both objectives.

    Returns
    -------
    Hypervolume indicator (area between front and reference point).
    Points that do not dominate *ref* are ignored.

    Complexity: O(n log n) where n = len(front).

    Called by:
        * :func:`moqd_score` (this module).
        * :func:`global_hypervolume` (this module).
        * :class:`fhe_evolve.database.Database` (lines 1093, and re-exported
          imports at line 37 / 1060).
    """
    if not front:
        return 0.0

    # Filter to points that dominate the reference on both objectives.
    # A point above ref.x or above ref.y contributes 0 to the dominated
    # region, so safely drop it before doing further work.
    valid = [p for p in front if p[0] <= ref[0] and p[1] <= ref[1]]
    if not valid:
        return 0.0

    # Sort by obj1 ascending then extract the 2-D non-dominated subset.
    # _extract_2d_front operates in O(n) on the sorted input.
    valid.sort(key=lambda p: p[0])
    valid_nd = _extract_2d_front(valid)
    if not valid_nd:
        return 0.0

    # Sweep: each point contributes a rectangle extending rightward to the
    # next point (or the reference) and upward to the reference.
    hv = 0.0
    for i, p in enumerate(valid_nd):
        # Right edge: next point's x, or the reference's x for the last.
        x_right = valid_nd[i + 1][0] if i + 1 < len(valid_nd) else ref[0]
        width = x_right - p[0]
        height = ref[1] - p[1]
        # Defensive: skip degenerate rectangles (width or height <= 0).
        if width > 0 and height > 0:
            hv += width * height

    return hv


def _extract_2d_front(sorted_by_x: List[List[float]]) -> List[List[float]]:
    """Given points sorted by x (obj1), extract the 2-D Pareto front.

    Single-pass O(n) algorithm: walk left to right and keep any point
    whose ``y`` (obj2) is strictly less than the best ``y`` seen so far.
    Because the input is x-sorted ascending, "lower y than best so far"
    is equivalent to "no preceding point dominates this one on either
    axis" — which is the 2-D Pareto definition.

    Args:
        sorted_by_x: Points already sorted by their first coordinate ascending.

    Returns:
        The 2-D non-dominated subset, in x-sorted order, ready for the
        hypervolume sweep.

    Called by:
        * :func:`hypervolume_2d` (this module).
    """
    front = []
    best_y = float("inf")
    for p in sorted_by_x:
        # Strict-less keeps the *first* point at any tied x and drops any
        # subsequent x-tied points (which would be dominated by the first).
        if p[1] < best_y:
            front.append(p)
            best_y = p[1]
    return front


# ---------------------------------------------------------------------------
# MOQD-score
# ---------------------------------------------------------------------------

def moqd_score(
    cell_fronts: Dict[str, List[List[float]]],
    ref: List[float],
) -> float:
    """Compute the MOQD-score: sum of per-cell hypervolumes.

    The MOQD-score (Pierrot et al. 2022) is the headline aggregate metric
    of a Multi-Objective Quality-Diversity archive. Formula:

        MOQD = Σ_{c ∈ cells, front_c ≠ ∅}  HV(front_c, ref)

    This metric simultaneously rewards:
      - **Coverage / quality-diversity**: filling more cells adds more
        non-zero terms to the sum.
      - **Quality**: improving the Pareto front within a cell increases
        that cell's HV term.
      - **Spread across objective space**: a wider Pareto front per cell
        yields a larger HV via the rectangle decomposition.

    Note on additivity: per-cell HVs are summed *without* deduplicating
    the dominated regions across cells. Two cells might both dominate
    parts of the same area; that double-counting is intentional in the
    MOQD definition because "the same trade-off achieved in two niches"
    is genuinely two distinct elites of interest. For the
    de-duplicated metric see :func:`global_hypervolume`.

    Parameters
    ----------
    cell_fronts : mapping from cell key to the list of objective vectors
                  stored in that cell's Pareto front.
    ref : reference (nadir) point for hypervolume computation.

    Returns
    -------
    MOQD-score = Σ_cells HV(cell_front, ref).

    Called by:
        * :class:`fhe_evolve.database.Database._compute_moqd_score` and
          :class:`fhe_evolve.database.Database.get_moqd_score` (line 849,
          1600). Surfaced through ``database.moqd_score`` and the run
          summary; ultimately exposed in ``EvolutionResult.moqd_score``.

    Calls:
        * :func:`hypervolume_2d`.
    """
    total = 0.0
    # Iterate cells and add each cell's HV. Empty cells contribute 0 by
    # definition (skip).
    for front in cell_fronts.values():
        if front:
            total += hypervolume_2d(front, ref)
    return total


def relative_moqd_delta(
    moqd_before: float, moqd_after: float, epsilon: float = 1e-8,
) -> float:
    """Relative MOQD-score change between two snapshots.

    Single source of truth for the formula

        delta = (moqd_after - moqd_before) / (abs(moqd_before) + epsilon)

    used by both the adaptive update path
    (:meth:`fhe_evolve.adaptive.AdaptiveController.update_state`) and the
    early-stopping plateau check in
    :class:`fhe_evolve.process_parallel.ProcessParallelController`.
    Centralising the math prevents the silent-divergence failure mode
    where one site changes and the other doesn't, leaving early
    stopping consuming a different signal than the controller.

    Non-negative in normal operation — archive insertion is monotone
    so ``moqd_after >= moqd_before``.

    Args:
        moqd_before: MOQD score before the candidate insert.
        moqd_after: MOQD score after the candidate insert.
        epsilon: Numerical floor for the denominator (typically
            ``adaptive_controller.config.epsilon``; default ``1e-8``
            matches the controller's default).
    """
    return (moqd_after - moqd_before) / (abs(moqd_before) + epsilon)


def global_hypervolume(
    cell_fronts: Dict[str, List[List[float]]],
    ref: List[float],
) -> float:
    """Compute hypervolume of the union of all per-cell fronts.

    Merges all Pareto fronts, extracts the global non-dominated set,
    then computes its hypervolume.

    This is the *de-duplicated* counterpart to :func:`moqd_score`: the
    answer to "how good is the *best* trade-off front the archive has
    found, ignoring which niche it lives in?". When the archive is
    dominated by a single niche, ``global_hypervolume ≈ HV(that niche)``
    while ``moqd_score`` continues to grow as new niches discover their
    own (possibly inferior) Pareto fronts.

    Algorithm:
        1. Concatenate all per-cell points.
        2. :func:`non_dominated_sort` to get the global Pareto front.
        3. :func:`hypervolume_2d` on the global front.

    Args:
        cell_fronts: Mapping ``cell_key → list of objective vectors``.
        ref: Reference (nadir) point.

    Returns:
        Hypervolume of the union front; ``0.0`` if no points.

    Called by:
        * :class:`fhe_evolve.database.Database.get_global_hypervolume`
          (line 1611). Exposed in ``database`` summary as
          ``"global_hypervolume"``.

    Calls:
        * :func:`non_dominated_sort`.
        * :func:`hypervolume_2d`.
    """
    all_points: List[List[float]] = []
    # Flatten all per-cell fronts into one big list.
    for front in cell_fronts.values():
        all_points.extend(front)
    if not all_points:
        return 0.0

    # Extract global Pareto front (the union may contain dominated points
    # because cells were independently maintained).
    nd_idx = non_dominated_sort(all_points)
    global_front = [all_points[i] for i in nd_idx]
    return hypervolume_2d(global_front, ref)


# ---------------------------------------------------------------------------
# Pareto-front management helpers
# ---------------------------------------------------------------------------

def update_pareto_front(
    front_objectives: List[List[float]],
    front_ids: List[str],
    candidate_objectives: List[float],
    candidate_id: str,
    max_size: int = 15,
) -> Tuple[List[List[float]], List[str], List[str]]:
    """Insert *candidate* into a bounded Pareto front.

    Replacement rule for one MAP-Elites cell, MOME-PGX-style (Janmohamed
    et al. 2023). Each cell maintains a *bounded-size* Pareto front so
    that memory does not grow without bound while still preserving the
    front's diversity.

    Algorithm (MOME-PGX style):
        1. **Reject if dominated.** If any existing front member
           Pareto-dominates the candidate, the candidate is non-improving
           — return the front unchanged.
        2. **Prune members dominated by candidate.** Sweep the existing
           front; any member ``m`` with ``candidate ≺ m`` is evicted.
           This keeps the front internally non-dominated.
        3. **Insert** the candidate (it is now non-dominated relative to
           the post-prune front by construction of step 1).
        4. **Crowding-distance eviction loop.** While ``len(front) >
           max_size``, drop the member with the smallest crowding
           distance — i.e. the most crowded, the one whose removal
           preserves spread best.

    Why this rule? It is the *minimal* update that keeps the cell-front
    (a) Pareto-non-dominated, (b) bounded, and (c) diversity-preserving.
    The crowding-distance eviction mirrors the NSGA-II selection used
    elsewhere, so adding a candidate never *reduces* coverage of the
    front's range.

    Parameters
    ----------
    front_objectives : current objective vectors in the front.
    front_ids : program IDs corresponding to each vector.
    candidate_objectives : objective vector of the candidate.
    candidate_id : program ID of the candidate.
    max_size : maximum number of solutions per cell.

    Returns
    -------
    (new_objectives, new_ids, evicted_ids)
        *evicted_ids* contains IDs of programs removed (dominated or crowded-out).

    Called by:
        * :class:`fhe_evolve.database.Database.add_program` (line 334).
          Each successful add updates exactly one cell's Pareto front via
          this function and uses ``evicted_ids`` to mark the corresponding
          programs for archive removal.

    Calls:
        * :func:`pareto_dominates` (Steps 1, 2).
        * :func:`min_crowding_index` (Step 4).
    """
    evicted: List[str] = []

    # ---- Step 1: reject if candidate is dominated by any existing member ----
    for obj in front_objectives:
        if pareto_dominates(obj, candidate_objectives):
            # Candidate strictly worse — leave the front untouched.
            return front_objectives, front_ids, evicted

    # ---- Step 2: prune members dominated by candidate ----
    # We rebuild new_objs/new_ids to avoid in-place index shuffling.
    new_objs: List[List[float]] = []
    new_ids: List[str] = []
    for obj, pid in zip(front_objectives, front_ids):
        if pareto_dominates(candidate_objectives, obj):
            # Existing member is strictly worse than candidate → evict.
            evicted.append(pid)
        else:
            # Keep — it is mutually non-dominated with candidate.
            new_objs.append(obj)
            new_ids.append(pid)

    # ---- Step 3: insert candidate ----
    # We copy the objective list so caller mutations cannot leak in.
    new_objs.append(list(candidate_objectives))
    new_ids.append(candidate_id)

    # ---- Step 4: crowding-distance eviction loop ----
    # Keep evicting the most-crowded member until size is within bound.
    while len(new_objs) > max_size:
        idx = min_crowding_index(new_objs)
        evicted.append(new_ids[idx])
        del new_objs[idx]
        del new_ids[idx]

    return new_objs, new_ids, evicted
