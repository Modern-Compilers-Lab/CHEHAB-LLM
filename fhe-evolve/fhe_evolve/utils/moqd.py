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
    """
    at_least_one_strict = False
    for ai, bi in zip(a, b):
        if ai > bi:
            return False
        if ai < bi:
            at_least_one_strict = True
    return at_least_one_strict


def is_non_dominated(candidate: List[float], front: List[List[float]]) -> bool:
    """Return True if *candidate* is not dominated by any member of *front*."""
    for member in front:
        if pareto_dominates(member, candidate):
            return False
    return True


def non_dominated_sort(points: List[List[float]]) -> List[int]:
    """Return indices of non-dominated points in *points* (minimisation)."""
    n = len(points)
    dominated = [False] * n
    for i in range(n):
        if dominated[i]:
            continue
        for j in range(n):
            if i == j or dominated[j]:
                continue
            if pareto_dominates(points[j], points[i]):
                dominated[i] = True
                break
    return [i for i in range(n) if not dominated[i]]


# ---------------------------------------------------------------------------
# Crowding distance (NSGA-II style)
# ---------------------------------------------------------------------------

def crowding_distance(objectives: List[List[float]]) -> List[float]:
    """Compute crowding distance for a set of objective vectors.

    Parameters
    ----------
    objectives : list of objective vectors (each a list of floats, lower-is-better).

    Returns
    -------
    list of float – crowding distance for each solution, same order as input.
    Boundary solutions receive ``float('inf')``.

    The metric measures how isolated a solution is along the Pareto front.
    Solutions in sparse regions get higher crowding distance, so evicting
    the *lowest* crowding-distance solution removes from the most crowded
    region — preserving spread.
    """
    n = len(objectives)
    if n <= 2:
        return [float("inf")] * n

    num_obj = len(objectives[0])
    distances = [0.0] * n

    for m in range(num_obj):
        # Sort indices by objective m
        sorted_idx = sorted(range(n), key=lambda i: objectives[i][m])

        # Range for normalisation
        obj_min = objectives[sorted_idx[0]][m]
        obj_max = objectives[sorted_idx[-1]][m]
        span = obj_max - obj_min

        # Boundary solutions → infinite distance
        distances[sorted_idx[0]] = float("inf")
        distances[sorted_idx[-1]] = float("inf")

        if span < 1e-15:
            continue

        for k in range(1, n - 1):
            i = sorted_idx[k]
            prev_val = objectives[sorted_idx[k - 1]][m]
            next_val = objectives[sorted_idx[k + 1]][m]
            distances[i] += (next_val - prev_val) / span

    return distances


def min_crowding_index(objectives: List[List[float]]) -> int:
    """Return the index of the solution with the smallest crowding distance.

    Used to decide which solution to evict when a Pareto front exceeds its
    size limit.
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
    """
    if not front:
        return 0.0

    # Filter to points that dominate the reference
    valid = [p for p in front if p[0] <= ref[0] and p[1] <= ref[1]]
    if not valid:
        return 0.0

    # Sort by first objective ascending
    valid.sort(key=lambda p: p[0])

    hv = 0.0
    prev_y = ref[1]
    for p in valid:
        width = ref[0] - p[0]
        if width <= 0:
            continue
        # The height contribution is (prev_y - p[1]) if positive
        # But we sweep from left, tracking the lowest y seen
        height = prev_y - p[1]
        if height > 0:
            # Actually, for 2D HV we do a standard sweep:
            pass

    # Standard 2D hypervolume via sweep
    valid.sort(key=lambda p: p[0])
    hv = 0.0
    prev_x = valid[0][0]
    # Track the "frontier y" as we sweep from left to right
    # For each strip between consecutive x values, height = ref[1] - min_y_so_far
    # But this is the standard algorithm for dominated hypervolume:
    #
    # Sort by obj1 ascending, then sweep.
    # Area = sum of rectangles (ref[0] - x_i) * (y_{i} - y_{i-1}) in sorted-by-x order,
    # but only using non-dominated subset.

    # Cleaner implementation: sort by obj1, compute via inclusion-exclusion
    valid_nd = _extract_2d_front(valid)
    if not valid_nd:
        return 0.0

    hv = 0.0
    for i, p in enumerate(valid_nd):
        x_right = valid_nd[i + 1][0] if i + 1 < len(valid_nd) else ref[0]
        y_top = ref[1]
        width = x_right - p[0]
        height = y_top - p[1]
        if width > 0 and height > 0:
            hv += width * height

    return hv


def _extract_2d_front(sorted_by_x: List[List[float]]) -> List[List[float]]:
    """Given points sorted by x (obj1), extract the 2-D Pareto front."""
    front = []
    best_y = float("inf")
    for p in sorted_by_x:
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

    Parameters
    ----------
    cell_fronts : mapping from cell key to the list of objective vectors
                  stored in that cell's Pareto front.
    ref : reference (nadir) point for hypervolume computation.

    Returns
    -------
    MOQD-score = Σ_cells HV(cell_front, ref).

    This metric simultaneously rewards:
      - filling more cells (coverage / quality-diversity)
      - improving Pareto fronts within cells (quality)
      - spread across objective space (diversity of trade-offs)
    """
    total = 0.0
    for front in cell_fronts.values():
        if front:
            total += hypervolume_2d(front, ref)
    return total


def global_hypervolume(
    cell_fronts: Dict[str, List[List[float]]],
    ref: List[float],
) -> float:
    """Compute hypervolume of the union of all per-cell fronts.

    Merges all Pareto fronts, extracts the global non-dominated set,
    then computes its hypervolume.
    """
    all_points: List[List[float]] = []
    for front in cell_fronts.values():
        all_points.extend(front)
    if not all_points:
        return 0.0

    # Extract global Pareto front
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

    Algorithm (MOME-PGX style):
    1. If candidate is dominated by any existing member → reject.
    2. Remove any existing members dominated by candidate.
    3. Insert candidate.
    4. If front exceeds *max_size*, evict the member with the smallest
       crowding distance.
    """
    evicted: List[str] = []

    # Step 1: check if candidate is dominated
    for obj in front_objectives:
        if pareto_dominates(obj, candidate_objectives):
            return front_objectives, front_ids, evicted

    # Step 2: remove members dominated by candidate
    new_objs: List[List[float]] = []
    new_ids: List[str] = []
    for obj, pid in zip(front_objectives, front_ids):
        if pareto_dominates(candidate_objectives, obj):
            evicted.append(pid)
        else:
            new_objs.append(obj)
            new_ids.append(pid)

    # Step 3: insert candidate
    new_objs.append(list(candidate_objectives))
    new_ids.append(candidate_id)

    # Step 4: enforce size limit via crowding distance eviction
    while len(new_objs) > max_size:
        idx = min_crowding_index(new_objs)
        evicted.append(new_ids[idx])
        del new_objs[idx]
        del new_ids[idx]

    return new_objs, new_ids, evicted
