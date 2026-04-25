"""Prompt assembly for FHE-Evolve's mutation loop.

This module is the heart of the prompt-construction layer. It takes the
raw inputs the evolutionary loop has already gathered — a parent program,
its metrics, the archive's top programs, an inspiration sample, recent
failed attempts, optional reflection / pattern / artifact hints — and
turns them into the exact ``{system, user}`` strings sent to the LLM.

End-to-end pipeline (single mutation render)
============================================

    +--------------------------------------------------+
    |  controller / process_parallel.iterate_worker    |
    |    selects parent + island via MOQD archive      |
    |    fetches top programs (Pareto front)           |
    |    fetches inspirations (diverse archive sample) |
    |    fetches recent failed children of the parent  |
    |    selects mode (exploit / explore / crossover)  |
    +-------------------------+------------------------+
                              |
                              v
    +--------------------------------------------------+
    |  PromptSampler.build_prompt(...)                 |
    |    1. resolve mode → per-section slot counts     |
    |    2. apply crossover-specific overrides         |
    |    3. dedup parent + partner from anchor lists   |
    |    4. choose user template (default = full_rewrite_user) |
    |    5. _format_metrics: raw "name: value" dump    |
    |    6. _identify_improvement_areas:               |
    |         - vs-previous trade-off summary          |
    |         - feature-coords / region hint           |
    |         - "code too long" warnings               |
    |         - large-expression surgical-edit nudge   |
    |    7. _format_evolution_history:                 |
    |         - previous_attempts (last 3, reverse)    |
    |         - top_programs (Pareto front, num_top)   |
    |         - diverse_programs (max-min op-count)    |
    |         - inspirations_section                   |
    |    8. _format_metrics_block (Pareto + tertile)   |
    |    9. failed_children section (capped per mode)  |
    |   10. crossover blocks (P2 panel + delta + cell) |
    |   11. apply template stochasticity if enabled    |
    |   12. format the user template with all slots    |
    |   13. splice partner section after the parent    |
    +-------------------------+------------------------+
                              |
                              v
                    {"system": ..., "user": ...}

What goes into the prompt and where it comes from
=================================================

* **Parent program** — caller-supplied (current_program). Always rendered
  verbatim inside a ``{language}`` fenced block. Anchor for partner-section
  splicing.
* **Top programs** — caller-supplied list, *already ordered* by the archive
  (typically Pareto front first, then sub-elite). Truncated to the per-mode
  ``top`` slot count. Re-rendered verbatim with their full code; never
  shortened to ``changes_description``.
* **Diverse programs** — drawn from sub-elite pool (``top_programs[num_top:]``)
  by ``max_min_structural_selection``: greedy max-min Hamming distance on
  ``operation_counts`` against the already-shown top programs. Falls back to
  uniform random when no usable signatures exist. Adds *structural* diversity
  on top of the Pareto-front anchor so the LLM doesn't read N variations of
  the same basin. Capped at the per-mode ``diverse`` slot count.
* **Inspirations** — caller-supplied list. The DB-side selection
  (``ProgramDatabase._sample_inspirations``) draws from a structurally distant
  archive region (cell sampling + per-island weighting); the sampler simply
  truncates to the ``inspirations`` slot. Each is labelled with its
  ``program_type`` (Pareto-front / dominated / diverse / migrant / random)
  and a per-program ``unique_features`` line that may include a
  cross-cell descriptor (``vec: low→high``).
* **Previous attempts** — last 3 of the parent's own history, reversed so
  the most recent attempt is rendered first. Each gets a verdict
  (``All objectives improved`` / ``regressed`` / ``Mixed results``) by
  comparing its metrics to the *parent at the time it was generated*, not
  the current parent.
* **Failed children** — caller-supplied list of recent failed mutations of
  the *same* parent, with truncated code + categorised error message. Tells
  the LLM what *not* to repeat. Capped at the per-mode ``failed`` slot.
* **Crossover partner** — second parent (``partner_code`` / ``partner_metrics``)
  rendered as a ``## Crossover Partner (Parent 2)`` block spliced just after
  the current expression. Adds regime-specific extras (per-metric delta and
  cell flag for exploit; op-count diff and cross-cell context for explore).
* **Guidance section** — composed bottom-up from: caller ``guidance_section``
  + ``meta_hints`` (post-stagnation hints) + ``applicable_patterns`` (rendered
  cross-benchmark pattern memory matches) + crossover guidance suffix.
* **Mode context** — caller-supplied prelude string drawn from
  ``mode_context_exploit.txt`` / ``mode_context_explore.txt``; plumbed
  through unchanged.
* **Artifacts** — last execution output (stdout/stderr) for the parent,
  optionally surfaced behind ``include_artifacts``. Bytes get UTF-8
  decoded with replacement and a regex-based ANSI/secret scrub.

Mode-aware slot table
=====================

``PromptConfig.mode_slot_counts`` controls how many of each slot type are
shown for each named mode. Defaults::

    exploit  : top=5  diverse=1  inspirations=2  failed=3
    explore  : top=2  diverse=3  inspirations=4  failed=1

Crossover overrides on top of the base mode:

* Both regimes: ``inspirations`` is clamped to ``min(slot, 2)`` because
  the second parent already provides structural diversity.
* Explore-crossover: ``diverse`` and ``failed`` are forced to 0 — the
  focus is synthesis, not avoidance.

Always full-expression generation
=================================

The sampler never produces a "diff" or "changes-only" prompt; every render
asks for a complete VecLang expression. The user template default is
unconditionally ``full_rewrite_user``, with ``template_key`` /
``user_template_override`` only used by tests and specialised flows
(e.g. evaluator system message).
"""

import logging
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from fhe_evolve.config import PromptConfig
from fhe_evolve.prompt.templates import TemplateManager
from fhe_evolve.utils.code_utils import max_min_structural_selection
from fhe_evolve.utils.metrics_utils import format_feature_coordinates, get_objective_vector
from fhe_evolve.utils.moqd import pareto_dominates


# Pareto objectives surfaced to the LLM in every per-program metric block.
# Order matters: first dimension is depth, second is weighted cost — the
# `relative_position` line uses this ordering when describing tertiles.
# Both are minimised (lower is better); see PromptConfig docstring and
# the FHE cost weights in full_rewrite_user.txt.
_PARETO_OBJECTIVES: tuple = ("raw_mul_depth", "raw_weighted_cost")

logger = logging.getLogger(__name__)


def _format_one_objective(metrics: Dict[str, Any], key: str) -> str:
    """Format a single objective value for display, ``"?"`` if missing.

    The ``%g`` format trims trailing zeros (``5.0`` → ``5``, ``120.5`` →
    ``120.5``), keeping the metric block compact. Non-numeric / missing
    values render as ``"?"`` so the LLM still sees the line layout
    instead of an unbalanced block.

    Args:
        metrics: Per-program metrics dict.
        key: Metrics-dict key to read (one of the ``_PARETO_OBJECTIVES``).

    Returns:
        Formatted scalar or ``"?"``.

    Called by:
        * :func:`_format_metrics_block` for ``raw_mul_depth`` /
          ``raw_weighted_cost``.
    """
    val = metrics.get(key)
    if isinstance(val, (int, float)):
        return f"{float(val):g}"
    return "?"


def _pareto_status(
    target_metrics: Dict[str, Any],
    comparison_metrics: Sequence[Dict[str, Any]],
) -> Optional[str]:
    """Return ``"non-dominated"`` / ``"dominated"`` of *target* vs *comparison*.

    Performs a standard 2-objective Pareto check across
    ``_PARETO_OBJECTIVES`` (depth, weighted cost). The target is
    "non-dominated" iff no other entry strictly dominates it on all
    objectives — i.e. it sits on the Pareto front *of this comparison
    pool*. The pool is typically the union of top programs and
    inspirations, so a "non-dominated" label means "best in the prompt's
    own snapshot of the archive", which is what the LLM sees and
    therefore what's pedagogically useful.

    Returns ``None`` when the target is missing required objective values
    or when *comparison* is empty (no meaningful answer exists).

    Args:
        target_metrics: Metrics of the program being labelled.
        comparison_metrics: Pool of other programs' metrics to compare
            against (typically built by :meth:`_build_comparison_pool`).

    Returns:
        ``"non-dominated"`` / ``"dominated"`` / ``None``.

    Called by:
        * :func:`_format_metrics_block` for the ``pareto:`` line.
        * :meth:`PromptSampler._determine_program_type` to label
          inspirations as Pareto-front vs dominated.

    Calls:
        * :func:`fhe_evolve.utils.metrics_utils.get_objective_vector`
        * :func:`fhe_evolve.utils.moqd.pareto_dominates`
    """
    target = get_objective_vector(target_metrics, list(_PARETO_OBJECTIVES))
    if target is None or not comparison_metrics:
        return None
    for other in comparison_metrics:
        # Identity check, not equality — we want to skip the target's own
        # entry in pools that include it (e.g. when the target is a top
        # program also present in the pool).
        if other is target_metrics:
            continue
        ov = get_objective_vector(other, list(_PARETO_OBJECTIVES))
        if ov is None:
            continue
        if pareto_dominates(ov, target):
            return "dominated"
    return "non-dominated"


def _tertile_label(value: float, comparison_values: List[float], dim_label: str) -> Optional[str]:
    """Bucket *value* into ``low``/``mid``/``high`` tertiles of the combined
    set ``comparison_values + [value]`` so the rank is well-defined even when
    *comparison_values* is small or doesn't contain *value*.

    Why merge before ranking: with a small comparison pool (5–10
    programs in the prompt) the value being labelled is often unique to
    the prompt and not part of the pool. Computing rank against
    ``pool + [value]`` guarantees the output bucket is defined and
    monotonic in *value*.

    Bucket boundaries are 1/3 and 2/3 of the rank fraction:

        rank/(n-1) <  1/3   →  "low"
        rank/(n-1) <  2/3   →  "mid"
        otherwise           →  "high"

    Args:
        value: Scalar to bucket.
        comparison_values: Other observed values on the same dimension.
        dim_label: Short label appended after the bucket
            (``"depth"`` or ``"cost"``).

    Returns:
        ``"<bucket>-<dim_label>"`` or ``None`` when there's nothing to
        compare against (pool empty or single-element merge).

    Called by:
        * :func:`_relative_position` once per Pareto dimension.
    """
    if not comparison_values:
        return None
    merged = sorted(list(comparison_values) + [value])
    n = len(merged)
    if n < 2:
        return None
    # Rank = number of strictly-smaller entries; turning that into a
    # fraction of (n-1) maps the smallest value to 0.0 and the largest
    # to 1.0 regardless of how many ties there are.
    rank = sum(1 for v in merged if v < value)
    frac = rank / (n - 1)
    if frac < 1.0 / 3.0:
        bucket = "low"
    elif frac < 2.0 / 3.0:
        bucket = "mid"
    else:
        bucket = "high"
    return f"{bucket}-{dim_label}"


def _relative_position(
    target_metrics: Dict[str, Any],
    comparison_metrics: Sequence[Dict[str, Any]],
) -> Optional[str]:
    """Describe the target's tertile position on each Pareto objective.

    Combines per-dimension tertile labels into a single
    ``low-depth / high-cost``-style string so the LLM sees, at a glance,
    where this particular program sits relative to the others in the
    prompt. Useful even when the program is non-dominated — knowing it's
    "low-depth / high-cost" tells the LLM which side of the Pareto front
    it occupies.

    Args:
        target_metrics: Metrics of the program being labelled.
        comparison_metrics: Pool of other programs to derive tertiles
            from (typically the same pool used by
            :func:`_pareto_status`).

    Returns:
        Slash-separated bucket string (``"low-depth / mid-cost"``) or
        ``None`` when no dimension yielded a label.

    Called by:
        * :func:`_format_metrics_block` for the ``relative_position:`` line.

    Calls:
        * :func:`get_objective_vector`, :func:`_tertile_label`.
    """
    target = get_objective_vector(target_metrics, list(_PARETO_OBJECTIVES))
    if target is None or not comparison_metrics:
        return None

    # Walk the pool once, filling per-dimension lists. Skipping entries
    # without a valid objective vector keeps the tertile count consistent
    # across dimensions.
    by_dim: List[List[float]] = [[] for _ in _PARETO_OBJECTIVES]
    for other in comparison_metrics:
        ov = get_objective_vector(other, list(_PARETO_OBJECTIVES))
        if ov is None:
            continue
        for i, v in enumerate(ov):
            by_dim[i].append(v)

    parts: List[str] = []
    # Labels here are deliberately short ("depth"/"cost") because the
    # full metric names ("raw_mul_depth"/"raw_weighted_cost") would make
    # the line awkwardly long inside the metric block.
    dim_labels = ("depth", "cost")
    for i, vals in enumerate(by_dim):
        label = _tertile_label(target[i], vals, dim_labels[i])
        if label is not None:
            parts.append(label)
    if not parts:
        return None
    return " / ".join(parts)


def _format_metrics_block(
    metrics: Dict[str, Any],
    comparison_metrics: Optional[Sequence[Dict[str, Any]]] = None,
) -> str:
    """Render the per-program Pareto-MOQD metric block.

    This is the canonical metric panel shown above every code block in the
    prompt (parent, top programs, diverse programs, inspirations,
    crossover partner). Keeping a single renderer means every block uses
    the same vocabulary, so the LLM doesn't have to re-learn the format.

    Output format::

        mul_depth: 5
        weighted_cost: 120
        pareto: non-dominated
        relative_position: low-depth / high-cost
        execution_time: 1.02ms (±5%)

    Lines that depend on missing data are omitted (``pareto`` /
    ``relative_position`` need a non-empty *comparison_metrics*;
    ``execution_time`` needs ``execution_time_ms``).

    Execution time prefers the *robust* (median-of-runs) value over the
    raw single-shot reading because the raw one is noisy on a shared
    machine; CV (coefficient of variation) is appended only when present
    and positive so a low-noise run doesn't grow a misleading ``±0%``
    annotation.

    Args:
        metrics: Per-program metrics.
        comparison_metrics: Optional pool used to derive Pareto status
            and relative tertile position.

    Returns:
        Multi-line string — never empty (the two objective lines are
        unconditional, falling back to ``"?"``).

    Called by:
        * :meth:`PromptSampler.build_prompt` for the parent's panel.
        * :meth:`PromptSampler._format_evolution_history` for top /
          diverse panels.
        * :meth:`PromptSampler._format_inspirations_section` for each
          inspiration panel.
        * :meth:`PromptSampler._build_crossover_blocks` for the partner
          panel.

    Calls:
        * :func:`_format_one_objective`, :func:`_pareto_status`,
          :func:`_relative_position`.
    """
    # Always present: the two Pareto objectives. "?" placeholder keeps
    # the layout consistent even when metrics is unpopulated.
    lines: List[str] = [
        f"mul_depth: {_format_one_objective(metrics, 'raw_mul_depth')}",
        f"weighted_cost: {_format_one_objective(metrics, 'raw_weighted_cost')}",
    ]

    # Comparison-dependent lines (Pareto status + tertile region) — only
    # rendered when there's a pool to compare against. For an empty pool
    # the labels would be meaningless or trivially "non-dominated".
    if comparison_metrics:
        status = _pareto_status(metrics, comparison_metrics)
        if status is not None:
            lines.append(f"pareto: {status}")
        rel = _relative_position(metrics, comparison_metrics)
        if rel is not None:
            lines.append(f"relative_position: {rel}")

    # Prefer the median-of-runs robust timing; raw single-shot is the
    # fallback so older programs (evaluated before the robust pipeline
    # existed) still show *some* timing.
    et = metrics.get("robust_execution_time_ms")
    if not isinstance(et, (int, float)):
        et = metrics.get("execution_time_ms")
    if isinstance(et, (int, float)):
        cv = metrics.get("runtime_cv")
        if isinstance(cv, (int, float)) and cv > 0:
            # CV rendered as integer percentage to keep the line short.
            lines.append(f"execution_time: {float(et):.2f}ms (±{float(cv) * 100:.0f}%)")
        else:
            lines.append(f"execution_time: {float(et):.2f}ms")

    return "\n".join(lines)


def _feature_bucket(value: Any) -> Optional[str]:
    """Bucket a [0, 1] feature-dimension value into ``low``/``mid``/``high``.

    Buckets split at 1/3 and 2/3. Returns ``None`` when the value is missing
    or non-numeric. Buckets here are deliberately decoupled from the
    archive's dynamic per-dim binning — they're just the LLM-facing
    structural signal, so determinism across runs matters more than
    matching the archive's bin index.

    NaN handling: the ``v != v`` check below is the standard "is NaN"
    idiom (NaN is the only float not equal to itself); a NaN feature
    value collapses to ``None`` rather than getting bucketed arbitrarily.

    Args:
        value: Feature value, expected in [0, 1] but no clamping is
            applied — values outside the range still bucket.

    Returns:
        ``"low"`` / ``"mid"`` / ``"high"`` / ``None``.

    Called by:
        * :func:`_feature_region` once per dimension.
    """
    if not isinstance(value, (int, float)):
        return None
    v = float(value)
    if v != v:
        # NaN check — NaN compares unequal to itself.
        return None
    if v < 1.0 / 3.0:
        return "low"
    if v < 2.0 / 3.0:
        return "mid"
    return "high"


def _feature_region(
    metrics: Dict[str, Any],
    feature_dimensions: Sequence[str],
) -> Dict[str, str]:
    """Return ``{dim_short: bucket}`` for each populated feature dimension.

    Dimension keys are shortened (``vectorization_ratio`` → ``vec``,
    ``rotation_share`` → ``rot``, otherwise the first letter or full name)
    so the resulting prompt label stays compact. Compactness matters
    because cross-cell descriptors are placed inline in inspiration
    feature lines that are already busy.

    Args:
        metrics: Per-program metrics dict.
        feature_dimensions: Sequence of dimension keys to look up
            (typically the run's ``feature_dimensions``, e.g.
            ``["vectorization_ratio", "rotation_share"]``).

    Returns:
        Dict mapping shortened dim names → bucket labels. Missing /
        non-numeric dimensions are silently skipped, so the dict can be
        smaller than ``len(feature_dimensions)`` (or empty if nothing
        bucketed cleanly).

    Called by:
        * :func:`_crossover_cell_flag`
        * :func:`_crossover_cell_context`
        * :func:`_cross_cell_descriptor`

    Calls:
        * :func:`_feature_bucket`.
    """
    region: Dict[str, str] = {}
    for dim in feature_dimensions:
        bucket = _feature_bucket(metrics.get(dim))
        if bucket is None:
            continue
        # Two well-known dimensions get hand-picked short names; everything
        # else round-trips its full name (rare in practice).
        if dim == "vectorization_ratio":
            short = "vec"
        elif dim == "rotation_share":
            short = "rot"
        else:
            short = dim
        region[short] = bucket
    return region


def _format_per_metric_delta(
    parent_metrics: Dict[str, Any],
    partner_metrics: Dict[str, Any],
) -> str:
    """Render a per-metric delta block between P1 and P2 for the
    exploit-crossover prompt.

    Lists the two Pareto objectives (mul_depth, weighted_cost) plus
    execution_time when available. Format::

        P1 vs P2:
          mul_depth:     5  →  3  (P2 −2)
          weighted_cost: 120 → 145 (P2 +25)

    The signed delta makes the trade-off explicit (LLMs are reliably
    better at "depth went down 2" than "depth changed from 5 to 3"). The
    rendering tolerates a single populated side: if only P1 has
    ``execution_time_ms`` the row still appears with ``? → 1.02ms`` and
    no parenthesised delta.

    Args:
        parent_metrics: P1 metrics (the current parent).
        partner_metrics: P2 metrics (the crossover partner).

    Returns:
        Multi-line block, or ``""`` if neither side has any of the
        tracked keys.

    Called by:
        * :meth:`PromptSampler._build_crossover_blocks` in the exploit
          regime.
    """
    # Curated row order: Pareto objectives first (those drive the
    # archive), execution_time last (auxiliary signal). The third entry
    # uses execution_time_ms specifically — we don't bother with the
    # robust variant here because the delta is illustrative, not a
    # decision input.
    rows: List[Tuple[str, Optional[float], Optional[float]]] = []
    for label, key in (
        ("mul_depth", "raw_mul_depth"),
        ("weighted_cost", "raw_weighted_cost"),
        ("execution_time_ms", "execution_time_ms"),
    ):
        a = parent_metrics.get(key)
        b = partner_metrics.get(key)
        # Include the row whenever *at least one* side has a numeric
        # value — the rendering then shows "?" for the missing side
        # rather than dropping the row entirely.
        if isinstance(a, (int, float)) or isinstance(b, (int, float)):
            rows.append((label, a if isinstance(a, (int, float)) else None,
                          b if isinstance(b, (int, float)) else None))
    if not rows:
        return ""
    lines = ["P1 vs P2:"]
    for label, a, b in rows:
        a_str = f"{a:g}" if isinstance(a, (int, float)) else "?"
        b_str = f"{b:g}" if isinstance(b, (int, float)) else "?"
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            # Only render the "(P2 ±N)" suffix when both sides are
            # numeric; otherwise the delta is undefined.
            d = b - a
            sign = "+" if d > 0 else ""
            tail = f"  (P2 {sign}{d:g})"
        else:
            tail = ""
        lines.append(f"  {label}: {a_str} → {b_str}{tail}")
    return "\n".join(lines)


def _crossover_cell_flag(
    parent_metrics: Dict[str, Any],
    partner_metrics: Dict[str, Any],
    feature_dimensions: Sequence[str],
) -> str:
    """Return a one-line cell flag if the two parents land in different
    feature buckets (low/mid/high tertiles), or ``""`` otherwise.

    Used by the exploit-crossover prompt to alert the LLM that the
    nominally same-basin parents in fact straddle a structural boundary —
    relevant when computing the "combine best features" instruction.
    A same-cell crossover doesn't need this annotation; the absence of
    the flag is itself signal.

    Args:
        parent_metrics: P1 metrics.
        partner_metrics: P2 metrics.
        feature_dimensions: Run's feature dimension names (e.g.
            ``["vectorization_ratio", "rotation_share"]``).

    Returns:
        Flag string or ``""``.

    Called by:
        * :meth:`PromptSampler._build_crossover_blocks` (exploit regime).

    Calls:
        * :func:`_feature_region`.
    """
    p1_region = _feature_region(parent_metrics or {}, feature_dimensions or [])
    p2_region = _feature_region(partner_metrics or {}, feature_dimensions or [])
    if not p1_region or not p2_region:
        return ""
    # Only emit dimensions that BOTH parents bucketed AND where the
    # buckets disagree. Same-bucket dimensions are silent (signal-to-noise).
    diffs = [
        f"{k}: {p1_region[k]} vs {p2_region[k]}"
        for k in p1_region
        if k in p2_region and p1_region[k] != p2_region[k]
    ]
    if not diffs:
        return ""
    return "Cell flag (parents straddle a structural boundary): " + ", ".join(diffs)


def _crossover_cell_context(
    parent_metrics: Dict[str, Any],
    partner_metrics: Dict[str, Any],
    feature_dimensions: Sequence[str],
) -> str:
    """Return a multi-line cross-cell context block for the
    explore-crossover prompt, or ``""`` when the parents share their cell
    on every populated feature dimension.

    Format::

        These parents come from different structural regimes.
          P1: vec=low, rot=low
          P2: vec=high, rot=high
        You are not required to preserve either parent's balance.

    Differs from :func:`_crossover_cell_flag` in framing: the explore
    block lists *all* dimensions for both parents (not just diffs) and
    explicitly *grants license* to abandon both parents' balance —
    consistent with explore-mode's "synthesise novel structure" goal.

    Args:
        parent_metrics: P1 metrics.
        partner_metrics: P2 metrics.
        feature_dimensions: Run's feature dimension names.

    Returns:
        Multi-line context block or ``""``.

    Called by:
        * :meth:`PromptSampler._build_crossover_blocks` (explore regime).

    Calls:
        * :func:`_feature_region`.
    """
    p1_region = _feature_region(parent_metrics or {}, feature_dimensions or [])
    p2_region = _feature_region(partner_metrics or {}, feature_dimensions or [])
    if not p1_region or not p2_region:
        return ""
    # If every dimension agrees the parents are in the same cell — this
    # block has no information to add, so suppress it entirely.
    if all(p1_region.get(k) == p2_region.get(k) for k in p1_region):
        return ""
    p1_str = ", ".join(f"{k}={v}" for k, v in p1_region.items())
    p2_str = ", ".join(f"{k}={v}" for k, v in p2_region.items())
    return (
        "These parents come from different structural regimes.\n"
        f"  P1: {p1_str}\n"
        f"  P2: {p2_str}\n"
        "You are not required to preserve either parent's balance."
    )


def _format_structural_diff(
    parent1_metrics: Dict[str, Any],
    parent2_metrics: Dict[str, Any],
) -> str:
    """Render an op-count + structural-distance diff between two parents
    for the explore-mode crossover prompt (3e).

    Shows the top-N op-count differences (largest absolute deltas) and
    the composite structural distance score so the LLM sees concretely
    where the two basins disagree. Returns ``""`` when either parent
    has no ``operation_counts``.

    Why N=6: with two parents and ~10–15 distinct op kinds in a typical
    VecLang program, six rows is enough to surface the structural shape
    of the disagreement without ballooning the prompt. Sort key is
    ``-abs(c1-c2)`` so the largest deltas (the most "interesting" ops)
    bubble to the top.

    Args:
        parent1_metrics: P1 metrics; reads ``operation_counts`` dict.
        parent2_metrics: P2 metrics; reads ``operation_counts`` dict.

    Returns:
        Multi-line diff block, or ``""`` if neither parent has any
        operation counts.

    Called by:
        * :meth:`PromptSampler._build_crossover_blocks` (explore regime).

    Calls:
        * :func:`fhe_evolve.utils.metrics_utils.structural_signature_distance`
          for the composite distance score.
    """
    # Late import: structural_signature_distance pulls in NumPy through
    # metrics_utils, and importing it at module load time would slow
    # down test collection for callers that don't render crossover prompts.
    from fhe_evolve.utils.metrics_utils import structural_signature_distance

    ops1 = (parent1_metrics or {}).get("operation_counts") or {}
    ops2 = (parent2_metrics or {}).get("operation_counts") or {}
    if not ops1 and not ops2:
        return ""

    # Union of keys + sorted order: deterministic across runs even when
    # the dicts come from different islands with mismatched key sets.
    keys = sorted(set(ops1) | set(ops2))
    deltas: List[tuple] = []
    for k in keys:
        try:
            c1 = float(ops1.get(k, 0) or 0)
            c2 = float(ops2.get(k, 0) or 0)
        except (TypeError, ValueError):
            # Skip any malformed counts (shouldn't happen, but
            # operation_counts comes from on-disk JSON so be defensive).
            continue
        if c1 == c2:
            continue
        deltas.append((k, c1, c2, abs(c1 - c2)))

    # Largest absolute deltas first — those are the most pedagogically
    # interesting differences for the LLM to combine/avoid.
    deltas.sort(key=lambda t: -t[3])
    top_n = deltas[:6]

    lines: List[str] = []
    if top_n:
        lines.append("Op-count delta (Parent 1 / Parent 2):")
        for op, c1, c2, _delta in top_n:
            lines.append(f"  - {op}: {int(c1)} / {int(c2)}")
    else:
        # Identical signatures: still useful to say so explicitly so the
        # LLM doesn't hunt for differences that don't exist.
        lines.append("Op-count delta: parents share the same op signature.")

    dist = structural_signature_distance(parent1_metrics or {}, parent2_metrics or {})
    lines.append(f"Composite structural distance: {dist:.3f} (0 = identical, 1 = orthogonal)")
    return "\n".join(lines)


#: Mapping from short error_category keys (set by the evaluator on
#: failed children) to user-facing labels rendered in the failed-children
#: section. Categories not in the dict fall back to the raw key (or
#: ``"evaluation failure"`` if the key was empty).
_ERROR_CATEGORY_LABELS: Dict[str, str] = {
    "parse": "parse error",
    "type": "type error",
    "semantic": "semantic mismatch",
    "compiler": "compiler error",
    "noise": "noise budget exceeded",
}

# Keep failed-children code snippets short — multiple failures are stacked
# in the prompt and the goal is to communicate the *shape* of the broken
# rewrite, not reproduce it byte-for-byte. 800 / 200 char limits chosen to
# fit ~3 stacked failures inside a few hundred tokens combined.
_MAX_FAILED_CHILD_CODE_CHARS: int = 800
_MAX_FAILED_CHILD_ERROR_CHARS: int = 200


def _truncate_for_failure_display(text: str, limit: int) -> str:
    """Truncate *text* to *limit* chars with a visible truncation marker.

    Reserves ~40 chars at the end for the ``... (N chars truncated)``
    suffix so the cut point is signposted. Non-strings collapse to ``""``
    and whitespace gets stripped so a run of trailing newlines doesn't
    burn the budget.

    Args:
        text: Source text (failed code or error message). Defensively
            accepts non-strings.
        limit: Total character budget for the rendered output.

    Returns:
        Either *text* itself (when within budget) or
        ``"<head>\\n... (N chars truncated)"``.

    Called by:
        * :func:`_format_failed_children_section` for both the error
          string (``_MAX_FAILED_CHILD_ERROR_CHARS``) and the code body
          (``_MAX_FAILED_CHILD_CODE_CHARS``).
    """
    if not isinstance(text, str):
        return ""
    text = text.strip()
    if len(text) <= limit:
        return text
    # Reserve ~40 chars for the truncation marker. ``max(..., 0)`` guards
    # tiny *limit* values where ``limit-40`` would go negative.
    head = text[: max(limit - 40, 0)]
    return f"{head}\n... ({len(text) - len(head)} chars truncated)"


def _format_failed_children_section(
    failed_children: Sequence[Dict[str, Any]],
    language: str,
) -> str:
    """Render the failed-children prompt section (3c).

    The section enumerates recent failed mutations of the *current parent*
    so the LLM sees concrete examples of what *not* to repeat. Each
    rendered failure carries a category label (parse / type / semantic /
    compiler / noise / generic), the truncated error message, and the
    truncated code. Stacking is intentional: showing 2–3 distinct failure
    modes is more informative than a single one because it lets the LLM
    triangulate the *shape* of broken rewrites.

    Each entry should expose ``code`` and ``metrics`` (with ``error`` and
    ``error_category``). Entries lacking both fields are skipped silently
    so the section stays empty when nothing useful was captured.

    Args:
        failed_children: Sequence of child dicts (already truncated to
            the per-mode failed slot count by ``build_prompt``).
        language: Code-fence language tag (typically ``"veclang"``).

    Returns:
        Multi-line section starting with ``## Recent Failed Mutations
        from This Parent``, or ``""`` when nothing rendered.

    Called by:
        * :meth:`PromptSampler.build_prompt` (single-parent and crossover
          renders).

    Calls:
        * :func:`_truncate_for_failure_display`.
    """
    if not failed_children:
        return ""

    lines: List[str] = [
        "## Recent Failed Mutations from This Parent",
        "",
        "These rewrites failed evaluation. Avoid reproducing the broken patterns:",
    ]
    rendered = 0
    for child in failed_children:
        if not isinstance(child, dict):
            # Defensive: caller might pass a mixed list. Skip non-dicts.
            continue
        code = (child.get("code") or "").strip()
        metrics = child.get("metrics") or {}
        error = (metrics.get("error") or "").strip()
        category_key = (metrics.get("error_category") or "").strip()
        if not code and not error:
            # No information to present — silently skip rather than
            # render an empty "Failed attempt N" stub.
            continue
        rendered += 1
        # Look up the friendly label, falling back to the raw key, then
        # to a generic "evaluation failure" if even that's missing.
        category_label = _ERROR_CATEGORY_LABELS.get(category_key, category_key or "evaluation failure")
        lines.append("")
        lines.append(f"### Failed attempt {rendered} ({category_label})")
        if error:
            lines.append(f"Error: {_truncate_for_failure_display(error, _MAX_FAILED_CHILD_ERROR_CHARS)}")
        if code:
            lines.append(f"```{language}")
            lines.append(_truncate_for_failure_display(code, _MAX_FAILED_CHILD_CODE_CHARS))
            lines.append("```")

    if rendered == 0:
        # All entries were filtered out — return empty so the caller
        # interpolates an absent slot rather than an empty heading.
        return ""
    return "\n".join(lines)


def _cross_cell_descriptor(
    parent_metrics: Optional[Dict[str, Any]],
    candidate_metrics: Dict[str, Any],
    feature_dimensions: Sequence[str],
) -> Optional[str]:
    """Return a human-readable cross-cell descriptor or ``None``.

    A program is flagged cross-cell when it sits in a different
    low/mid/high bucket than the parent on at least one feature dimension.
    The output enumerates only the *differing* dimensions to keep the
    signal compact:

        ``Cross-cell donor (vec: low→high)``
        ``Cross-cell donor (vec: low→high, rot: mid→low)``

    Used to label inspirations whose feature region differs from the
    current parent — a strong "look here for novelty" signal.

    Returns ``None`` when the parent metrics are missing, no feature
    dimensions were supplied, or every dimension lands in the same bucket.

    Args:
        parent_metrics: Current-parent metrics (dimension reference).
        candidate_metrics: Inspiration's metrics.
        feature_dimensions: Run's feature dimension names.

    Returns:
        Descriptor string or ``None``.

    Called by:
        * :meth:`PromptSampler._format_inspirations_section` — fed into
          :meth:`PromptSampler._extract_unique_features` so the cross-cell
          tag leads the inspiration's ``Distinctive:`` line.

    Calls:
        * :func:`_feature_region`.
    """
    if not parent_metrics or not feature_dimensions:
        return None
    parent_region = _feature_region(parent_metrics, feature_dimensions)
    cand_region = _feature_region(candidate_metrics, feature_dimensions)
    if not parent_region or not cand_region:
        return None
    diffs: List[str] = []
    for short, p_bucket in parent_region.items():
        c_bucket = cand_region.get(short)
        # Only diff dimensions present on BOTH sides AND with different
        # buckets contribute. Same-bucket dimensions are silent.
        if c_bucket is None or c_bucket == p_bucket:
            continue
        diffs.append(f"{short}: {p_bucket}→{c_bucket}")
    if not diffs:
        return None
    return "Cross-cell donor (" + ", ".join(diffs) + ")"


def format_applicable_patterns(matches) -> str:
    """Render a list of :class:`PatternMatch` objects as a prompt section.

    Cross-benchmark "memory" patterns are reusable VecLang transforms
    extracted from previous successful runs by the pattern-memory
    subsystem. When the worker classifies the current parent and finds
    matching patterns it passes the matches here; this function turns
    them into a Markdown block that gets concatenated into the prompt's
    ``guidance_section``. Each rendered pattern carries:

    * its ``pattern_name`` and a relevance score,
    * a free-form ``description``,
    * positive/negative applicability conditions,
    * an optional VecLang ``optimal_structure_template`` shown in a
      fenced code block (template, not a literal copy target),
    * a reference benchmark + score when available.

    Placed at module scope (not on PromptSampler) so the process-parallel
    worker can call it without instantiating the sampler. Returns an empty
    string when ``matches`` is empty so callers can pass the output to
    ``build_prompt(applicable_patterns=...)`` unconditionally.

    Args:
        matches: Iterable of :class:`PatternMatch` objects (each has a
            ``.pattern`` attribute and a ``.score`` float). Type left
            unannotated to avoid a circular import on the pattern-memory
            module.

    Returns:
        Markdown section starting with ``## Applicable patterns ...`` or
        ``""``.

    Called by:
        * :class:`fhe_evolve.process_parallel.ParallelController` —
          ``applicable_patterns_text = format_applicable_patterns(matches)``
          right before each iteration's prompt build.
        * Tests in ``tests/test_pattern_memory.py``.
    """
    if not matches:
        return ""
    lines = ["## Applicable patterns (from cross-benchmark memory)"]
    for match in matches:
        # ``match`` is a PatternMatch dataclass (defined in
        # fhe_evolve.memory.*); pulling .pattern + .score directly so we
        # don't need to import the type here.
        pat = match.pattern
        header = f"### Pattern: `{pat.pattern_name}` (relevance={match.score:.2f})"
        lines.append("")
        lines.append(header)
        if pat.description:
            lines.append(pat.description.strip())
        # Positive applicability: the *guard* the LLM should check before
        # using the pattern. Phrased as a precondition.
        if pat.applies_when:
            lines.append(f"- Applies when: {pat.applies_when.strip()}")
        # Negative applicability: explicit non-conditions to avoid
        # over-application — patterns that look right but break in some
        # regime.
        if pat.does_not_apply_when:
            lines.append(f"- Does NOT apply when: {pat.does_not_apply_when.strip()}")
        if pat.optimal_structure_template:
            # Hard-coded "veclang" fence: pattern memory currently only
            # covers VecLang. If a non-VecLang language is ever added
            # this hard-code should move into the caller.
            lines.append("")
            lines.append("Optimal structure template:")
            lines.append("```veclang")
            lines.append(pat.optimal_structure_template.strip())
            lines.append("```")
        if pat.example_benchmark:
            example_line = f"- Reference: {pat.example_benchmark}"
            if pat.example_score is not None:
                example_line += f" (score={pat.example_score:.2f})"
            lines.append(example_line)
    # ``strip()`` shaves any trailing blank from the last pattern's
    # spacing so the section interpolates cleanly.
    return "\n".join(lines).strip()


class PromptSampler:
    """Builds the ``{system, user}`` prompt pairs for one evolution iteration.

    A ``PromptSampler`` instance is the orchestrator for everything the
    LLM sees on a given mutation call. It does *not* sample programs from
    the archive (that's :mod:`fhe_evolve.database`); instead, it accepts
    pre-sampled lists from the caller (``top_programs``, ``inspirations``,
    ``failed_children``, optional ``partner_code``) and renders them into
    a single composed prompt.

    Sampling distribution at the *DB* layer (caller responsibility):

    * **Top programs** — Pareto-front-first, then sub-elite, ordered by
      objective score. Effectively top-K with a stable ordering.
    * **Inspirations** — drawn from a structurally distant region of the
      archive (cell sampling weighted by inverse occupancy + structural
      distance). Not uniform random; biased toward novelty.
    * **Failed children** — reverse-chronological from the parent's own
      history of recent failures. Most recent first.

    The sampler then truncates these lists according to mode-specific
    slot budgets. There is no stochastic *re-sampling* at this layer —
    the inputs are deterministic, the slot counts are deterministic, and
    the only randomness comes from
    :attr:`PromptConfig.use_template_stochasticity` flipping a random
    template variation per render.

    Attributes:
        config: :class:`PromptConfig` driving slot counts, template dir,
            artifact toggles, security filtering, and stochastic phrase
            variation.
        template_manager: :class:`TemplateManager` loaded from
            ``config.template_dir`` (with defaults underneath).
        system_template_override: Name of a system template to use
            instead of ``config.system_message``. Set by
            :meth:`set_templates`; used by the worker to switch to
            ``evaluator_system_message`` when rendering the LLM-as-judge
            prompt.
        user_template_override: Name of a user template to use instead of
            the default ``full_rewrite_user``. Same plumbing as system.

    Called by:
        * :class:`fhe_evolve.controller.Controller` — single shared
          instance per main process.
        * :func:`fhe_evolve.process_parallel._init_worker` — one
          per worker subprocess.
        * Most tests under ``tests/test_prompt_sampler*`` and
          ``tests/test_*crossover*``.
    """

    def __init__(self, config: PromptConfig):
        """Construct a sampler bound to *config*.

        Eagerly builds the :class:`TemplateManager` so subsequent
        ``build_*`` calls are pure dict lookups + ``str.format`` calls.
        The first init in any process logs an info banner; subsequent
        inits in the same process are silent (``logger._prompt_sampler_logged``
        guard) so worker pools don't spam the log.

        Args:
            config: Configuration object — usually
                ``Config().prompt`` from :mod:`fhe_evolve.config`.

        Called by:
            * :class:`Controller`, ``_init_worker``, and tests.

        Calls:
            * :class:`TemplateManager.__init__`.
        """
        self.config = config
        self.template_manager = TemplateManager(custom_template_dir=config.template_dir)
        self.system_template_override = None
        self.user_template_override = None

        # One-shot info log per process. The attribute lives on the logger
        # itself (not on `self`) because a fresh sampler instance is
        # created per worker, and we still only want one log line per
        # process even if the controller re-creates the sampler.
        if not hasattr(logger, "_prompt_sampler_logged"):
            logger.info("Initialized prompt sampler")
            logger._prompt_sampler_logged = True

    def set_templates(
        self, system_template: Optional[str] = None, user_template: Optional[str] = None
    ) -> None:
        """Override the default system / user template *names*.

        Either argument may be ``None`` to leave that side unchanged from
        whatever it was before (initially ``None``, meaning "use config
        / default"). The stored values are template *names* (keys into
        :class:`TemplateManager`), not raw strings — they're resolved at
        render time via ``template_manager.get_template(name)``.

        Args:
            system_template: Template name for the system message
                (e.g. ``"evaluator_system_message"``).
            user_template: Template name for the user message.

        Returns:
            ``None``. Mutates ``self.system_template_override`` and/or
            ``self.user_template_override``.

        Called by:
            * :func:`fhe_evolve.process_parallel._init_worker` — flips
              the dedicated evaluator sampler to
              ``evaluator_system_message``.
        """
        self.system_template_override = system_template
        self.user_template_override = user_template
        logger.info(f"Set custom templates: system={system_template}, user={user_template}")

    def _slot_counts_for_mode(self, mode: Optional[str]) -> Optional[Dict[str, int]]:
        """Return the per-section slot counts for *mode* or ``None``.

        ``None`` is returned when the caller didn't supply a mode or when
        the mode key is not in :attr:`PromptConfig.mode_slot_counts`. The
        latter is a soft failure: the prompt rendering falls back to the
        legacy ``num_top_programs`` / ``num_diverse_programs`` values
        instead of crashing on an unknown mode string.

        The recognised slot keys are ``top`` / ``diverse`` /
        ``inspirations`` / ``failed``. All four must be present, ints,
        and non-negative — anything else triggers the fall-back. This
        is deliberately strict because partially-populated tables would
        silently drop sections.

        Args:
            mode: Mode name (``"exploit"`` / ``"explore"`` / ``None``).

        Returns:
            ``Dict[str, int]`` with the four slot keys, or ``None``.

        Called by:
            * :meth:`build_prompt`.
        """
        if not mode:
            return None
        table = getattr(self.config, "mode_slot_counts", None) or {}
        slots = table.get(mode)
        if not isinstance(slots, dict):
            return None
        # Validate the four required keys without quietly substituting
        # silly defaults — a misconfigured table should fall back to the
        # legacy path rather than render with random integers.
        for key in ("top", "diverse", "inspirations", "failed"):
            if not isinstance(slots.get(key), int) or slots[key] < 0:
                return None
        return slots

    def build_exploit_prompt(
        self,
        current_program: str,
        program_metrics: Dict[str, Any],
        *,
        partner_code: Optional[str] = None,
        partner_metrics: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, str]:
        """Exploit-regime full-rewrite prompt.

        Thin convenience wrapper over :meth:`build_prompt` that fixes
        ``mode="exploit"``. Exploit mode favours top-heavy slot counts
        (more Pareto-front anchors, fewer inspirations) and a higher
        failed-children budget so the LLM has a detailed avoidance
        signal while it refines the local basin.

        When ``partner_code`` is supplied this becomes a crossover
        prompt: P1 + P2 are shown side by side with explicit per-metric
        deltas, a cell flag when the parents land in different
        ``(vec_ratio, rotation_share)`` cells, and failed children
        dedup'd across both parents (capped at 3). The guidance suffix
        instructs the LLM to *combine best features while staying
        structurally conservative*.

        Args:
            current_program: P1 source code (the parent).
            program_metrics: P1 metrics dict.
            partner_code: Optional P2 source code; presence promotes
                this to crossover.
            partner_metrics: Optional P2 metrics dict.
            **kwargs: Forwarded to :meth:`build_prompt`.

        Returns:
            ``{"system": ..., "user": ...}``.

        Called by:
            * :class:`fhe_evolve.process_parallel.IterateWorker` and
              tests in ``tests/test_crossover_redesign.py``.

        Calls:
            * :meth:`build_prompt` with ``mode="exploit"``.
        """
        return self.build_prompt(
            current_program=current_program,
            program_metrics=program_metrics,
            partner_code=partner_code,
            partner_metrics=partner_metrics,
            mode="exploit",
            **kwargs,
        )

    def build_explore_prompt(
        self,
        current_program: str,
        program_metrics: Dict[str, Any],
        *,
        partner_code: Optional[str] = None,
        partner_metrics: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, str]:
        """Explore-regime full-rewrite prompt.

        Thin convenience wrapper over :meth:`build_prompt` that fixes
        ``mode="explore"``. Explore mode favours diverse-heavy slot
        counts (fewer top anchors, more inspirations from distant cells,
        a single failed-child for context) so the LLM is encouraged to
        jump basins rather than refine.

        When ``partner_code`` is supplied this becomes a crossover
        prompt: the diversity reference (top programs / diverse slot)
        and the failed-children section are both omitted — the second
        parent already provides structural diversity, and the focus is
        synthesis, not avoidance. The op-count profile diff between the
        parents is rendered explicitly. The guidance suffix instructs
        the LLM to *synthesise a novel structure preserving neither
        parent's structure*.

        Args:
            current_program: P1 source code.
            program_metrics: P1 metrics dict.
            partner_code: Optional P2 source code.
            partner_metrics: Optional P2 metrics dict.
            **kwargs: Forwarded to :meth:`build_prompt`.

        Returns:
            ``{"system": ..., "user": ...}``.

        Called by:
            * :class:`fhe_evolve.process_parallel.IterateWorker` and
              tests in ``tests/test_crossover_redesign.py``.

        Calls:
            * :meth:`build_prompt` with ``mode="explore"``.
        """
        return self.build_prompt(
            current_program=current_program,
            program_metrics=program_metrics,
            partner_code=partner_code,
            partner_metrics=partner_metrics,
            mode="explore",
            **kwargs,
        )

    def build_prompt(
        self,
        current_program: str = "",
        parent_program: str = "",
        program_metrics: Dict[str, float] = {},
        previous_programs: List[Dict[str, Any]] = [],
        top_programs: List[Dict[str, Any]] = [],
        inspirations: List[Dict[str, Any]] = [],
        language: str = "veclang",
        evolution_round: int = 0,
        template_key: Optional[str] = None,
        program_artifacts: Optional[Dict[str, Union[str, bytes]]] = None,
        feature_dimensions: Optional[List[str]] = None,
        mode: Optional[str] = None,
        partner_code: Optional[str] = None,
        partner_metrics: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, str]:
        """Render a full-rewrite prompt — the main entry point.

        Composes every prompt slot the LLM sees on a single mutation
        call. The flow is:

        1. **Mode → slot counts.** Resolve ``mode`` via
           :meth:`_slot_counts_for_mode`. Apply crossover overrides
           (clamp inspirations to ≤2; in explore-crossover, zero out
           diverse and failed slots).
        2. **Truncate inspirations** to the resolved slot count;
           ``top_programs`` is left full so the diverse-program
           selection can pick from the sub-elite tail.
        3. **Dedup parent + partner** out of the top/inspiration lists
           by ``id`` so the LLM doesn't see either parent re-injected as
           an "anchor".
        4. **Resolve user/system templates.** Default user template is
           ``full_rewrite_user``; ``template_key`` and
           ``self.user_template_override`` override (in that order).
        5. **Format individual slots** — see numbered subsections in
           the implementation comments.
        6. **Inject memory hints.** ``evaluation_feedback`` appends to
           ``improvement_areas``; ``meta_hints`` and
           ``applicable_patterns`` append to ``guidance_section``.
        7. **Build crossover blocks** when ``is_crossover`` —
           regime-specific partner panel + guidance suffix.
        8. **Render** the user template via ``str.format`` with all the
           composed slots; **splice** the partner section directly
           after the parent's code fence.

        ``mode`` selects per-section slot counts from
        ``PromptConfig.mode_slot_counts``. Recognised values are
        ``"exploit"`` / ``"explore"``; ``None`` or unknown values fall
        back to the legacy ``num_top_programs`` / ``num_diverse_programs``
        defaults.

        When ``partner_code`` and ``partner_metrics`` are both supplied
        this is a *crossover* render: a second-parent section is added
        and regime-specific overrides apply (see
        :meth:`build_exploit_prompt` / :meth:`build_explore_prompt`).

        Args:
            current_program: Parent expression (rendered verbatim in a
                fenced ``{language}`` block — also used as the splice
                anchor for the partner section).
            parent_program: Compatibility shim for older callers; not
                actually used in the current rendering path.
            program_metrics: Parent's metrics dict; drives the parent
                metric block, the relative-position labels, and
                vs-previous comparisons.
            previous_programs: Parent's recent attempt history; last 3
                are rendered into ``Previous Attempts``.
            top_programs: Pre-sampled list of top programs from the
                archive (Pareto-front first). The full list is passed
                through so :meth:`_format_evolution_history` can split
                it into "top" + "diverse" tiers.
            inspirations: Pre-sampled list of structurally distant
                archive entries; truncated to the per-mode slot.
            language: Code-fence tag (defaults to ``"veclang"``).
            evolution_round: Round counter; carried through for callers
                that want to interpolate it into custom templates. Not
                read by the default templates.
            template_key: Optional explicit user-template name (highest
                precedence — overrides ``self.user_template_override``).
            program_artifacts: Optional ``{name: str|bytes}`` of
                last-execution artefacts (stdout, traces). Rendered
                only when ``config.include_artifacts`` is true.
            feature_dimensions: Run's feature dim names (used for
                cross-cell labels and feature coords).
            mode: ``"exploit"`` / ``"explore"`` / ``None``.
            partner_code: P2 source code (crossover only).
            partner_metrics: P2 metrics (crossover only).
            **kwargs: Soft inputs popped here:

                * ``mode_context``: prelude block (from
                  ``mode_context_*.txt``).
                * ``guidance_section``: caller-supplied strategy hints.
                * ``evaluation_feedback``: post-evaluation feedback
                  (appended to ``improvement_areas``).
                * ``meta_hints``: stagnation/meta-guidance LLM output
                  (appended to ``guidance_section``).
                * ``applicable_patterns``: pre-rendered cross-benchmark
                  patterns (also appended to ``guidance_section``).
                * ``failed_children``: list of recent failed mutations.

                Anything else falls through into the user template's
                ``str.format`` call.

        Returns:
            ``{"system": ..., "user": ...}``.

        Called by:
            * :meth:`build_exploit_prompt`, :meth:`build_explore_prompt`
              (set ``mode``).
            * :class:`Controller`, ``IterateWorker``, and tests
              (call directly without ``mode`` for legacy paths).

        Calls:
            * :meth:`_slot_counts_for_mode`,
              :meth:`_format_metrics`,
              :meth:`_identify_improvement_areas`,
              :meth:`_format_evolution_history`,
              :meth:`_render_artifacts`,
              :meth:`_apply_template_variations`,
              :meth:`_build_comparison_pool`,
              :meth:`_build_crossover_blocks`.
            * :func:`_format_metrics_block`,
              :func:`_format_failed_children_section`.
            * :func:`fhe_evolve.utils.metrics_utils.format_feature_coordinates`.
        """
        # Crossover mode requires BOTH partner fields. Just having
        # partner_code without metrics (or vice versa) reverts to single
        # parent — partial info would render incomplete blocks.
        is_crossover = bool(partner_code and partner_metrics is not None)
        slot_counts = self._slot_counts_for_mode(mode)

        # ----- (1) Crossover overrides on slot truncation -------------------
        # The second parent is already in the prompt, so the inspiration
        # budget shrinks; the other knobs depend on the regime. We copy
        # the dict before mutating so we don't tamper with
        # ``config.mode_slot_counts`` (which is shared across iterations).
        if is_crossover and slot_counts is not None:
            slot_counts = dict(slot_counts)
            slot_counts["inspirations"] = min(slot_counts["inspirations"], 2)
            if mode == "explore":
                # Explore-crossover: diversity reference and failure
                # context both get suppressed — focus is synthesis, and
                # the partner already provides structural variety.
                slot_counts["diverse"] = 0
                slot_counts["failed"] = 0

        # ----- (2) Truncate inspirations; keep top_programs full -----------
        # ``top_programs`` is left untruncated here because the
        # downstream ``_format_evolution_history`` splits it into the
        # "top" tier and the "diverse" tier (sub-elite). Truncating it
        # now would starve the diverse selector of candidates.
        if slot_counts is not None:
            top_programs = list(top_programs)
            inspirations = list(inspirations)[: slot_counts["inspirations"]]

        # ----- (3) Crossover-time elite-ref dedup --------------------------
        # Scrub P1 *and* P2 from any top-program / inspiration list so
        # the LLM doesn't see either parent re-injected as an "anchor"
        # alongside the parent block. Without this, a Pareto-front
        # parent paired with another Pareto-front partner would have
        # both re-rendered in the "Best Expressions" section,
        # introducing redundant context.
        partner_id: Optional[str] = None
        if is_crossover:
            partner_id = (partner_metrics or {}).get("id")
            parent_id = (program_metrics or {}).get("id")
            exclude_ids = {pid for pid in (parent_id, partner_id) if pid}
            if exclude_ids:
                def _id_of(p: Dict[str, Any]) -> Optional[str]:
                    return p.get("id") if isinstance(p, dict) else None
                top_programs = [p for p in top_programs if _id_of(p) not in exclude_ids]
                inspirations = [p for p in inspirations if _id_of(p) not in exclude_ids]

        # ----- (4) Template selection (no diff option) ---------------------
        # Precedence: explicit ``template_key`` wins, then a stored
        # override (set by :meth:`set_templates`), then the canonical
        # default ``full_rewrite_user``. The "no diff option" comment is
        # historic: an earlier version of the codebase had a "diff" user
        # template; that path was removed in v2 since the LLM proved
        # better at full rewrites than at applying diffs.
        if template_key:
            user_template_key = template_key
        elif self.user_template_override:
            user_template_key = self.user_template_override
        else:
            user_template_key = "full_rewrite_user"

        user_template = self.template_manager.get_template(user_template_key)

        # ----- (5a) System message resolution ------------------------------
        # Three-tier resolution:
        #   - explicit override (from :meth:`set_templates`),
        #   - config.system_message: if it names a known template, load
        #     that template's contents; otherwise it's used verbatim as
        #     the literal system string,
        #   - implicit fallback: the literal config.system_message string.
        if self.system_template_override:
            system_message = self.template_manager.get_template(self.system_template_override)
        else:
            system_message = self.config.system_message
            if system_message in self.template_manager.templates:
                system_message = self.template_manager.get_template(system_message)

        # ----- (5b) Format raw metrics -------------------------------------
        # The "Detailed Metrics" section in the user template gets a
        # bullet list of every metric, even auxiliary ones — the
        # metrics_block above only carries the curated Pareto subset.
        metrics_str = self._format_metrics(program_metrics)

        # ----- (5c) Identify improvement areas (heuristic guidance) --------
        # Synthesises the "Focus Areas" bullet list: vs-previous-attempt
        # delta, feature-region hint, code-too-long warnings, and the
        # large-expression surgical-edit nudge.
        improvement_areas = self._identify_improvement_areas(
            current_program, parent_program, program_metrics, previous_programs, feature_dimensions
        )

        # ----- (5d) Build the Evolution History block ----------------------
        # Renders previous attempts + top programs + diverse programs +
        # inspirations into the single ``evolution_history`` slot.
        # ``slot_counts`` is forwarded so the same per-mode budget
        # decides top/diverse splits.
        evolution_history = self._format_evolution_history(
            previous_programs, top_programs, inspirations, language,
            feature_dimensions, parent_metrics=program_metrics,
            slot_counts=slot_counts,
        )

        # ----- (5e) Artifact section ---------------------------------------
        # Optional; only rendered when both the config flag is true AND
        # the caller supplied artifacts. Empty otherwise (so the slot
        # interpolates as "" and the template gracefully collapses).
        artifacts_section = ""
        if self.config.include_artifacts and program_artifacts:
            artifacts_section = self._render_artifacts(program_artifacts)

        # ----- (5f) Apply template stochasticity ---------------------------
        # When enabled, this mutates the *user template string itself*
        # (not the data) by picking a random variant for each
        # ``{key}`` placeholder listed in ``config.template_variations``.
        # Prevents the model from over-anchoring on exact prompt phrasing
        # across many iterations.
        if self.config.use_template_stochasticity:
            user_template = self._apply_template_variations(user_template)

        # ----- (5g) Build comparison pool + metric block for the parent ----
        # The pool mixes top + inspirations so Pareto status / tertile
        # labels don't collapse into the local basin. ``feature_coords``
        # is rendered separately because it's a different shape (point
        # location, not bucket).
        feature_dimensions = feature_dimensions or []
        comparison_pool = self._build_comparison_pool(top_programs, inspirations)
        metrics_block = _format_metrics_block(program_metrics, comparison_pool)
        feature_coords = format_feature_coordinates(program_metrics, feature_dimensions)

        # ----- (5h) Pop optional kwargs ------------------------------------
        # ``mode_context`` is the regime prelude (from
        # mode_context_exploit.txt / mode_context_explore.txt or
        # caller-rendered for break-basin).
        # ``guidance_section`` collects strategy hints; we'll keep
        # appending to it below (meta hints, patterns, crossover guidance).
        mode_context = str(kwargs.pop("mode_context", ""))
        guidance_section = str(kwargs.pop("guidance_section", ""))

        # ----- (6a) Adaptive feedback / meta hints -------------------------
        # ``evaluation_feedback`` is per-iteration LLM-judge / metric
        # feedback that gets *prepended* into the focus-areas list.
        # ``meta_hints`` is the output of the meta-guidance LLM (a
        # second-tier model that suggests strategy when stagnation is
        # detected); it's appended to guidance_section.
        evaluation_feedback = str(kwargs.pop("evaluation_feedback", ""))
        meta_hints = str(kwargs.pop("meta_hints", ""))

        # ----- (6b) Pattern-memory hints -----------------------------------
        # Phase 3: pattern-memory-driven hints. ``applicable_patterns`` is a
        # pre-rendered string produced by the main loop via
        # :func:`format_applicable_patterns` (no-op when memory is disabled or
        # no matches). We attach it to the guidance section so it sits next to
        # other strategy hints rather than in the evolution history. Doing
        # the rendering caller-side keeps the heavy pattern-match logic out
        # of the per-iteration hot path of the worker.
        applicable_patterns = str(kwargs.pop("applicable_patterns", ""))

        # ----- (6c) Failed children slot -----------------------------------
        # 3c: failed-children slot. The caller (process_parallel) supplies
        # the most recent failed mutations of the current parent so the LLM
        # can see what's *not* working. Empty list → empty section, omitted
        # cleanly from the rendered prompt. 3d: when ``mode`` is supplied,
        # truncate to the per-mode failed-children budget so explore-mode
        # prompts don't drown synthesis under avoidance noise. Note: in
        # explore-crossover this budget is forced to 0 above, so the
        # section is suppressed entirely for those renders.
        failed_children = kwargs.pop("failed_children", []) or []
        if slot_counts is not None:
            failed_children = list(failed_children)[: slot_counts["failed"]]
        failed_children_section = _format_failed_children_section(failed_children, language)

        # ----- (6d) Inject feedback into the right sections ---------------
        # evaluation_feedback joins the focus-areas bullet list because
        # it's specifically about "what to fix in this attempt".
        if evaluation_feedback:
            improvement_areas += f"\n- EVALUATION FEEDBACK: {evaluation_feedback}"

        # meta_hints joins the guidance section (single newline — meta
        # hints are typically a paragraph, not a structured block).
        if meta_hints:
            guidance_section = (guidance_section + "\n" + meta_hints).strip() if guidance_section else meta_hints

        # applicable_patterns is a multi-block markdown section, so use
        # a paragraph break instead of a single newline.
        if applicable_patterns:
            guidance_section = (
                (guidance_section + "\n\n" + applicable_patterns).strip()
                if guidance_section else applicable_patterns
            )

        # ----- (7) Crossover-specific blocks ------------------------------
        # Crossover-specific content: a P2 section + regime-specific
        # context (cell flag for exploit, op-count diff for explore) plus
        # a closing instruction that overrides the single-parent
        # "improve at least one objective" framing with a "combine /
        # synthesise" framing. Regime defaults to "exploit" when the
        # caller provided partner data without an explicit mode (rare,
        # but tests exercise it).
        partner_section = ""
        crossover_guidance = ""
        if is_crossover:
            partner_section, crossover_guidance = self._build_crossover_blocks(
                regime=mode or "exploit",
                parent_metrics=program_metrics,
                partner_code=partner_code,
                partner_metrics=partner_metrics,
                feature_dimensions=feature_dimensions,
                language=language,
            )
            if crossover_guidance:
                guidance_section = (
                    (guidance_section + "\n\n" + crossover_guidance).strip()
                    if guidance_section else crossover_guidance
                )

        # ----- (8a) Render the user template with all slots ---------------
        # Every keyword here corresponds to a ``{placeholder}`` in the
        # template (see ``prompts/veclang/full_rewrite_user.txt``).
        # ``**kwargs`` forwards any leftover keys the caller passed —
        # tests use this to splice in custom placeholders.
        user_message = user_template.format(
            metrics=metrics_str,
            mode_context=mode_context,
            metrics_block=metrics_block,
            feature_coords=feature_coords,
            feature_dimensions=", ".join(feature_dimensions) if feature_dimensions else "None",
            improvement_areas=improvement_areas,
            evolution_history=evolution_history,
            failed_children=failed_children_section,
            current_program=current_program,
            language=language,
            artifacts=artifacts_section,
            guidance_section=guidance_section,
            **kwargs,
        )

        # ----- (8b) Splice in the crossover partner block -----------------
        # We don't add a {partner_section} placeholder to the user
        # template because we want the partner panel to appear *exactly
        # after* the parent's code block — anchoring on the closing
        # fence of ``current_program`` puts P2 visually adjacent to P1
        # without touching the rest of the layout.
        if partner_section:
            anchor = f"```{language}\n{current_program}\n```"
            if anchor in user_message:
                user_message = user_message.replace(
                    anchor, anchor + "\n\n" + partner_section, 1,
                )
            else:
                # Defensive fallback: append at the end of the user message.
                # Hits when the parent code contains characters that broke
                # the anchor match (e.g. the rare case where a templated
                # variation altered the surrounding fences).
                user_message = user_message + "\n\n" + partner_section

        return {"system": system_message, "user": user_message}

    def _build_crossover_blocks(
        self,
        *,
        regime: str,
        parent_metrics: Dict[str, Any],
        partner_code: str,
        partner_metrics: Dict[str, Any],
        feature_dimensions: Sequence[str],
        language: str,
    ) -> Tuple[str, str]:
        """Return ``(partner_section, guidance_suffix)`` for a crossover render.

        The two regimes diverge in exactly three places:

        * **Auxiliary block** — exploit shows a per-metric delta table
          (precise differences); explore shows an op-count signature
          diff (structural distance).
        * **Cell context** — exploit shows a one-line cell flag only
          when parents disagree; explore shows a multi-line context
          block listing both parents' regions.
        * **Guidance suffix** — exploit says "combine, stay
          conservative"; explore says "synthesise novel, preserve
          neither".

        The partner panel header + metric block + fenced code block is
        shared between regimes.

        Args:
            regime: ``"exploit"`` or ``"explore"`` (default ``"exploit"``
                in the caller when no mode is supplied).
            parent_metrics: P1 metrics.
            partner_code: P2 source.
            partner_metrics: P2 metrics.
            feature_dimensions: Run's feature dimension names.
            language: Code-fence tag.

        Returns:
            Tuple of (partner_section, guidance_suffix) — both already
            formatted; both empty-string-safe.

        Called by:
            * :meth:`build_prompt` when ``is_crossover`` is true.

        Calls:
            * :func:`_format_metrics_block`,
              :func:`_format_structural_diff`,
              :func:`_crossover_cell_context`,
              :func:`_format_per_metric_delta`,
              :func:`_crossover_cell_flag`.
        """
        # The partner's metric block compares P2 against the
        # {P1, P2} pool — a tiny pool, but enough to make
        # "non-dominated" / "dominated" meaningful relative to P1.
        comparison = [parent_metrics, partner_metrics]
        partner_block = _format_metrics_block(partner_metrics, comparison)
        lines: List[str] = [
            "## Crossover Partner (Parent 2)",
            "",
            partner_block,
            f"```{language}",
            partner_code,
            "```",
        ]

        if regime == "explore":
            # Explore-crossover: structural diff + multi-line cell context.
            diff = _format_structural_diff(parent_metrics, partner_metrics)
            if diff:
                lines.append("")
                lines.append(diff)
            cell_ctx = _crossover_cell_context(
                parent_metrics, partner_metrics, feature_dimensions,
            )
            if cell_ctx:
                lines.append("")
                lines.append(cell_ctx)
            # Strong-novelty framing: tell the LLM explicitly NOT to
            # mimic either parent. Without this the model defaults to
            # template-matching the closer parent.
            guidance_suffix = (
                "Synthesise a novel structure from these two approaches. "
                "Preserve neither parent's structure. Avoid the basin shown above."
            )
        else:  # exploit (default)
            # Exploit-crossover: precise per-metric delta + one-line
            # cell flag (only when bands disagree).
            delta = _format_per_metric_delta(parent_metrics, partner_metrics)
            if delta:
                lines.append("")
                lines.append(delta)
            cell_flag = _crossover_cell_flag(
                parent_metrics, partner_metrics, feature_dimensions,
            )
            if cell_flag:
                lines.append("")
                lines.append(cell_flag)
            # Conservative-merge framing: keep what works on both sides.
            guidance_suffix = (
                "Combine the best features of both parents. "
                "Stay structurally conservative."
            )

        return "\n".join(lines), guidance_suffix

    def _format_metrics(self, metrics: Dict[str, float]) -> str:
        """Render the "Detailed Metrics" bullet list.

        Distinct from :func:`_format_metrics_block` — this one is a
        full dump of every metric the program has, not a curated
        Pareto-only block. Intended for the ``# Detailed Metrics``
        section of the user template, where the LLM can scan the
        complete picture.

        Each entry becomes ``- name: value``. Numeric values render
        with 4 decimal places (consistent precision for downstream
        comparisons in human review); non-numeric values fall through
        to ``str()``. The nested try/except guards exotic numeric
        types (e.g. ``Decimal``) that don't accept ``%.4f``.

        Args:
            metrics: Per-program metrics dict.

        Returns:
            Newline-joined bullet list. Empty string if ``metrics``
            is empty.

        Called by:
            * :meth:`build_prompt` (parent metrics).
            * :meth:`build_break_basin_prompt` (donor metrics).
        """
        formatted_parts = []
        for name, value in metrics.items():
            if isinstance(value, (int, float)):
                try:
                    formatted_parts.append(f"- {name}: {value:.4f}")
                except (ValueError, TypeError):
                    # Defensive: extremely large / NaN / unusual numeric
                    # subtypes that don't accept fixed-precision format.
                    formatted_parts.append(f"- {name}: {value}")
            else:
                formatted_parts.append(f"- {name}: {value}")
        return "\n".join(formatted_parts)

    @staticmethod
    def _objective_comparison_against_previous(
        current_metrics: Dict[str, Any],
        previous_programs: Sequence[Dict[str, Any]],
    ) -> Optional[str]:
        """Compare current per-objective values against the most recent attempt.

        Walks ``previous_programs`` *backwards* to find the freshest
        entry that has a usable ``metrics`` dict, then renders a per-
        objective trade-off line. The comparison is only against the
        *single* most recent attempt rather than an aggregate — gives
        the LLM a tight "did the last move help or hurt?" signal.

        Returns a short trade-off summary like ``"vs previous attempt: depth
        5→3 (improved), cost 120→145 (regressed)"``, or ``None`` when no
        previous attempt has both objectives populated.

        Outcomes:

        * ``cur < prv``  → ``"improved"`` (lower is better on both objectives)
        * ``cur > prv``  → ``"regressed"``
        * ``cur == prv`` → ``"stable"``

        Args:
            current_metrics: Current parent's metrics.
            previous_programs: Sequence of prior attempt records.

        Returns:
            Comparison string or ``None``.

        Called by:
            * :meth:`_identify_improvement_areas`.

        Calls:
            * (no other private helpers; pure dict + numeric ops).
        """
        if not previous_programs:
            return None
        # Walk backwards (most-recent-first) for the first usable entry —
        # not every prior attempt has a populated ``metrics`` dict
        # (e.g. those that failed at the parsing stage).
        prev_metrics: Optional[Dict[str, Any]] = None
        for prog in reversed(list(previous_programs)):
            if isinstance(prog, dict):
                m = prog.get("metrics")
                if isinstance(m, dict):
                    prev_metrics = m
                    break
        if prev_metrics is None:
            return None

        # Short labels match those used in :func:`_relative_position`,
        # so the LLM sees a consistent vocabulary.
        labels = ("depth", "cost")
        parts: List[str] = []
        for key, label in zip(_PARETO_OBJECTIVES, labels):
            cur = current_metrics.get(key)
            prv = prev_metrics.get(key)
            if not isinstance(cur, (int, float)) or not isinstance(prv, (int, float)):
                continue
            cur_f = float(cur)
            prv_f = float(prv)
            # Lower-is-better on both Pareto objectives.
            if cur_f < prv_f:
                outcome = "improved"
            elif cur_f > prv_f:
                outcome = "regressed"
            else:
                outcome = "stable"
            parts.append(f"{label} {prv_f:g}→{cur_f:g} ({outcome})")
        if not parts:
            return None
        return "vs previous attempt: " + ", ".join(parts)

    @staticmethod
    def _build_comparison_pool(
        top_programs: Sequence[Dict[str, Any]],
        inspirations: Sequence[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Collect a pool of metric dicts to anchor Pareto / tertile labels.

        The pool deliberately mixes top programs and inspirations: top
        programs anchor the high-quality region, inspirations include
        structurally distant points so the relative-position label has
        spread instead of collapsing into the local basin. Without the
        inspirations, every program in the prompt would land in the
        same tertile bucket and the labels would carry no information.

        Skips non-dict entries and entries whose ``metrics`` field
        isn't a dict — defensive against malformed inputs.

        Args:
            top_programs: Top-program list (full, before slot trim).
            inspirations: Inspiration list (already trimmed).

        Returns:
            Flat list of metric dicts in (top, inspiration) order.

        Called by:
            * :meth:`build_prompt`.
            * :meth:`_format_evolution_history` (re-uses pool when the
              caller didn't pass one).
            * :meth:`_format_inspirations_section` (fallback).
        """
        pool: List[Dict[str, Any]] = []
        for src in (top_programs, inspirations):
            for prog in src or []:
                if isinstance(prog, dict):
                    m = prog.get("metrics")
                    if isinstance(m, dict):
                        pool.append(m)
        return pool

    def _identify_improvement_areas(
        self,
        current_program: str,
        parent_program: str,
        metrics: Dict[str, float],
        previous_programs: List[Dict[str, Any]],
        feature_dimensions: Optional[List[str]] = None,
    ) -> str:
        """Build the "Focus Areas" bullet list shown to the LLM.

        Combines several heuristic signals into a single newline-joined
        list of ``- ...`` bullets. Each contributing signal is optional
        and silent when missing; if *every* signal is absent a single
        "no specific guidance" fragment fills the slot so the section
        never renders empty.

        Signals (in order of appearance):

        1. **Vs-previous-attempt summary** — per-objective trade-off
           against the most recent successful attempt (improved /
           regressed / stable on depth and cost).
        2. **Feature region hint** — current MOQD cell coordinates,
           or the ``no_feature_coordinates`` fragment if the run has
           no feature dimensions populated yet.
        3. **Code-too-long fragment** — uses
           ``config.suggest_simplification_after_chars`` (default 2000)
           to nudge the LLM toward simpler rewrites.
        4. **Large-expression surgical-edit warning** — fires when the
           parent exceeds 5000 chars; explicitly tells the LLM NOT to
           rewrite from scratch and to preserve Vec lane counts. This
           is the single most aggressive piece of phrasing in the
           prompt because LLMs reliably mangle large rewrites.

        Args:
            current_program: Parent expression.
            parent_program: Compatibility shim (unused).
            metrics: Parent metrics.
            previous_programs: Parent's recent attempts.
            feature_dimensions: Run's feature dim names.

        Returns:
            Newline-joined ``- bullet`` list. Always non-empty.

        Called by:
            * :meth:`build_prompt`.

        Calls:
            * :meth:`_objective_comparison_against_previous`.
            * :func:`format_feature_coordinates`.
            * :meth:`TemplateManager.get_fragment` for all label fragments.
        """
        improvement_areas = []
        feature_dimensions = feature_dimensions or []

        # Signal 1: vs-previous trade-off
        comparison = self._objective_comparison_against_previous(metrics, previous_programs)
        if comparison:
            improvement_areas.append(comparison)

        # Signal 2: feature region — either coords or the
        # "no coordinates yet" fragment when the run hasn't populated
        # any of the feature dims.
        if feature_dimensions:
            feature_coords = format_feature_coordinates(metrics, feature_dimensions)
            if feature_coords == "":
                msg = self.template_manager.get_fragment("no_feature_coordinates")
            else:
                msg = self.template_manager.get_fragment("exploring_region", features=feature_coords)
            improvement_areas.append(msg)

        # Signal 3: configurable "code too long" hint at a soft threshold.
        threshold = self.config.suggest_simplification_after_chars
        if threshold and len(current_program) > threshold:
            msg = self.template_manager.get_fragment("code_too_long", threshold=threshold)
            improvement_areas.append(msg)

        # Signal 4: hard-coded large-expression surgical-edit warning.
        # Hard-coded (not a fragment) because the phrasing is critical
        # — LLMs mangle full rewrites of long expressions, so the
        # message has to be SHOUTY and specific to suppress that
        # behaviour. The 5000-char threshold is empirical.
        if len(current_program) > 5000:
            improvement_areas.append(
                f"LARGE EXPRESSION ({len(current_program)} chars). Do NOT rewrite from scratch. "
                f"Copy the full expression and make ONE small surgical edit to a specific sub-tree. "
                f"The Vec must keep exactly the same number of lanes."
            )

        # Default fallback so the slot never renders blank.
        if not improvement_areas:
            improvement_areas.append(self.template_manager.get_fragment("no_specific_guidance"))

        return "\n".join(f"- {area}" for area in improvement_areas)

    def _format_evolution_history(
        self,
        previous_programs: List[Dict[str, Any]],
        top_programs: List[Dict[str, Any]],
        inspirations: List[Dict[str, Any]],
        language: str,
        feature_dimensions: Optional[List[str]] = None,
        parent_metrics: Optional[Dict[str, Any]] = None,
        slot_counts: Optional[Dict[str, int]] = None,
    ) -> str:
        """Render the entire ``# Evolution History`` block.

        Composes three concentric sub-sections:

        1. **Previous Attempts** — last 3 of the parent's own history,
           reversed (most recent first), each labelled with a verdict
           ("All metrics improved" / "regressed" / "mixed") computed
           by comparing the attempt to *its own* parent_metrics
           snapshot. Pulled from each program's
           ``changes_description`` / ``metadata['changes']`` plus its
           full metrics dict.
        2. **Best Expressions** = ``top_programs`` (Pareto front,
           rendered first, ``num_top`` of them) + ``Alternative
           Approaches`` (the diverse selector's sub-elite picks,
           ``num_diverse`` of them).
        3. **Diverse Approaches** (Inspirations) — appended via
           :meth:`_format_inspirations_section`.

        The diverse selection is the most algorithmically interesting
        piece: programs are picked from ``top_programs[num_top:]`` (the
        sub-elite) by max-min Hamming distance on ``operation_counts``
        relative to the already-shown top programs. This deliberately
        *avoids* random sampling in basin-concentrated archives where
        random samples would just be more basin members reinforcing the
        LLM's anchor on the local optimum.

        The comparison pool fed to per-program metric blocks uses *all*
        ``top_programs`` (including those past the prompt cut) plus
        inspirations, so Pareto labels reflect the archive shape
        instead of only the visible slice.

        Args:
            previous_programs: Parent's prior attempts; only the last 3
                are rendered.
            top_programs: Pre-sampled top + sub-elite list.
            inspirations: Pre-sampled inspirations (already trimmed).
            language: Code-fence tag.
            feature_dimensions: Run's feature dim names.
            parent_metrics: Current parent's metrics, threaded into
                inspirations for cross-cell descriptors.
            slot_counts: Per-mode slot counts; if absent uses
                ``config.num_top_programs`` / ``num_diverse_programs``.

        Returns:
            Filled ``evolution_history.txt`` template.

        Called by:
            * :meth:`build_prompt`.

        Calls:
            * :meth:`TemplateManager.get_template` /
              :meth:`TemplateManager.get_fragment`.
            * :meth:`_build_comparison_pool`,
              :meth:`_select_diverse_programs`,
              :meth:`_build_key_features`,
              :meth:`_format_inspirations_section`.
            * :func:`_format_metrics_block`.
        """
        history_template = self.template_manager.get_template("evolution_history")
        previous_attempt_template = self.template_manager.get_template("previous_attempt")
        top_program_template = self.template_manager.get_template("top_program")

        # 3d: per-mode slot overrides for top / diverse counts. ``None``
        # means "no mode supplied" → fall back to the legacy config
        # values (defaults: 3 top + 2 diverse).
        if slot_counts is not None:
            num_top = slot_counts["top"]
            num_diverse = slot_counts["diverse"]
        else:
            num_top = self.config.num_top_programs
            num_diverse = self.config.num_diverse_programs

        # ----- Sub-section 1: Previous Attempts ---------------------------
        # Take the LAST 3 entries (history is in chronological order, so
        # the slice grabs the freshest), then iterate REVERSED so the
        # most-recent attempt renders first. ``attempt_number`` counts
        # from the global attempt number (i.e. relative to all of
        # previous_programs, not just the slice).
        previous_attempts_str = ""
        selected_previous = previous_programs[-min(3, len(previous_programs)):]
        for i, program in enumerate(reversed(selected_previous)):
            attempt_number = len(previous_programs) - i
            # Two-tier fallback: top-level changes_description, then
            # metadata.changes, then a generic "unknown transformation"
            # fragment.
            changes = (
                program.get("changes_description")
                or program.get("metadata", {}).get(
                    "changes", self.template_manager.get_fragment("attempt_unknown_changes")
                )
            )

            # Performance line is a comma-separated dump of every metric
            # — same precision as :meth:`_format_metrics`.
            performance_parts = []
            for name, value in program.get("metrics", {}).items():
                if isinstance(value, (int, float)):
                    try:
                        performance_parts.append(f"{name}: {value:.4f}")
                    except (ValueError, TypeError):
                        performance_parts.append(f"{name}: {value}")
                else:
                    performance_parts.append(f"{name}: {value}")
            performance_str = ", ".join(performance_parts)

            # Verdict computation: compare each numeric metric of the
            # attempt to the attempt's own snapshot of its parent. NOTE:
            # the comparison direction here is unusual — `pv > pp` flags
            # "improved" because the metrics that get compared this way
            # are the *normalised* (higher-is-better) ones, not the raw
            # Pareto objectives. The vs-previous summary in
            # ``_objective_comparison_against_previous`` uses the
            # opposite direction because it operates on raw_*  values
            # where lower is better.
            parent_metrics = program.get("metadata", {}).get("parent_metrics", {})
            outcome = self.template_manager.get_fragment("attempt_mixed_metrics")

            program_metrics = program.get("metrics", {})
            improved_flags = []
            regressed_flags = []
            for m in program_metrics:
                pv = program_metrics.get(m, 0)
                pp = parent_metrics.get(m, 0)
                if isinstance(pv, (int, float)) and isinstance(pp, (int, float)):
                    improved_flags.append(pv > pp)
                    regressed_flags.append(pv < pp)

            # All-improved / all-regressed are the unambiguous verdicts;
            # anything mixed falls back to the default "mixed" fragment.
            if improved_flags and all(improved_flags):
                outcome = self.template_manager.get_fragment("attempt_all_metrics_improved")
            elif regressed_flags and all(regressed_flags):
                outcome = self.template_manager.get_fragment("attempt_all_metrics_regressed")

            previous_attempts_str += (
                previous_attempt_template.format(
                    attempt_number=attempt_number,
                    changes=changes,
                    performance=performance_str,
                    outcome=outcome,
                ) + "\n\n"
            )

        # Comparison pool for Pareto status / tertile labels: every top
        # program (including those past the prompt cut) plus inspirations,
        # so the labels reflect the archive instead of just the prompt slice.
        comparison_pool = self._build_comparison_pool(top_programs, inspirations)

        # ----- Sub-section 2a: Top programs (Pareto-front anchors) --------
        # Always full expression code, never changes_description — the
        # LLM needs to see the actual structure of the high-quality
        # programs, not summaries. ``program_number`` is 1-indexed.
        top_programs_str = ""
        selected_top = top_programs[:min(num_top, len(top_programs))]
        for i, program in enumerate(selected_top):
            program_code = program.get("code", "")
            program_metrics = program.get("metrics", {}) if isinstance(program, dict) else {}
            metrics_block = _format_metrics_block(program_metrics, comparison_pool)
            key_features = self._build_key_features(program)

            top_programs_str += (
                top_program_template.format(
                    program_number=i + 1,
                    metrics_block=metrics_block,
                    language=language,
                    program_snippet=program_code,
                    key_features=key_features,
                ) + "\n\n"
            )

        # ----- Sub-section 2b: Diverse programs (sub-elite, max-min) ------
        # Picked for STRUCTURAL diversity vs the top programs, not
        # randomly. This attacks the prompt-level confirmation bias: with
        # random sampling, if the archive is basin-concentrated, the
        # "diverse" section just shows more basin members and reinforces
        # the LLM's anchor on the current local optimum. Max-min op-count
        # distance forces examples with genuinely different operation
        # distributions into the prompt.
        # Numbered ``D1, D2, ...`` to disambiguate from the top tier.
        diverse_programs_str = ""
        if num_diverse > 0 and len(top_programs) > num_top:
            remaining_programs = top_programs[num_top:]
            num_diverse_actual = min(num_diverse, len(remaining_programs))
            if num_diverse_actual > 0:
                diverse_programs = self._select_diverse_programs(
                    remaining_programs,
                    top_programs[:num_top],
                    num_diverse_actual,
                )
                diverse_programs_str += "\n\n## " + self.template_manager.get_fragment("diverse_programs_title") + "\n\n"
                for i, program in enumerate(diverse_programs):
                    program_code = program.get("code", "")
                    program_metrics = program.get("metrics", {}) if isinstance(program, dict) else {}
                    metrics_block = _format_metrics_block(program_metrics, comparison_pool)
                    # Diverse programs get a different fallback prefix
                    # ("Notable metric:") so when key_features collapses
                    # to "first two metric names" the LLM still
                    # understands these are *alternatives*.
                    key_features = self._build_key_features(
                        program,
                        fallback_prefix=self.template_manager.get_fragment("diverse_program_metrics_prefix"),
                    )
                    diverse_programs_str += (
                        top_program_template.format(
                            program_number=f"D{i + 1}",
                            metrics_block=metrics_block,
                            language=language,
                            program_snippet=program_code,
                            key_features=key_features,
                        ) + "\n\n"
                    )

        combined_programs_str = top_programs_str + diverse_programs_str

        # ----- Sub-section 3: Inspirations / Diverse Approaches -----------
        # Separate template so the heading + intro line live there,
        # not here. Section is empty-string-safe when ``inspirations``
        # is empty.
        inspirations_section_str = self._format_inspirations_section(
            inspirations, language, feature_dimensions,
            comparison_pool=comparison_pool, parent_metrics=parent_metrics,
        )

        return history_template.format(
            previous_attempts=previous_attempts_str.strip(),
            top_programs=combined_programs_str.strip(),
            inspirations_section=inspirations_section_str,
        )

    def _select_diverse_programs(
        self,
        pool: List[Dict[str, Any]],
        anchors: List[Dict[str, Any]],
        n: int,
    ) -> List[Dict[str, Any]]:
        """Pick ``n`` diverse programs from ``pool`` (sub-elite programs) that are
        structurally distant from ``anchors`` (the top programs already shown).

        Selection algorithm: greedy max-min Hamming distance on
        ``operation_counts`` against the anchor set
        (:func:`max_min_structural_selection`). This is *not* a uniform
        sample — picks systematically prefer programs whose op-count
        signature is least similar to anything already in the prompt.

        Falls back to uniform random sampling whenever ``pool`` has no
        usable operation_counts signatures — keeps legacy callers and
        tests working.

        The selection is controlled by the config flag
        ``DatabaseConfig.inspiration_selection_mode`` if present on the prompt
        sampler's environment, but the prompt sampler does not hold a database
        config directly; we always attempt structural selection here and degrade
        to random on missing data. This is safe because the database-side
        selection already respects the config flag for the primary inspiration
        channel.

        Args:
            pool: Sub-elite candidate list (typically
                ``top_programs[num_top:]``).
            anchors: Programs already chosen for the top tier — the
                max-min selector tries to be far from these.
            n: Target number of diverse programs.

        Returns:
            ``n`` (or fewer if pool is small) program dicts from ``pool``
            in selection order.

        Called by:
            * :meth:`_format_evolution_history`.

        Calls:
            * :func:`fhe_evolve.utils.code_utils.max_min_structural_selection`.
            * :func:`random.sample` (fallback only).
        """
        if n <= 0 or not pool:
            return []

        # Build (idx, metrics) pairs so the selector can return indices
        # into the original pool (preserving order for deterministic
        # output even when metrics are equal).
        candidates = [
            (idx, prog.get("metrics", {}) if isinstance(prog, dict) else {})
            for idx, prog in enumerate(pool)
        ]

        # Need at least one usable operation_counts signature in the pool
        # — otherwise the structural distance is undefined and the
        # selector would silently degrade to picking the first N.
        has_signature = any(
            isinstance(m.get("operation_counts"), dict) and m.get("operation_counts")
            for _, m in candidates
        )

        if not has_signature:
            # Legacy / insufficient-metrics path: random fallback matches v1 behaviour.
            return random.sample(pool, min(n, len(pool)))

        # Anchors thread through as the "stay-far-from" reference set.
        # The selector itself does the max-min greedy iteration.
        anchor_metrics = [
            a.get("metrics", {}) for a in anchors if isinstance(a, dict) and a.get("metrics")
        ]

        chosen_indices = max_min_structural_selection(
            candidates, n=n, anchors=anchor_metrics
        )
        return [pool[i] for i in chosen_indices]

    def _build_key_features(
        self,
        program: Dict[str, Any],
        fallback_prefix: Optional[str] = None,
    ) -> str:
        """Render the per-program ``key_features`` line.

        This populates the ``Notable: ...`` line in ``top_program.txt``.
        Pareto objectives and execution time live in ``metrics_block``, so
        ``key_features`` only carries the leftover correctness/error signal
        (and a metric-name hint when nothing else is available).

        Resolution order:

        1. If the caller already supplied a ``key_features`` list on the
           program, use it verbatim (joined by ``", "``).
        2. Otherwise derive from ``correctness`` / ``error``:

           * ``correctness == 1.0`` → ``"CORRECT"``
           * non-empty ``error``    → ``"INCORRECT (<error>)"``
           * neither                → empty (and fall through).

        3. If still empty *and* a fallback prefix was supplied (e.g.
           ``"Notable metric:"`` for diverse programs), enumerate the
           first two metric *names* with the prefix to give the LLM
           *something* to hook on. This is a deliberate degradation —
           the diverse tier values "any signal" over "no signal".

        Args:
            program: Program dict.
            fallback_prefix: Optional string used only for the diverse
                tier; defaults to ``None`` (no fallback names rendered).

        Returns:
            Comma-separated feature string. May be empty.

        Called by:
            * :meth:`_format_evolution_history` (top + diverse tiers).
        """
        if isinstance(program, dict):
            existing = program.get("key_features", [])
        else:
            existing = []
        if existing:
            return ", ".join(existing)

        metrics = program.get("metrics", {}) if isinstance(program, dict) else {}
        features: List[str] = []
        correctness = metrics.get("correctness")
        error = metrics.get("error")
        # Strict equality with 1.0 — partial correctness (e.g. 0.95)
        # doesn't qualify; the LLM should know exactness matters here.
        if correctness == 1.0:
            features.append("CORRECT")
        elif error:
            features.append(f"INCORRECT ({error})")

        # Diverse-tier fallback: surface the first two metric NAMES with
        # the supplied prefix. This is intentionally minimal — the
        # actual values are in metrics_block, so this just hints at
        # which dimensions are relevant.
        if not features and fallback_prefix:
            features = [
                fallback_prefix + f" {name}"
                for name in list(metrics.keys())[:2]
            ]

        return ", ".join(features)

    def _format_inspirations_section(
        self,
        inspirations: List[Dict[str, Any]],
        language: str,
        feature_dimensions: Optional[List[str]] = None,
        comparison_pool: Optional[Sequence[Dict[str, Any]]] = None,
        parent_metrics: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Render the ``## Diverse Approaches`` block.

        This is the prompt's *novelty injection* mechanism. Each
        inspiration is rendered with three labels distinct from the
        top-program rendering:

        * ``program_type`` — strategy classification (Pareto-front /
          dominated / diverse / migrant / random / archive sample).
        * ``unique_features`` — heuristic distinguishing traits, with
          cross-cell descriptor leading when applicable.
        * Full code in a fenced block so the LLM can copy structural
          ideas.

        The cross-cell descriptor (``vec: low→high``) is the strongest
        novelty signal: it tells the LLM "this program is in a
        structurally different region than your parent". When the
        descriptor is non-empty it leads the ``unique_features`` line
        — see :meth:`_extract_unique_features`.

        Args:
            inspirations: Inspiration list (already trimmed).
            language: Code-fence tag.
            feature_dimensions: Run's feature dim names.
            comparison_pool: Optional pre-built pool for metric blocks
                and Pareto labels (defaults to inspirations alone).
            parent_metrics: Used to compute cross-cell descriptors.

        Returns:
            Filled ``inspirations_section.txt`` template, or ``""``
            when ``inspirations`` is empty.

        Called by:
            * :meth:`_format_evolution_history`.

        Calls:
            * :meth:`_build_comparison_pool` (when no pool was passed).
            * :meth:`_determine_program_type`,
              :meth:`_extract_unique_features`.
            * :func:`_format_metrics_block`,
              :func:`_cross_cell_descriptor`.
        """
        if not inspirations:
            return ""

        inspirations_section_template = self.template_manager.get_template("inspirations_section")
        inspiration_program_template = self.template_manager.get_template("inspiration_program")

        # If the caller didn't pre-build a pool, build one from
        # inspirations alone — Pareto labels will only reflect the
        # inspiration cohort, but that's still useful relative info.
        if comparison_pool is None:
            comparison_pool = self._build_comparison_pool([], inspirations)

        inspiration_programs_str = ""
        for i, program in enumerate(inspirations):
            program_code = program.get("code", "")
            program_metrics = program.get("metrics", {}) if isinstance(program, dict) else {}
            metrics_block = _format_metrics_block(program_metrics, comparison_pool)
            program_type = self._determine_program_type(
                program, feature_dimensions or [], comparison_pool=comparison_pool
            )
            unique_features = self._extract_unique_features(
                program,
                cross_cell=_cross_cell_descriptor(
                    parent_metrics, program_metrics, feature_dimensions or []
                ),
            )

            inspiration_programs_str += (
                inspiration_program_template.format(
                    program_number=i + 1,
                    metrics_block=metrics_block,
                    program_type=program_type,
                    language=language,
                    program_snippet=program_code,
                    unique_features=unique_features,
                ) + "\n\n"
            )

        return inspirations_section_template.format(
            inspiration_programs=inspiration_programs_str.strip()
        )

    def _determine_program_type(
        self,
        program: Dict[str, Any],
        feature_dimensions: Optional[List[str]] = None,
        comparison_pool: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> str:
        """Label the program for the LLM. Metadata flags win over Pareto status.

        Without a comparison pool the label collapses to ``Archive sample``;
        with one, returns ``Pareto-front member`` or ``Dominated archive
        member`` based on the standard Pareto-MOQD comparison.

        Resolution order (first match wins):

        1. ``metadata.diverse``  → "Diverse approach"
        2. ``metadata.migrant``  → "Migrated from another island"
        3. ``metadata.random``   → "Random exploration"
        4. Pareto-front in pool  → "Pareto-front member"
        5. Pareto-dominated      → "Dominated archive member"
        6. Default               → "Archive sample"

        The metadata flags are set by the caller (database / island
        manager) when a program was selected for a specific reason —
        e.g. a migrant program crossed island boundaries, a diverse
        pick was selected for novelty. Surfacing these labels lets the
        LLM weight inspirations differently in its mental model.

        Args:
            program: Program dict.
            feature_dimensions: Currently unused, accepted for API
                stability with sibling renderers.
            comparison_pool: Optional metrics pool for Pareto check.

        Returns:
            Friendly label string from ``fragments.json``.

        Called by:
            * :meth:`_format_inspirations_section`.
            * :meth:`_extract_unique_features` as the fallback label.

        Calls:
            * :func:`_pareto_status`.
            * :meth:`TemplateManager.get_fragment`.
        """
        metadata = program.get("metadata", {}) if isinstance(program, dict) else {}

        # Metadata flags take precedence — they describe the *reason* the
        # program was selected, which is more informative than its
        # Pareto-front status.
        if metadata.get("diverse", False):
            return self.template_manager.get_fragment("inspiration_type_diverse")
        if metadata.get("migrant", False):
            return self.template_manager.get_fragment("inspiration_type_migrant")
        if metadata.get("random", False):
            return self.template_manager.get_fragment("inspiration_type_random")

        # Fall through to Pareto status when no selection-reason flag is set.
        program_metrics = program.get("metrics", {}) if isinstance(program, dict) else {}
        if comparison_pool:
            status = _pareto_status(program_metrics, comparison_pool)
            if status == "non-dominated":
                return self.template_manager.get_fragment("inspiration_type_pareto_front")
            if status == "dominated":
                return self.template_manager.get_fragment("inspiration_type_pareto_dominated")
        return self.template_manager.get_fragment("inspiration_type_archive_sample")

    def _extract_unique_features(
        self,
        program: Dict[str, Any],
        cross_cell: Optional[str] = None,
    ) -> str:
        """Build the ``Distinctive: ...`` line for one inspiration.

        Aggregates several heuristic feature signals, in priority order:

        1. **Cross-cell descriptor** (leads) — strongest novelty signal,
           rendered first so the LLM reads it first.
        2. **Changes summary** — ``metadata.changes`` (when shorter than
           ``include_changes_under_chars``); long change descriptions
           are skipped to avoid bloating the line.
        3. **Normalised metric annotations** — for any metric NOT in
           the skip-prefix list (``raw_``, ``execution_time``,
           ``robust_execution_time``, ``operation_counts``) and with a
           value in [0, 1]:

             * ``≥ 0.9`` → ``Excellent <metric> (<value>)``
             * ``≤ 0.3`` → ``Different trade-off on <metric>``
             * otherwise → silent.

           The 0.9 / 0.3 thresholds are calibrated for normalised 0-1
           signals (vectorization_ratio, rotation_share, correctness);
           skipping ``raw_*`` and unbounded metrics avoids nonsense like
           "Excellent raw_mul_depth (5.00)".
        4. **Code-shape annotations** — substring scan for "rotate"
           and "add+mul" plus line-count categorisation (concise vs
           comprehensive) using configurable thresholds.
        5. **Fallback** — if everything was empty, render the
           ``inspiration_no_features_postfix`` fragment substituting
           the program type.

        The final list is truncated to ``config.num_top_programs``
        entries to keep the line a single visual chunk.

        Args:
            program: Program dict (reads ``metadata``, ``metrics``,
                ``code``).
            cross_cell: Optional pre-computed cross-cell descriptor
                from :func:`_cross_cell_descriptor`.

        Returns:
            Comma-separated feature list. Always non-empty.

        Called by:
            * :meth:`_format_inspirations_section`.

        Calls:
            * :meth:`_determine_program_type` (fallback).
            * :meth:`TemplateManager.get_fragment` for fragment lookups.
        """
        features: List[str] = []

        # Cross-cell descriptor leads when present so the LLM reads it first.
        if cross_cell:
            features.append(cross_cell)

        metadata = program.get("metadata", {})
        if "changes" in metadata:
            changes = metadata["changes"]
            # Short changes only — long descriptions would dominate the
            # one-line "Distinctive:" slot. The threshold is configurable
            # via ``include_changes_under_chars``; ``None`` disables.
            if (
                isinstance(changes, str)
                and self.config.include_changes_under_chars
                and len(changes) < self.config.include_changes_under_chars
            ):
                features.append(
                    self.template_manager.get_fragment("inspiration_changes_prefix", changes=changes)
                )

        # Pareto objectives + execution time are surfaced in metrics_block;
        # the 0.9/0.3 thresholds below are calibrated for normalised 0-1
        # signals (vectorization_ratio, rotation_share, correctness, etc.),
        # so skip raw_* and unbounded metrics to avoid nonsense like
        # "Excellent raw_mul_depth (5.00)".
        _SKIP_PREFIXES = ("raw_", "execution_time", "robust_execution_time", "operation_counts")
        metrics = program.get("metrics", {})
        for metric_name, value in metrics.items():
            # Skip exact matches AND prefix matches — handles both
            # "execution_time" and "execution_time_ms" without hard-coding.
            if any(metric_name == s or metric_name.startswith(s) for s in _SKIP_PREFIXES):
                continue
            if isinstance(value, (int, float)):
                if value >= 0.9:
                    # "Excellent <metric> (X.XX)" — value is shown so
                    # the LLM can rank between multiple high-scoring
                    # metrics.
                    features.append(
                        self.template_manager.get_fragment(
                            "inspiration_metrics_excellent", metric_name=metric_name, value=value
                        )
                    )
                elif value <= 0.3:
                    # "Different trade-off" — the value itself isn't
                    # included because the framing is *qualitative*
                    # ("this program approaches the problem
                    # differently"), not numeric.
                    features.append(
                        self.template_manager.get_fragment(
                            "inspiration_metrics_alternative", metric_name=metric_name
                        )
                    )

        # Lightweight code-shape heuristics. Substring scans on the
        # lower-cased code are cheap and surface op-mix info even when
        # operation_counts isn't populated.
        code = program.get("code", "")
        if code:
            code_lower = code.lower()
            if "rotate" in code_lower:
                features.append("Uses rotation operations")
            if "add" in code_lower and "mul" in code_lower:
                features.append("Mixed arithmetic operations")
            # Line-count buckets: configurable via
            # ``concise_implementation_max_lines`` /
            # ``comprehensive_implementation_min_lines``.
            if (
                self.config.concise_implementation_max_lines
                and len(code.split("\n")) <= self.config.concise_implementation_max_lines
            ):
                features.append(self.template_manager.get_fragment("inspiration_code_with_concise_line"))
            elif (
                self.config.comprehensive_implementation_min_lines
                and len(code.split("\n")) >= self.config.comprehensive_implementation_min_lines
            ):
                features.append(self.template_manager.get_fragment("inspiration_code_with_comprehensive_line"))

        # Fallback: the LLM should always see *something* on this line,
        # so synthesise a generic phrase from the program type.
        if not features:
            program_type = self._determine_program_type(program)
            features.append(
                self.template_manager.get_fragment(
                    "inspiration_no_features_postfix", program_type=program_type
                )
            )

        # Cap at num_top_programs to keep the line readable. This reuses
        # the top-tier slot count as a *display budget* — feature
        # density should be proportional to how much of the prompt is
        # already showing programs.
        feature_limit = self.config.num_top_programs
        return ", ".join(features[:feature_limit])

    def build_break_basin_prompt(
        self,
        donor_code: str,
        donor_metrics: Dict[str, float],
        diagnosis: Dict[str, Any],
        stagnation_threshold: int,
        language: str = "veclang",
    ) -> Dict[str, str]:
        """Build a break-basin mutation prompt (Phase 2).

        The break-basin prompt deliberately HIDES the parent expression to
        attack the cognitive anchoring that keeps the LLM producing cousins of
        the current basin. Instead, it shows:

        - A metrics-only ``diagnosis`` produced by the stagnation diagnosis
          engine (``diagnosis`` dict keys: ``diagnosis``, ``target_op_shift``,
          ``forbidden_patterns``, ``suggested_structure``).
        - A ``donor_code`` program taken from a structurally distant region of
          the archive (NOT the parent). It serves as a shape hint, not a
          template to copy.

        The system message is the standard one (so tool-calling and format
        conventions carry over); only the user message is break-basin specific.

        Diagnosis dict keys (all optional with sensible fall-throughs):

        * ``diagnosis``         — free-form prose summary of the stuck basin.
        * ``target_op_shift``   — ``{op_name: signed_int}`` op-count delta
          to aim for, rendered as ``- op: +N`` lines.
        * ``forbidden_patterns`` — list of patterns the LLM must avoid;
          rendered as a bullet list.
        * ``suggested_structure`` — open-ended structural recommendation.

        Args:
            donor_code: Source code of a structurally distant donor
                program (NOT the parent).
            donor_metrics: Donor's metrics dict.
            diagnosis: Diagnosis dict (see above). May be ``None`` —
                each missing key falls back to a placeholder.
            stagnation_threshold: Number of iterations that triggered
                this break-basin call (interpolated into the prompt).
            language: Code-fence tag.

        Returns:
            ``{"system": ..., "user": ...}`` — system is the standard
            mutation system message; user is the break-basin template.

        Called by:
            * :class:`fhe_evolve.process_parallel.ParallelController` when
              the stagnation detector triggers (line 460).
            * Tests in ``tests/test_stagnation_diagnosis.py`` and
              ``tests/_audit_e2e.py``.

        Calls:
            * :meth:`_format_metrics`.
            * :meth:`TemplateManager.get_template`.
        """
        # System message (same as regular mutation; keeps eval/tool conventions)
        # Identical resolution path to ``build_prompt`` so tool-calling
        # / output-format conventions carry over.
        if self.system_template_override:
            system_message = self.template_manager.get_template(self.system_template_override)
        else:
            system_message = self.config.system_message
            if system_message in self.template_manager.templates:
                system_message = self.template_manager.get_template(system_message)

        # Defensive default — accept None or {} for the diagnosis arg.
        diagnosis = diagnosis or {}
        diagnosis_text = (diagnosis.get("diagnosis") or "").strip()
        # Fallback when the diagnosis engine produced nothing — explicit
        # text rather than a blank slot, because the LLM needs to know
        # *why* the parent is hidden.
        if not diagnosis_text:
            diagnosis_text = (
                "(No structural diagnosis available — treat the donor as a "
                "hint toward a genuinely different op-count signature.)"
            )

        # Render target_op_shift as bullet list with explicit signed ints.
        # ``{:+d}`` always shows the sign (+3 / -2) so direction is obvious.
        op_shift = diagnosis.get("target_op_shift") or {}
        if op_shift:
            shift_lines = [
                f"- {op}: {delta:+d}" for op, delta in op_shift.items()
            ]
            target_op_shift_text = "\n".join(shift_lines)
        else:
            target_op_shift_text = "- (no specific op-count shift prescribed)"

        # Forbidden patterns: bullet list of strings to avoid. These are
        # the *anti-templates* — rewrites that look superficially
        # different but stay in the same basin.
        forbidden = diagnosis.get("forbidden_patterns") or []
        if forbidden:
            forbidden_text = "\n".join(f"- {p}" for p in forbidden)
        else:
            forbidden_text = "- (no forbidden patterns specified)"

        # Suggested structure: free-form prose, with a generic fallback
        # encouraging open-ended exploration.
        suggested_structure = (diagnosis.get("suggested_structure") or "").strip()
        if not suggested_structure:
            suggested_structure = (
                "(Open — aim for a structurally different class than the current basin.)"
            )

        # Donor metrics use the same bullet-list format as the parent's
        # detailed metrics in the regular prompt.
        donor_metrics_str = self._format_metrics(donor_metrics or {})

        template = self.template_manager.get_template("break_basin_user")
        user_message = template.format(
            language=language,
            stagnation_threshold=stagnation_threshold,
            diagnosis_text=diagnosis_text,
            target_op_shift=target_op_shift_text,
            forbidden_patterns=forbidden_text,
            suggested_structure=suggested_structure,
            donor_program=donor_code,
            donor_metrics=donor_metrics_str,
        )

        return {"system": system_message, "user": user_message}

    def build_retry_prompt(
        self,
        original_prompt: Dict[str, str],
        error_message: str,
        failed_code: str,
        language: str = "veclang",
    ) -> Dict[str, str]:
        """Build a retry prompt with error feedback (ShinkaEvolve Idea 3 / Reflexion).

        Used when the LLM's output fails parse or type-check on the
        evaluator side. The retry preserves the original system message
        and ENTIRE original user message, then appends a corrective
        suffix containing:

        * The error message in a plain code fence,
        * The failed code in a ``{language}`` code fence,
        * An explicit "fix the error" instruction.

        This is preferable to a fresh prompt because it preserves all the
        sampling context the original render put together — the LLM
        retries with full information, not a stripped-down corrective.
        Reflexion-style: surface the failure, demand a fix.

        Args:
            original_prompt: The original ``{"system", "user"}`` dict
                that produced the failed output.
            error_message: Parser / type-checker / evaluator error text.
            failed_code: The LLM's broken output.
            language: Code-fence tag.

        Returns:
            ``{"system": <original>, "user": <original_user + correction>}``.

        Called by:
            * :class:`fhe_evolve.process_parallel` retry path (line 691).
        """
        # Append-only: keep the original user message intact so the LLM
        # has full context, then add the corrective block as a clearly-
        # delimited suffix (note the ``---`` divider).
        retry_user = (
            f"{original_prompt['user']}\n\n"
            f"---\n"
            f"## CORRECTION NEEDED\n"
            f"Your previous attempt failed with this error:\n"
            f"```\n{error_message}\n```\n\n"
            f"Your previous (broken) output was:\n"
            f"```{language}\n{failed_code}\n```\n\n"
            f"Fix the error and output a corrected {language} expression.\n"
            f"Pay close attention to the error message above.\n"
        )

        return {"system": original_prompt["system"], "user": retry_user}

    def _apply_template_variations(self, template: str) -> str:
        """Substitute random variants for any ``{key}`` placeholders that
        match an entry in ``config.template_variations``.

        Mechanism for prompt diversity: the controller defines a dict
        like ``{"intro": ["Look closely", "Consider carefully", ...]}``
        and any template containing ``{intro}`` gets a random pick on
        each render. Reduces the chance the LLM over-anchors on exact
        prompt phrasing across many iterations.

        IMPORTANT: this does ``.replace`` BEFORE the main ``str.format``
        call in :meth:`build_prompt`, so the variation slots aren't
        confused with data placeholders — they're substituted out of
        the template string entirely before formatting begins.

        Args:
            template: Raw template string (post-load, pre-format).

        Returns:
            Template with each known variation key replaced by a random
            choice from its list. Templates without matching keys pass
            through unchanged.

        Called by:
            * :meth:`build_prompt`.

        Calls:
            * :func:`random.choice`.
        """
        result = template
        for key, variations in self.config.template_variations.items():
            if variations and f"{{{key}}}" in result:
                chosen_variation = random.choice(variations)
                result = result.replace(f"{{{key}}}", chosen_variation)
        return result

    def _render_artifacts(self, artifacts: Dict[str, Union[str, bytes]]) -> str:
        """Render the optional ``# Artifacts`` section.

        Each artifact entry becomes ``### <name>`` followed by a fenced
        code block of its content. Bytes are UTF-8-decoded; both string
        and byte content optionally pass through the security filter.
        Per-artifact content is truncated to
        ``config.max_artifact_bytes`` chars with a visible truncation
        marker so massive stdout dumps don't blow out the prompt.

        Args:
            artifacts: ``{name: str|bytes}`` artifact dict (typically
                stdout / stderr / trace from the parent's last execution).

        Returns:
            Section starting with ``## <artifact_title fragment>`` or
            ``""`` when no sections rendered.

        Called by:
            * :meth:`build_prompt`.

        Calls:
            * :meth:`_safe_decode_artifact`,
              :meth:`TemplateManager.get_fragment`.
        """
        if not artifacts:
            return ""
        sections = []
        for key, value in artifacts.items():
            content = self._safe_decode_artifact(value)
            # Per-artifact truncation — applies AFTER decoding so the
            # byte-vs-char distinction doesn't matter.
            if len(content) > self.config.max_artifact_bytes:
                content = content[:self.config.max_artifact_bytes] + "\n... (truncated)"
            sections.append(f"### {key}\n```\n{content}\n```")
        if sections:
            return "## " + self.template_manager.get_fragment("artifact_title") + "\n\n" + "\n\n".join(sections)
        return ""

    def _safe_decode_artifact(self, value: Union[str, bytes]) -> str:
        """Decode an artifact value to a str, optionally scrubbing it.

        Handles three input shapes:

        * ``str``  — returned as-is (with optional security filter).
        * ``bytes`` — UTF-8 decoded with ``errors="replace"`` (so
          binary garbage becomes U+FFFD rather than raising); on
          decode failure (extremely rare given errors="replace") falls
          back to ``"<binary data: N bytes>"``.
        * Anything else — ``str(value)`` to coerce.

        Args:
            value: Raw artifact content.

        Returns:
            Decoded text, possibly filtered.

        Called by:
            * :meth:`_render_artifacts`.

        Calls:
            * :meth:`_apply_security_filter` when configured on.
        """
        if isinstance(value, str):
            if self.config.artifact_security_filter:
                return self._apply_security_filter(value)
            return value
        elif isinstance(value, bytes):
            try:
                # ``errors="replace"`` ensures non-UTF-8 bytes don't
                # raise — they become U+FFFD characters.
                decoded = value.decode("utf-8", errors="replace")
                if self.config.artifact_security_filter:
                    return self._apply_security_filter(decoded)
                return decoded
            except Exception:
                # Defence in depth: even with errors="replace" some
                # exotic encodings can fail; fall back to a marker.
                return f"<binary data: {len(value)} bytes>"
        return str(value)

    def _apply_security_filter(self, text: str) -> str:
        """Strip ANSI escape sequences and redact common secret patterns.

        ANSI escapes get scrubbed because raw terminal control codes can
        confuse the LLM and cause it to mimic them in output. Secret
        patterns are redacted because artifacts come from real builds
        and might contain credentials accidentally printed to stdout.

        Patterns (all case-insensitive):

        * Long alphanumeric runs (32+ chars) → ``<REDACTED_TOKEN>`` —
          conservative catch-all for opaque tokens.
        * ``sk-...`` (OpenAI-style API keys) → ``<REDACTED_API_KEY>``.
        * ``password[=:]<value>`` → ``password=<REDACTED>``.
        * ``token[=:]<value>`` → ``token=<REDACTED>``.

        The first pattern (32+ char alphanumeric run) is intentionally
        broad and may produce false positives on long hashes; that's
        accepted because a false-positive redaction is harmless but a
        leaked credential is not.

        Args:
            text: Decoded artifact text.

        Returns:
            Filtered text, safe to include in the prompt.

        Called by:
            * :meth:`_safe_decode_artifact`.

        Calls:
            * :func:`re.sub` for each pattern.
        """
        # Late import: ``re`` is stdlib but only needed when the
        # security filter is on, so keep it scoped to this method.
        import re
        ansi_escape = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
        filtered = ansi_escape.sub("", text)
        # Patterns ordered roughly by likelihood; replacement order
        # doesn't matter because each pattern is non-overlapping in
        # practice.
        secret_patterns = [
            (r"[A-Za-z0-9]{32,}", "<REDACTED_TOKEN>"),
            (r"sk-[A-Za-z0-9]{48}", "<REDACTED_API_KEY>"),
            (r"password[=:]\s*[^\s]+", "password=<REDACTED>"),
            (r"token[=:]\s*[^\s]+", "token=<REDACTED>"),
        ]
        for pattern, replacement in secret_patterns:
            filtered = re.sub(pattern, replacement, filtered, flags=re.IGNORECASE)
        return filtered
