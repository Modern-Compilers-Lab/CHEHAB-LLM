"""LLM-based stagnation diagnosis for FHE-Evolve (Phase 2).

Purpose
-------
This module is the *stagnation-aware* steering layer. When an island
has gone ``stagnation_threshold`` iterations (default 30) without a
strict MOQD improvement, the evolution loop fires a single
metrics-only diagnosis call against an LLM. The LLM sees only
aggregate statistics:

  * Best-metric snapshot of the island's top program.
  * Op-count distribution (mean + stdev per op) across the top-K
    archive members — low stdev is a "basin signature".
  * The trajectory of recent (parent_ops, child_ops, MOQD-delta)
    triples — what the search has been *trying* lately.
  * The best-score trajectory — how flat is the curve?

No full program code is shown: the point is to break the LLM's
anchoring to the current basin, not to re-prime it with more exemplars
of the stuck lineage.

The response is parsed into a ``StagnationDiagnosis`` with four fields:
- ``diagnosis``:            one or two sentences describing what's stuck.
- ``target_op_shift``:      ``Dict[op_name, int_delta]`` — desired change in
                            operation counts (e.g. ``{"+": -200, "VecAdd": +5}``).
- ``forbidden_patterns``:   list of textual patterns the LLM should avoid.
- ``suggested_structure``:  one-line restructuring hint.

All four fields are optional; a fully-empty response is returned as an
all-empty ``StagnationDiagnosis`` rather than ``None`` so the caller can still
open the break-basin window (it will just lack diagnosis-driven hints).

When invoked
------------
``StagnationDiagnosisEngine`` is constructed once by
``ProcessParallelController`` (line 842 of ``process_parallel.py``) when
``config.adaptive.stagnation_diagnosis_enabled`` is True. The controller's
post-iteration block calls ``AdaptiveController.should_trigger_stagnation_diagnosis``
on the iteration's island; if true, it builds the metrics inputs and
invokes ``diagnose_sync`` (line 1894). The returned diagnosis is fed
into ``AdaptiveController.begin_break_basin`` (line 1910), opening
the break-basin mutation window for ``break_basin_window`` iterations.

Design principles (mirror ``reflection.py``):
- Strict context budget — metrics only, no code, capped at a few thousand tokens.
- Async-first with a ``reflect_sync`` wrapper for the process-pool controller.
- Lenient parser that degrades gracefully when the LLM ignores the schema.
- Never crashes the evolution loop — failures return ``None`` and the caller
  falls back to standard mutation for one more window.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)


@dataclass
class StagnationDiagnosisConfig:
    """Configuration for the stagnation diagnosis engine.

    Attributes:
        enabled: Master switch. When False, ``diagnose_async`` returns
            ``None`` immediately and the engine never calls the LLM.
            Mirrored from ``adaptive_config.stagnation_diagnosis_enabled``
            in the controller's wiring code.
        timeout: Hard wall-clock cap on a single diagnosis call.
            On timeout we return ``None`` and the caller skips opening
            the break-basin window for this trigger.
        max_tokens: Output token cap. 600 is enough for the four-line
            schema plus a sentence per field.
        top_archive_window: Number of top archive programs whose
            ``operation_counts`` get aggregated into the mean/stdev
            distribution shown to the LLM.
        mutation_window: Number of recent mutation triples to show.
            More triples => more context but also more tokens; 20 is a
            good balance.
        trajectory_window: Number of best-score points (most-recent
            window) to include in the prompt.
    """

    enabled: bool = False
    timeout: float = 30.0
    max_tokens: int = 600
    # Number of top archive programs to summarise by op-count.
    top_archive_window: int = 20
    # Number of recent mutation triples (parent_ops, child_ops, delta) to show.
    mutation_window: int = 20
    # Best-score trajectory points to include.
    trajectory_window: int = 30


@dataclass
class StagnationDiagnosis:
    """Structured result of a diagnosis call.

    Stored on the per-island ``IslandState.active_diagnosis`` (as a dict
    via ``to_dict``) for the duration of the break-basin window. Read by
    prompt-assembly code to inject diagnosis-driven hints.

    Attributes:
        diagnosis: One or two sentences describing what structural class
            the archive is stuck in. Free-form prose. Empty if the LLM
            omitted the field.
        target_op_shift: Desired changes in op counts, expressed as
            integer deltas. Positive => add more, negative => remove.
            Example: ``{"+": -200, "VecAdd": +5}``.
        forbidden_patterns: Short textual descriptions of patterns the
            LLM should avoid (e.g. "long + chains", "redundant rotations").
        suggested_structure: One-line restructuring hint describing what
            the child should look like (e.g. "a single VecAddRot
            reduction over a vectorised constant-multiplied input").
        raw_response: Full unmodified LLM output, for debugging.
    """

    diagnosis: str = ""
    target_op_shift: Dict[str, int] = field(default_factory=dict)
    forbidden_patterns: List[str] = field(default_factory=list)
    suggested_structure: str = ""
    raw_response: str = ""

    def is_empty(self) -> bool:
        """Report whether *all* semantic fields are empty.

        Returns:
            ``True`` if every field that drives downstream behaviour is
            unset. Used by tests and by callers that want to differentiate
            "LLM said nothing useful" from "LLM call failed".

        Called by:
            Tests in ``tests/test_stagnation_diagnosis.py`` and
            ``tests/_audit_e2e.py``.
        Calls:
            None.
        """
        return not (
            self.diagnosis
            or self.target_op_shift
            or self.forbidden_patterns
            or self.suggested_structure
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the parsed fields as a plain dict.

        Returns:
            Dict mirror of the dataclass without ``raw_response``.
            ``target_op_shift`` and ``forbidden_patterns`` are copied
            (not aliased) so downstream mutation cannot corrupt this
            instance.

        Called by:
            ``ProcessParallelController._fire_stagnation_diagnosis`` at
            line 1910 of ``process_parallel.py`` (passes the dict to
            ``AdaptiveController.begin_break_basin``).
        Calls:
            None.
        """
        return {
            "diagnosis": self.diagnosis,
            "target_op_shift": dict(self.target_op_shift),
            "forbidden_patterns": list(self.forbidden_patterns),
            "suggested_structure": self.suggested_structure,
        }


# LLM SYSTEM PROMPT for the stagnation diagnosis call.
#
# Structure:
#   1. Role: "FHE optimisation analyst diagnosing a stuck evolutionary
#      search". The "stuck" framing is critical — we want the LLM to
#      propose escape directions, not refinements.
#   2. Cost-model primer: ops + weights (VecMul=200, rotation=150,
#      mul-by-const=15, add=1) and the depth-vs-noise relation.
#   3. Constraint statement: "ONLY aggregate metrics, no full code".
#      Helps the model resist the urge to suggest token-level edits.
#   4. Output schema: four labelled lines (DIAGNOSIS:, TARGET_OP_SHIFT:,
#      FORBIDDEN_PATTERNS:, SUGGESTED_STRUCTURE:). Parsed by
#      ``_parse_diagnosis_response``.
#   5. Tone guidance: structural class, not specific token sequences.
#
# Expected response format (one line per field):
#   DIAGNOSIS: ...
#   TARGET_OP_SHIFT: op:delta, op:delta, ...
#   FORBIDDEN_PATTERNS: pattern, pattern, ...
#   SUGGESTED_STRUCTURE: ...
#
# The parser is tolerant — labels may appear out-of-order, prefixed
# with extra prose, or use ``=`` instead of ``:`` inside TARGET_OP_SHIFT
# items.
_SYSTEM_PROMPT = """\
You are an FHE optimisation analyst diagnosing a *stuck* evolutionary search on \
VecLang expressions. The search has produced no fitness improvement for many \
iterations despite exploring the neighbourhood of the current best. Your job is \
to tell the search how to ESCAPE the current basin, not how to refine within it.

VecLang operations and cost model:
- Ciphertext-ciphertext multiplication (VecMul, *): cost 200.
- Rotation (VecAddRot, VecMinusRot, VecMulRot, <<): cost 150.
- Multiplication by a constant: cost 15.
- Addition (VecAdd, +): cost 1.
- Lower multiplicative depth ⇒ smaller FHE parameters and less noise.

You will see ONLY aggregate metrics (no full code). Diagnose what structural \
class the archive is stuck in and what a genuinely different class would look \
like.

Respond with EXACTLY these four lines, in this order:

DIAGNOSIS: <one or two sentences on what structural class the archive is stuck in>
TARGET_OP_SHIFT: <comma-separated list of op_name:integer_delta hints, e.g. "+: -200, VecAdd: +5, <<: -10". Use 0 or omit an op if no change is needed.>
FORBIDDEN_PATTERNS: <comma-separated list of short descriptions of patterns to avoid, e.g. "long + chains, redundant rotations">
SUGGESTED_STRUCTURE: <one line describing what the child expression should structurally look like, e.g. "a single VecAddRot reduction over a vectorised constant-multiplied input">

Be concrete and op-level. Aim for the structural class, not specific token sequences.\
"""


def _fmt_ops(ops: Dict[str, int]) -> str:
    """Render an op-count or op-delta dict for the prompt.

    Sorts by absolute magnitude (so the most extreme entries are
    listed first) and caps at 12 ops to keep the prompt compact.

    Args:
        ops: Map of op-name -> integer count or delta. Empty dicts
            render as ``"(none)"``.

    Returns:
        Comma-separated ``"name=value"`` string.

    Called by:
        ``_build_diagnosis_user_prompt``.
    Calls:
        None.
    """
    if not ops:
        return "(none)"
    # Sort by absolute magnitude — both large positive (more of an op)
    # and large negative (much less of an op) deltas are informative.
    items = sorted(ops.items(), key=lambda kv: -abs(kv[1]))
    return ", ".join(f"{k}={v}" for k, v in items[:12])


def _summarise_archive_ops(
    archive_metrics: Sequence[Dict[str, Any]], k: int
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Mean and population stdev of each op count across the top-k archive members.

    Members that did not use an op contribute 0 to the mean / stdev for
    that op (zero-padded), so the stats reflect the full sample size
    rather than only members where the op appeared.

    Args:
        archive_metrics: Iterable of metrics dicts (each with an
            ``operation_counts`` key). Order matters — first ``k`` are
            sampled.
        k: Top-K cutoff.

    Returns:
        ``(means, stdevs)`` — two dicts keyed by op name. Empty if
        ``archive_metrics`` is empty.

    Called by:
        ``_build_diagnosis_user_prompt``.
    Calls:
        None.
    """
    if not archive_metrics:
        return {}, {}
    sample = list(archive_metrics)[:k]
    totals: Dict[str, List[int]] = {}
    for m in sample:
        ops = m.get("operation_counts") or {}
        for op, cnt in ops.items():
            totals.setdefault(op, []).append(int(cnt))
    means: Dict[str, float] = {}
    stdevs: Dict[str, float] = {}
    n = len(sample)
    for op, counts in totals.items():
        # Pad with zeros for archive members that did not use this op.
        # Without padding, stdev would be biased toward 0 because the
        # zero-count members would be silently dropped.
        padded = counts + [0] * (n - len(counts))
        mean = sum(padded) / n
        # Population variance (divide by n, not n-1). The choice doesn't
        # matter much at the prompt level — we just need a magnitude
        # signal for "is this op highly variable across the archive?".
        var = sum((c - mean) ** 2 for c in padded) / n
        means[op] = mean
        stdevs[op] = var ** 0.5
    return means, stdevs


def _build_diagnosis_user_prompt(
    best_metrics: Dict[str, Any],
    archive_metrics: Sequence[Dict[str, Any]],
    recent_mutations: Sequence[Dict[str, Any]],
    score_trajectory: Sequence[float],
    config: StagnationDiagnosisConfig,
) -> str:
    """Assemble the metrics-only diagnosis prompt.

    Layout (markdown-ish):
      * ``## Current best (island)`` — core metrics + per-op counts
        of the best program on this island.
      * ``## Op-count distribution across top N archive members`` —
        mean / stdev for each op (helps the LLM see which ops the
        archive has converged on).
      * ``## Recent mutations`` — last ``mutation_window`` triples,
        each summarised as ``iter=K dMOQD=+x.xx% Dops: ...``. Only
        ops that *changed* between parent and child are listed (keeps
        rows compact).
      * ``## Best-score trajectory (oldest -> newest)`` — list of
        recent best-score values for the LLM to read curvature off.
      * Final reminder of the four-line schema.

    Args:
        best_metrics: Metrics dict for the island's best program.
        archive_metrics: Sequence of metrics dicts for the top archive
            members (already sorted by score upstream).
        recent_mutations: Sequence of dicts with ``iteration``,
            ``parent_ops``, ``child_ops``, ``moqd_delta``.
        score_trajectory: Sequence of floats — recent best-score
            values, oldest first.
        config: Engine configuration controlling window sizes.

    Returns:
        Full user-prompt text.

    Called by:
        ``StagnationDiagnosisEngine.diagnose_async``.
    Calls:
        ``_fmt_ops``, ``_summarise_archive_ops``.
    """
    parts: List[str] = []

    # --- Current best ---
    best_ops = best_metrics.get("operation_counts") or {}
    parts.append("## Current best (island)")
    parts.append(
        f"- mul_depth={best_metrics.get('raw_mul_depth', '?')}"
        f"  weighted_cost={best_metrics.get('raw_weighted_cost', '?')}"
        f"  rotations={best_metrics.get('raw_rotation_count', '?')}"
        f"  total_ops={best_metrics.get('raw_total_ops', '?')}"
    )
    parts.append(f"- operation_counts: {_fmt_ops(best_ops)}")

    # --- Top-K archive op distribution ---
    # Low stdev on an op across the top-K archive members is the
    # canonical "we're stuck in a basin" signature — the search has
    # converged on similar values for that op. The trailing parenthetical
    # below explicitly tells the LLM how to read the stdev column.
    means, stdevs = _summarise_archive_ops(archive_metrics, config.top_archive_window)
    if means:
        parts.append(
            f"\n## Op-count distribution across top {min(len(archive_metrics), config.top_archive_window)} archive members"
        )
        top_ops = sorted(means.items(), key=lambda kv: -kv[1])[:10]
        for op, mean in top_ops:
            parts.append(f"- {op}: mean={mean:.1f} stdev={stdevs.get(op, 0.0):.1f}")
        parts.append(
            "(Low stdev on an op = the archive has converged on a similar count — a signature of basin-convergence.)"
        )

    # --- Recent mutations (parent_ops, child_ops, moqd_delta) ---
    # We dump the *last* mutation_window triples (chronological order
    # preserved) so the LLM can see the trajectory of attempts. Each
    # row shows only the ops that CHANGED — full op counts would
    # bloat the prompt and obscure the signal of *what was tried*.
    if recent_mutations:
        parts.append("\n## Recent mutations (most recent last)")
        window = list(recent_mutations)[-config.mutation_window:]
        for i, m in enumerate(window):
            p_ops = m.get("parent_ops") or {}
            c_ops = m.get("child_ops") or {}
            # ``moqd_delta`` is the relative MOQD-score change produced by
            # this child's insertion. 0.0 = dominated/duplicate insert,
            # >0 = HV gain.
            moqd_delta = m.get("moqd_delta", 0.0)
            # Only show the ops that CHANGED to keep the context compact.
            # Build the diff over the union of parent and child op keys
            # so additions and removals are both surfaced.
            diff_ops = {}
            all_ops = set(p_ops) | set(c_ops)
            for op in all_ops:
                d = (c_ops.get(op, 0) or 0) - (p_ops.get(op, 0) or 0)
                if d != 0:
                    diff_ops[op] = d
            diff_str = _fmt_ops(diff_ops) if diff_ops else "(no op changes)"
            parts.append(
                f"- iter={m.get('iteration', i)} ΔMOQD={moqd_delta * 100:+.2f}% "
                f"Δops: {diff_str}"
            )

    # --- Score trajectory ---
    # Trailing window of best-score values; the LLM can read curvature
    # (flat? slowly decreasing? oscillating?) off this list directly.
    if score_trajectory:
        traj = list(score_trajectory)[-config.trajectory_window:]
        parts.append("\n## Best-score trajectory (oldest -> newest)")
        parts.append(
            "[" + ", ".join(f"{s:.2f}" for s in traj) + "]"
        )

    # Final reminder of the schema. Repeating the labels here (in
    # addition to the system prompt) reduces drift in the model's output.
    parts.append(
        "\nRespond now with the four required lines "
        "(DIAGNOSIS:, TARGET_OP_SHIFT:, FORBIDDEN_PATTERNS:, SUGGESTED_STRUCTURE:)."
    )
    return "\n".join(parts)


# Token for op-shift parsing. Captures (op_name, integer_delta) where
# the separator is ``:`` or ``=``, the integer may have an explicit sign,
# and surrounding whitespace is tolerated. Op names exclude whitespace,
# commas, colons, and equals so they remain unambiguous.
_OP_SHIFT_TOKEN = re.compile(r"\s*([^\s,:=]+)\s*[:=]\s*([+-]?\d+)\s*")


def _parse_target_op_shift(value: str) -> Dict[str, int]:
    """Parse "op1: +1, op2: -10" style strings into ``Dict[str, int]``.

    Lenient: tolerates ``=`` instead of ``:``, surrounding quotes,
    missing leading ``+``, and trailing prose. Non-integer tokens are
    silently skipped.

    Args:
        value: Right-hand side text of a TARGET_OP_SHIFT line.

    Returns:
        Dict mapping op-name to integer delta. Empty dict on
        falsy/empty input.

    Called by:
        ``_parse_diagnosis_response``.
    Calls:
        ``_OP_SHIFT_TOKEN.fullmatch`` / ``.search``, ``int``.
    """
    if not value:
        return {}
    out: Dict[str, int] = {}
    # Strip surrounding braces/quotes/brackets if the LLM wrapped the value.
    cleaned = value.strip().strip("{}[]\"'`")
    for chunk in cleaned.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        m = _OP_SHIFT_TOKEN.fullmatch(chunk)
        if not m:
            # Best-effort: scan for first matching key:value pair inside the chunk.
            # Handles cases like "VecAdd: +5 (more reductions)" where prose
            # follows the integer.
            m = _OP_SHIFT_TOKEN.search(chunk)
        if not m:
            continue
        try:
            out[m.group(1)] = int(m.group(2))
        except ValueError:
            # Defensive — the regex should already guarantee a valid int,
            # but a future regex edit could break this assumption.
            continue
    return out


def _parse_csv_list(value: str) -> List[str]:
    """Parse a comma-separated prose list into a Python list of strings.

    Strips surrounding bracket/quote characters and per-item leading
    or trailing quotes/whitespace. Empty items are dropped.

    Args:
        value: Right-hand side text of a FORBIDDEN_PATTERNS line.

    Returns:
        List of cleaned, non-empty strings.

    Called by:
        ``_parse_diagnosis_response``.
    Calls:
        None.
    """
    if not value:
        return []
    cleaned = value.strip().strip("{}[]\"'`")
    out: List[str] = []
    for chunk in cleaned.split(","):
        item = chunk.strip().strip("\"'`").strip()
        if item:
            out.append(item)
    return out


def _parse_diagnosis_response(response: str) -> StagnationDiagnosis:
    """Parse the four-line LLM response into a ``StagnationDiagnosis``.

    Tolerates:
      * Out-of-order labels.
      * Surrounding prose (lines without a recognised label are
        ignored).
      * Both underscore and space variants of the labels
        (``TARGET_OP_SHIFT`` and ``TARGET OP SHIFT``).
      * Case-insensitive label matching.

    Args:
        response: Raw LLM output.

    Returns:
        Populated ``StagnationDiagnosis``. Missing fields default to
        empty values; ``raw_response`` is always preserved.

    Called by:
        ``StagnationDiagnosisEngine.diagnose_async``.
    Calls:
        ``_parse_target_op_shift``, ``_parse_csv_list``.
    """
    diagnosis_text = ""
    target_ops: Dict[str, int] = {}
    forbidden: List[str] = []
    suggested = ""

    # Walk all lines — do NOT assume strict 4-line layout. Accept the schema
    # label appearing anywhere in the response.
    for line in response.splitlines():
        stripped = line.strip()
        upper = stripped.upper()
        if upper.startswith("DIAGNOSIS:"):
            diagnosis_text = stripped[len("DIAGNOSIS:"):].strip()
        elif upper.startswith("TARGET_OP_SHIFT:") or upper.startswith("TARGET OP SHIFT:"):
            # str.partition(":") gives us the right-hand side regardless of
            # whether the label uses an underscore or a space — robust
            # without needing two separate prefix slices.
            _, _, rhs = stripped.partition(":")
            target_ops = _parse_target_op_shift(rhs)
        elif upper.startswith("FORBIDDEN_PATTERNS:") or upper.startswith("FORBIDDEN PATTERNS:"):
            _, _, rhs = stripped.partition(":")
            forbidden = _parse_csv_list(rhs)
        elif upper.startswith("SUGGESTED_STRUCTURE:") or upper.startswith("SUGGESTED STRUCTURE:"):
            _, _, rhs = stripped.partition(":")
            suggested = rhs.strip()

    return StagnationDiagnosis(
        diagnosis=diagnosis_text,
        target_op_shift=target_ops,
        forbidden_patterns=forbidden,
        suggested_structure=suggested,
        raw_response=response,
    )


class StagnationDiagnosisEngine:
    """Issues LLM diagnosis calls on behalf of the main evolution loop.

    Role:
        The Phase-2 sibling of ``ReflectionEngine``. Where reflection
        runs *on success*, this engine runs *on failure to make
        progress*. Single-instance per controller.

    Lifecycle:
        Constructed once at controller startup (line 842 of
        ``process_parallel.py``) when stagnation diagnosis is enabled.
        Lives for the entire run. Stateless beyond ``self.llm`` and
        ``self.config`` — no rate-limit counters here because triggers
        are already gated by per-island stagnation thresholds and
        cooldowns inside ``AdaptiveController``.

    Key state:
        llm: ``LLMEnsemble`` instance (conventionally
            ``evaluator_models`` — cheap model, low temperature, same
            as ``ReflectionEngine``).
        config: Static config (enabled flag, timeout, window sizes,
            max tokens).

    Invocation:
        Async-first design with a ``diagnose_sync`` wrapper for the
        process-pool controller, which runs inside an asyncio-driven
        result loop but needs a blocking call at the trigger point.
    """

    def __init__(self, llm_ensemble, config: StagnationDiagnosisConfig):
        """Initialise with an LLM ensemble and config.

        Args:
            llm_ensemble: ``LLMEnsemble`` instance.
            config: Static engine configuration.

        Called by:
            ``ProcessParallelController.__init__`` at line 842 of
            ``process_parallel.py``.
        Calls:
            None.
        """
        self.llm = llm_ensemble
        self.config = config

    async def diagnose_async(
        self,
        best_metrics: Dict[str, Any],
        archive_metrics: Sequence[Dict[str, Any]],
        recent_mutations: Sequence[Dict[str, Any]],
        score_trajectory: Sequence[float],
    ) -> Optional[StagnationDiagnosis]:
        """Fire one diagnosis call.

        Issues exactly one chat completion against ``self.llm`` with
        the system prompt fixed and a per-call user prompt assembled
        from the four metrics inputs. Hard timeout via
        ``asyncio.wait_for``.

        Returns ``None`` on timeout / API error. A parsed-but-empty
        ``StagnationDiagnosis`` is still returned as a real object
        (not ``None``) so the caller can distinguish "LLM replied, but
        gave no usable structure" from "LLM call failed, skip this
        trigger". The caller (``ProcessParallelController``) opens the
        break-basin window even on the empty case.

        Args:
            best_metrics: Metrics dict for the island's best program.
            archive_metrics: Sequence of metrics dicts for the top
                archive members (sorted by score, best first).
            recent_mutations: Sequence of dicts with keys ``iteration``,
                ``parent_ops``, ``child_ops``, ``moqd_delta``.
            score_trajectory: Recent best-score values, oldest first.

        Returns:
            ``StagnationDiagnosis`` (possibly empty) on success, or
            ``None`` on timeout / disabled / API error.

        Raises:
            Nothing — all exceptions caught and logged.

        Called by:
            ``diagnose_sync`` (this module).
        Calls:
            ``_build_diagnosis_user_prompt``,
            ``self.llm.generate_with_context``,
            ``_parse_diagnosis_response``.
        """
        # Master switch — return early before building a prompt or
        # touching the LLM.
        if not self.config.enabled:
            return None

        user_prompt = _build_diagnosis_user_prompt(
            best_metrics=best_metrics,
            archive_metrics=archive_metrics,
            recent_mutations=recent_mutations,
            score_trajectory=score_trajectory,
            config=self.config,
        )

        try:
            # Wrap the LLM call in asyncio.wait_for to enforce the
            # configured timeout. Same pattern as ReflectionEngine.
            response = await asyncio.wait_for(
                self.llm.generate_with_context(
                    system_message=_SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": user_prompt}],
                    temperature=0.2,
                    max_tokens=self.config.max_tokens,
                ),
                timeout=self.config.timeout,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "Stagnation diagnosis timed out after %.1fs", self.config.timeout
            )
            return None
        except Exception as exc:
            # Catch-all so a flaky API can never crash the controller.
            logger.warning("Stagnation diagnosis failed: %s", exc)
            return None

        if not response or not response.strip():
            # Distinguishes "empty reply" from "no reply" — we still
            # return a (technically-empty) Diagnosis so the caller
            # opens a break-basin window (without diagnosis-driven hints).
            logger.debug("Stagnation diagnosis returned empty response")
            return StagnationDiagnosis(raw_response="")

        diagnosis = _parse_diagnosis_response(response)
        logger.info(
            "Stagnation diagnosis | diagnosis=%s target_op_shift=%s forbidden=%d structure=%s",
            diagnosis.diagnosis[:120],
            diagnosis.target_op_shift,
            len(diagnosis.forbidden_patterns),
            diagnosis.suggested_structure[:120],
        )
        return diagnosis

    def diagnose_sync(
        self,
        best_metrics: Dict[str, Any],
        archive_metrics: Sequence[Dict[str, Any]],
        recent_mutations: Sequence[Dict[str, Any]],
        score_trajectory: Sequence[float],
    ) -> Optional[StagnationDiagnosis]:
        """Synchronous wrapper for ``diagnose_async``.

        Safe to call from inside or outside an event loop — see
        ``ReflectionEngine.reflect_sync`` for the same pattern: when a
        loop is running we spawn a worker thread (re-entering the loop
        with another ``asyncio.run`` would deadlock), otherwise we use
        ``asyncio.run`` directly.

        Args:
            best_metrics: Metrics dict for the island's best program.
            archive_metrics: Sequence of metrics dicts for the top
                archive members.
            recent_mutations: Sequence of recent (parent_ops, child_ops,
                moqd_delta) triples.
            score_trajectory: Recent best-score values.

        Returns:
            ``StagnationDiagnosis`` on success (possibly empty), or
            ``None`` on any failure.

        Raises:
            Nothing — all exceptions caught and logged.

        Called by:
            ``ProcessParallelController._fire_stagnation_diagnosis``
            at line 1894 of ``process_parallel.py``, and tests in
            ``tests/_audit_e2e.py`` /
            ``tests/test_stagnation_diagnosis.py``.
        Calls:
            ``self.diagnose_async`` (via ``asyncio.run``),
            ``concurrent.futures.ThreadPoolExecutor`` (when nested).
        """
        coro = self.diagnose_async(
            best_metrics=best_metrics,
            archive_metrics=archive_metrics,
            recent_mutations=recent_mutations,
            score_trajectory=score_trajectory,
        )
        try:
            asyncio.get_running_loop()
            # Inside a running loop — run the coroutine on a dedicated worker
            # thread to avoid re-entering asyncio.run (which would deadlock).
            # The +5 second padding on the future timeout ensures the inner
            # asyncio.wait_for timeout (config.timeout) wins over the outer.
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(asyncio.run, coro)
                return future.result(timeout=self.config.timeout + 5)
        except RuntimeError:
            # No running loop — safe to use asyncio.run directly.
            return asyncio.run(coro)
        except Exception as exc:
            # Defensive catch-all for any unexpected wrapper-level error.
            logger.warning("Stagnation diagnosis sync wrapper failed: %s", exc)
            return None
