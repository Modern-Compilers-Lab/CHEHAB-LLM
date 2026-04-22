"""
LLM-based stagnation diagnosis for FHE-Evolve (Phase 2).

When an island has gone ``stagnation_threshold`` iterations without a strict
fitness improvement, the evolution loop fires a single metrics-only diagnosis
call. The LLM sees only aggregate statistics — best-metric snapshot, op-count
distribution across the top-K archive members, the trajectory of recent
(parent_ops, child_ops, delta_score) triples and the best-score curve. No full
program code is shown: the point is to break the LLM's anchoring to the current
basin, not to re-prime it with more exemplars of the stuck lineage.

The response is parsed into a ``StagnationDiagnosis`` with four fields:
- ``diagnosis``:            one or two sentences describing what's stuck.
- ``target_op_shift``:      ``Dict[op_name, int_delta]`` — desired change in
                            operation counts (e.g. ``{"+": -200, "VecAdd": +5}``).
- ``forbidden_patterns``:   list of textual patterns the LLM should avoid.
- ``suggested_structure``:  one-line restructuring hint.

All four fields are optional; a fully-empty response is returned as an
all-empty ``StagnationDiagnosis`` rather than ``None`` so the caller can still
open the break-basin window (it will just lack diagnosis-driven hints).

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
    """Configuration for the stagnation diagnosis engine."""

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
    """Structured result of a diagnosis call."""

    diagnosis: str = ""
    target_op_shift: Dict[str, int] = field(default_factory=dict)
    forbidden_patterns: List[str] = field(default_factory=list)
    suggested_structure: str = ""
    raw_response: str = ""

    def is_empty(self) -> bool:
        return not (
            self.diagnosis
            or self.target_op_shift
            or self.forbidden_patterns
            or self.suggested_structure
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "diagnosis": self.diagnosis,
            "target_op_shift": dict(self.target_op_shift),
            "forbidden_patterns": list(self.forbidden_patterns),
            "suggested_structure": self.suggested_structure,
        }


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
    if not ops:
        return "(none)"
    items = sorted(ops.items(), key=lambda kv: -abs(kv[1]))
    return ", ".join(f"{k}={v}" for k, v in items[:12])


def _summarise_archive_ops(
    archive_metrics: Sequence[Dict[str, Any]], k: int
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Mean and stdev of each op count across the top-k archive members.

    Returns two dicts keyed by op-name: (means, stdevs).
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
        padded = counts + [0] * (n - len(counts))
        mean = sum(padded) / n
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
    """Assemble the metrics-only diagnosis prompt."""
    parts: List[str] = []

    # --- Current best ---
    best_ops = best_metrics.get("operation_counts") or {}
    parts.append("## Current best (island)")
    parts.append(
        f"- combined_score={best_metrics.get('combined_score', '?')}"
        f"  mul_depth={best_metrics.get('raw_mul_depth', '?')}"
        f"  weighted_cost={best_metrics.get('raw_weighted_cost', '?')}"
        f"  rotations={best_metrics.get('raw_rotation_count', '?')}"
        f"  total_ops={best_metrics.get('raw_total_ops', '?')}"
    )
    parts.append(f"- operation_counts: {_fmt_ops(best_ops)}")

    # --- Top-K archive op distribution ---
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

    # --- Recent mutations (parent_ops, child_ops, delta_score) ---
    if recent_mutations:
        parts.append("\n## Recent mutations (most recent last)")
        window = list(recent_mutations)[-config.mutation_window:]
        for i, m in enumerate(window):
            p_ops = m.get("parent_ops") or {}
            c_ops = m.get("child_ops") or {}
            delta = m.get("delta_score", 0.0)
            # Only show the ops that CHANGED to keep the context compact.
            diff_ops = {}
            all_ops = set(p_ops) | set(c_ops)
            for op in all_ops:
                d = (c_ops.get(op, 0) or 0) - (p_ops.get(op, 0) or 0)
                if d != 0:
                    diff_ops[op] = d
            diff_str = _fmt_ops(diff_ops) if diff_ops else "(no op changes)"
            parts.append(f"- iter={m.get('iteration', i)} Δscore={delta:+.2f} Δops: {diff_str}")

    # --- Score trajectory ---
    if score_trajectory:
        traj = list(score_trajectory)[-config.trajectory_window:]
        parts.append("\n## Best-score trajectory (oldest -> newest)")
        parts.append(
            "[" + ", ".join(f"{s:.2f}" for s in traj) + "]"
        )

    parts.append(
        "\nRespond now with the four required lines "
        "(DIAGNOSIS:, TARGET_OP_SHIFT:, FORBIDDEN_PATTERNS:, SUGGESTED_STRUCTURE:)."
    )
    return "\n".join(parts)


_OP_SHIFT_TOKEN = re.compile(r"\s*([^\s,:=]+)\s*[:=]\s*([+-]?\d+)\s*")


def _parse_target_op_shift(value: str) -> Dict[str, int]:
    """Parse "op1: +1, op2: -10" style strings into ``Dict[str, int]``.

    Lenient: tolerates ``=`` instead of ``:``, surrounding quotes, missing
    leading ``+``, and trailing prose. Non-integer tokens are silently skipped.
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
            m = _OP_SHIFT_TOKEN.search(chunk)
        if not m:
            continue
        try:
            out[m.group(1)] = int(m.group(2))
        except ValueError:
            continue
    return out


def _parse_csv_list(value: str) -> List[str]:
    """Parse a comma-separated prose list, stripping quotes and empties."""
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
    """Parse the four-line response; tolerant of extra prose and line re-ordering."""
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

    The engine holds a reference to an ``LLMEnsemble`` (conventionally
    ``evaluator_models``, identical to the one used for reflection — cheap model,
    low temperature) plus a ``StagnationDiagnosisConfig``. It exposes both
    async and sync entry points; the process-parallel controller uses the
    sync wrapper because it runs inside an asyncio-driven result loop but
    needs a blocking call at the trigger point.
    """

    def __init__(self, llm_ensemble, config: StagnationDiagnosisConfig):
        self.llm = llm_ensemble
        self.config = config

    async def diagnose_async(
        self,
        best_metrics: Dict[str, Any],
        archive_metrics: Sequence[Dict[str, Any]],
        recent_mutations: Sequence[Dict[str, Any]],
        score_trajectory: Sequence[float],
    ) -> Optional[StagnationDiagnosis]:
        """Fire one diagnosis call. Returns ``None`` on timeout/API error.

        A parsed-but-empty ``StagnationDiagnosis`` is still returned as a real
        object (not ``None``) so the caller can distinguish "LLM replied, but
        gave no usable structure" from "LLM call failed, skip this trigger".
        """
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
            logger.warning("Stagnation diagnosis failed: %s", exc)
            return None

        if not response or not response.strip():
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
        """Synchronous wrapper. Safe to call from inside or outside an event loop."""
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
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(asyncio.run, coro)
                return future.result(timeout=self.config.timeout + 5)
        except RuntimeError:
            # No running loop — safe to use asyncio.run directly.
            return asyncio.run(coro)
        except Exception as exc:
            logger.warning("Stagnation diagnosis sync wrapper failed: %s", exc)
            return None
