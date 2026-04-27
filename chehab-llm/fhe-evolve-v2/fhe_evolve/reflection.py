"""LLM-based per-mutation reflection for FHE-Evolve.

Purpose
-------
This module is the *post-improvement* reflection layer of the search.
When a child program lifts the global MOQD score, the controller hands
the (parent, child, metrics, metric-delta-summary) tuple to the
``ReflectionEngine`` here, which calls a small LLM to extract a
*structured* domain-level reflection consisting of three fields:

  1. ``TRANSFORMATION`` — what structural change was applied
     (named pattern: tree balancing, distributive factoring,
     rotation fusion, scalar-to-vector lifting, etc.).
  2. ``WHY``            — why that change improved the FHE cost model.
  3. ``NEXT``           — what to attack next, given the child's
                          remaining bottlenecks.

This goes beyond metric-delta analysis (which only reports numbers
like "mul_depth 5->3") by producing the domain-level insight
("balanced a left-leaning multiplication chain into a binary tree,
halving the critical path"). The two layers are *complementary* —
``record_improvement`` in ``adaptive.py`` keeps both.

The reflections accumulate inside ``AdaptiveController._recent_improvements``
and are injected into future mutation prompts via ``get_meta_hints``,
giving the next LLM call an evolving understanding of what works in
this specific optimization landscape.

When invoked
------------
``ReflectionEngine`` is constructed once by ``ProcessParallelController``
(line 929 of ``process_parallel.py``) and called on each successful
improvement via ``reflect_sync`` (line 1435), gated by
``should_reflect`` so trivial deltas and over-budget windows skip the
LLM call entirely. ``reset_window`` is called at the
``meta_pattern_window`` boundary to clear the rate-limit counter.

Design principles
-----------------
  - Only called on improvements (not every iteration) — bounded API cost.
  - Async with timeout — never blocks the evolution loop.
  - Falls back to metric-delta analysis on failure (caller decides).
  - Uses ``evaluator_models`` (cheap model, low temperature) — separate
    from mutation models so reflection cost stays predictable.
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Maximum code length to include in reflection prompt (truncate long expressions).
# Long expressions get head/tail truncation in ``_truncate_code`` so the LLM
# never sees a context bigger than this many characters per side, regardless
# of the source program's actual size.
_MAX_CODE_CHARS_FOR_REFLECTION = 4000


@dataclass
class ReflectionConfig:
    """Configuration for LLM-based reflection.

    Attributes:
        enabled: Master switch. When False, ``should_reflect`` always
            returns False and no LLM call is ever made.
        timeout: Hard wall-clock cap on a single reflection call.
            On timeout the call returns ``None`` and the caller falls
            back to deterministic metric-delta analysis.
        max_code_chars: Per-side truncation budget for parent / child
            code in the user prompt. Mirrored from
            ``_MAX_CODE_CHARS_FOR_REFLECTION``.
        min_delta_for_reflection: Lower bound on the relative fitness
            delta that justifies an LLM call. Skips trivial improvements
            so the API budget is spent on meaningful mutations.
        max_reflections_per_window: Rate limit per
            ``meta_pattern_window`` (controlled externally — callers
            invoke ``reset_window`` at the boundary). 10 keeps cost
            predictable even on a productive island.
    """

    enabled: bool = True
    timeout: float = 15.0  # Max seconds per reflection call
    max_code_chars: int = _MAX_CODE_CHARS_FOR_REFLECTION
    # Only reflect when fitness delta exceeds this threshold (skip trivial improvements)
    min_delta_for_reflection: float = 0.5
    # Rate-limit: max reflections per meta_pattern_window to control API cost
    max_reflections_per_window: int = 10


@dataclass
class Reflection:
    """Structured result of an LLM reflection on a mutation.

    Produced by ``_parse_reflection_response`` from a 3-line response.
    Stored on improvement records inside
    ``AdaptiveController._recent_improvements`` and rendered into prompts
    via ``to_hint``.

    Attributes:
        transformation: What structural change the LLM identified
            (named pattern). Empty if not parsed.
        why_it_helped: LLM's explanation of why the change improved the
            FHE cost model. Empty if not parsed.
        next_opportunity: LLM's suggestion for what to try next. Empty
            if not parsed.
        raw_response: Full unmodified LLM response, kept for debugging
            and post-mortem prompt-engineering work.
    """

    transformation: str  # What structural change was made
    why_it_helped: str   # Why it improved the FHE cost model
    next_opportunity: str  # What to try next
    raw_response: str     # Full LLM response for debugging

    def to_hint(self) -> str:
        """Format as a concise hint for injection into mutation prompts.

        Returns:
            Single-line string of the form
            ``"<transformation> <why> Next: <next>"``, with empty fields
            simply omitted (so a partially-parsed reflection still
            produces a useful hint).

        Called by:
            ``AdaptiveController.record_improvement`` and
            ``get_meta_hints`` in ``adaptive.py``.
        Calls:
            None.
        """
        parts = []
        if self.transformation:
            parts.append(self.transformation)
        if self.why_it_helped:
            parts.append(self.why_it_helped)
        if self.next_opportunity:
            parts.append(f"Next: {self.next_opportunity}")
        return " ".join(parts)

    def to_dict(self) -> Dict[str, str]:
        """Serialise the parsed fields as a plain dict, including raw response.

        Returns:
            Dict with the three semantic fields PLUS ``raw_response``.
            The raw response is preserved here so checkpoint serialisation
            (``AdaptiveController.to_dict``) round-trips the full LLM
            output, not just the parsed projection — invaluable for
            post-mortem prompt-engineering work and for re-parsing if the
            schema changes.

        Called by:
            ``AdaptiveController.record_improvement`` — stores the full
            dict on each ``_recent_improvements`` entry under the
            ``llm_reflection_full`` key so checkpoint restore preserves
            it.
        Calls:
            None.
        """
        return {
            "transformation": self.transformation,
            "why_it_helped": self.why_it_helped,
            "next_opportunity": self.next_opportunity,
            "raw_response": self.raw_response,
        }


# LLM SYSTEM PROMPT for reflection.
#
# Structure
#   1. Role: framed as "FHE optimization analyst".
#   2. Domain primer: VecLang language + cost model (op weights, depth,
#      rotation cost). Listing the actual weights here ensures the model
#      cannot disagree with the scorer about what's expensive.
#   3. Quality target: explicit Pareto-MOQD framing — both objectives
#      (mul_depth, weighted_cost) plus the cell coverage axes.
#   4. Output schema: three labelled lines (TRANSFORMATION:, WHY:, NEXT:).
#      Parsed by ``_parse_reflection_response``.
#   5. Tone guidance: "specific and technical", named pattern.
#
# Expected response format
#   TRANSFORMATION: <named pattern + brief description>
#   WHY: <how it interacts with the cost model>
#   NEXT: <remaining bottleneck the child still has>
#
# The parser is lenient: missing or out-of-order lines are tolerated
# (each field defaults to ""). If parsing fails entirely it stuffs the
# first 200 chars of the raw response into ``transformation`` so the
# hint pipeline still has *something* to work with.
_REFLECTION_SYSTEM_PROMPT = (
    "You are an FHE optimization analyst. You analyze mutations of VecLang "
    "expressions to extract reusable optimization knowledge.\n\n"
    "VecLang is an S-expression language for Fully Homomorphic Encryption "
    "(FHE) circuits. The cost model is:\n"
    "- weighted_cost sums per-op weights: ct×ct multiplication=200, "
    "rotation=150, multiply-by-constant=15, addition=1.\n"
    "- Lower mul_depth means smaller FHE parameters and less noise consumption.\n"
    "- Fewer rotations means less latency.\n"
    "- Multiplying by a constant (15) is much cheaper than ct×ct "
    "multiplication (200).\n\n"
    "Quality target (Pareto-MOQD):\n"
    "  Two minimised objectives — multiplicative depth (raw_mul_depth)\n"
    "  and FHE-calibrated weighted cost (raw_weighted_cost). The archive\n"
    "  rewards Pareto-improving mutations across these objectives plus\n"
    "  coverage across (vectorization_ratio, rotation_share) cells.\n"
    "\nYou will see a parent expression, a child expression, and their "
    "metric changes. Respond with EXACTLY three lines:\n"
    "TRANSFORMATION: <what structural change was made, naming the pattern>\n"
    "WHY: <why this improved the FHE cost model specifically>\n"
    "NEXT: <what remaining bottleneck to target next, based on the child "
    "expression>\n\n"
    "Be specific and technical. Name the exact optimization pattern (tree "
    "balancing, distributive factoring, rotation fusion, scalar-to-vector "
    "lifting, identity elimination, etc.)."
)


# Cost attribution reuses the canonical weights from
# ``veclang_tools.metrics`` so the LLM never sees a model that disagrees
# with the scorer. We use the ct×ct tier as a pessimistic upper bound:
# operation_counts does not distinguish pt×ct from ct×ct at the counting
# level, so multiplications may slightly over-weight mul-by-constant sites.
from fhe_evolve.veclang_tools.metrics import OP_WEIGHTS_CT_CT as _OP_COST_WEIGHTS


def _format_cost_attribution(operation_counts: Optional[Dict[str, Any]]) -> str:
    """Build a short cost-attribution string for the prompt.

    Returns the top-3 ops by absolute contribution to weighted cost,
    each annotated with its share. Example output:
    ``"cost_mix=ct_ct_mul:400(40%), rotation:300(30%), add:5(<1%)"``.

    Falls back to ``"cost_mix=unknown_attribution"`` if
    ``operation_counts`` is missing or has no recognised keys, so the
    LLM sees an honest signal rather than a fabricated estimate
    derived from total_ops alone.

    Args:
        operation_counts: Per-op count dict from the evaluator (e.g.
            ``{"VecMul": 4, "VecAdd": 6}``). May be ``None`` or
            non-dict for legacy / failed evaluations.

    Returns:
        The cost-mix string, suitable for inline embedding in the
        prompt's metric line.

    Called by:
        ``_build_reflection_user_prompt``.
    Calls:
        ``float`` (for type coercion), ``OP_WEIGHTS_CT_CT.get``.
    """
    if not operation_counts or not isinstance(operation_counts, dict):
        return "cost_mix=unknown_attribution"

    breakdown: List[tuple] = []  # (op, contribution)
    total = 0.0
    for op, count in operation_counts.items():
        # Tolerate non-numeric / malformed counts. Anything that won't
        # convert to float is silently dropped — better than crashing
        # on a corrupt metrics dict.
        try:
            c = float(count)
        except (TypeError, ValueError):
            continue
        if c <= 0:
            continue
        weight = _OP_COST_WEIGHTS.get(op)
        # Unknown ops have no weight in the canonical table — skip them
        # rather than guessing.
        if not weight:
            continue
        contrib = c * weight
        breakdown.append((op, contrib))
        total += contrib

    if not breakdown or total <= 0:
        return "cost_mix=unknown_attribution"

    # Largest contributions first, capped at top-3 to keep the prompt compact.
    breakdown.sort(key=lambda kv: -kv[1])
    top = breakdown[:3]
    parts = []
    for op, contrib in top:
        pct = 100.0 * contrib / total
        # Sub-1% gets the special "<1%" rendering so we never display "0%".
        if pct < 1.0:
            parts.append(f"{op}:{contrib:.0f}(<1%)")
        else:
            parts.append(f"{op}:{contrib:.0f}({pct:.0f}%)")
    return "cost_mix=" + ", ".join(parts)


def _truncate_code(code: str, max_chars: int) -> str:
    """Head/tail truncate code to ``max_chars`` total length.

    Keeps the first ``half`` characters and the last ``half`` characters
    with a marker showing how much was elided in between. The ``-20``
    shaves off space for the marker so the final output stays inside
    ``max_chars``.

    Args:
        code: Full source text.
        max_chars: Maximum length of the returned string (approximate).

    Returns:
        ``code`` unchanged if shorter than ``max_chars``; otherwise a
        truncated version with the elision marker.

    Called by:
        ``_build_reflection_user_prompt``.
    Calls:
        None.
    """
    if len(code) <= max_chars:
        return code
    half = max_chars // 2 - 20
    return code[:half] + f"\n... ({len(code) - max_chars} chars truncated) ...\n" + code[-half:]


def _build_reflection_user_prompt(
    parent_code: str,
    child_code: str,
    parent_metrics: Dict[str, Any],
    child_metrics: Dict[str, Any],
    metric_delta_summary: str,
    max_code_chars: int,
) -> str:
    """Assemble the LLM user prompt for a reflection call.

    Layout (markdown-ish):
      * ``## Parent expression`` — fenced VecLang code + Metrics line.
      * ``## Child expression``  — fenced VecLang code + Metrics line.
      * ``## Metric deltas``     — the deterministic delta summary.
      * Trailing instruction reminding the model of the 3-line format.

    The code blocks are head/tail truncated via ``_truncate_code`` so
    long programs do not explode the prompt budget.

    Args:
        parent_code: Parent VecLang source.
        child_code: Child VecLang source.
        parent_metrics: Parent metrics dict.
        child_metrics: Child metrics dict.
        metric_delta_summary: Pre-rendered string from
            ``AdaptiveController._reflect_on_improvement``.
        max_code_chars: Per-side truncation budget.

    Returns:
        Full user-prompt text.

    Called by:
        ``ReflectionEngine.reflect_async``.
    Calls:
        ``_truncate_code``, ``_format_cost_attribution`` (via
        ``fmt_metrics``).
    """
    p_code = _truncate_code(parent_code, max_code_chars)
    c_code = _truncate_code(child_code, max_code_chars)

    # Format key metrics + per-operation cost attribution from the exact
    # operation_counts map (ct×ct multiplication=200, rotation=150,
    # multiply-by-constant=15, addition=1). We used to rely on raw_total_ops
    # as a proxy for cost, but total_ops treats a cheap addition and an
    # expensive ct×ct multiplication as equal — this produced misleading
    # bottleneck hints. When operation_counts is missing we fall back to
    # "unknown attribution" rather than fabricate a number.
    def fmt_metrics(m: Dict[str, Any]) -> str:
        # Whitelist of metrics shown to the LLM. Restricting to these
        # keys keeps the prompt focused on cost-model dimensions and
        # prevents leaking unrelated diagnostic fields.
        keys = ["raw_mul_depth", "raw_weighted_cost",
                "raw_rotation_count", "raw_total_ops", "remaining_noise_budget"]
        parts = []
        for k in keys:
            v = m.get(k)
            if v is not None:
                # Strip the "raw_" prefix in the rendered label — the
                # LLM doesn't need our internal naming convention.
                label = k.replace("raw_", "")
                if isinstance(v, float):
                    parts.append(f"{label}={v:.2f}")
                else:
                    parts.append(f"{label}={v}")

        attribution = _format_cost_attribution(m.get("operation_counts"))
        if attribution:
            parts.append(attribution)
        return ", ".join(parts)

    return (
        f"## Parent expression\n"
        f"```veclang\n{p_code}\n```\n"
        f"Metrics: {fmt_metrics(parent_metrics)}\n\n"
        f"## Child expression\n"
        f"```veclang\n{c_code}\n```\n"
        f"Metrics: {fmt_metrics(child_metrics)}\n\n"
        f"## Metric deltas\n{metric_delta_summary}\n\n"
        f"Respond with exactly three lines starting with TRANSFORMATION:, WHY:, NEXT:"
    )


def _parse_reflection_response(response: str) -> Reflection:
    """Parse the structured 3-line LLM response into a ``Reflection``.

    Lenient parser:
      * Case-insensitive label matching (compares uppercased prefix).
      * Out-of-order lines accepted.
      * Missing labels default to empty strings.
      * Total parse failure (no labels found at all) stuffs the first
        200 chars of the raw response into ``transformation`` so the
        downstream hint pipeline still has something to render.

    Args:
        response: Raw LLM output text.

    Returns:
        ``Reflection`` populated with whatever fields parsed; the raw
        response is always preserved for debugging.

    Called by:
        ``ReflectionEngine.reflect_async``.
    Calls:
        None.
    """
    transformation = ""
    why = ""
    next_opp = ""

    for line in response.strip().split("\n"):
        line = line.strip()
        upper = line.upper()
        if upper.startswith("TRANSFORMATION:"):
            transformation = line[len("TRANSFORMATION:"):].strip()
        elif upper.startswith("WHY:"):
            why = line[len("WHY:"):].strip()
        elif upper.startswith("NEXT:"):
            next_opp = line[len("NEXT:"):].strip()

    # If parsing failed completely, use the whole response as transformation
    # (truncated to 200 chars to keep the hint pipeline bounded).
    if not transformation and not why and response.strip():
        transformation = response.strip()[:200]

    return Reflection(
        transformation=transformation,
        why_it_helped=why,
        next_opportunity=next_opp,
        raw_response=response,
    )


class ReflectionEngine:
    """Generates LLM-based reflections on successful mutations.

    Role:
        Optional companion to ``AdaptiveController``. Holds an
        ``LLMEnsemble`` reference (conventionally ``evaluator_models``,
        the cheap / low-temperature model also used for the stagnation
        diagnosis engine) and a ``ReflectionConfig``. Single-instance
        per controller.

    Lifecycle:
        Constructed once at controller startup (line 929 of
        ``process_parallel.py``). Lives for the entire run. Holds
        only counter state for rate-limiting; no caching of past
        reflections — those live on the ``AdaptiveController``.

    Key state:
        llm: LLM ensemble used for generation.
        config: Static config (enabled flag, timeout, thresholds, rate limit).
        _reflection_count_in_window: Counter incremented on every
            successful (non-failed) reflection. Reset by ``reset_window``.
        _window_start_iteration: Iteration at which the current window
            began — recorded for diagnostic purposes only.
    """

    def __init__(self, llm_ensemble, config: ReflectionConfig):
        """Initialise with an LLM ensemble and config.

        Args:
            llm_ensemble: ``LLMEnsemble`` instance (typically
                ``evaluator_models``).
            config: ``ReflectionConfig`` controlling behavior.

        Called by:
            ``ProcessParallelController.__init__`` at line 929 of
            ``process_parallel.py``.
        Calls:
            None.
        """
        self.llm = llm_ensemble
        self.config = config
        self._reflection_count_in_window: int = 0
        self._window_start_iteration: int = 0

    def reset_window(self, iteration: int):
        """Reset the rate limiter for a new meta-guidance window.

        Args:
            iteration: Iteration at which the new window starts. Stored
                for diagnostic purposes; the controller calls this every
                ``meta_pattern_window`` iterations.

        Returns:
            None.

        Called by:
            ``ProcessParallelController`` at line 1497 of
            ``process_parallel.py``.
        Calls:
            None.
        """
        self._reflection_count_in_window = 0
        self._window_start_iteration = iteration

    def should_reflect(self, fitness_delta: float) -> bool:
        """Decide whether this improvement warrants an LLM reflection.

        Three short-circuits, in order:
          * ``enabled`` is False -> never reflect.
          * Delta below ``min_delta_for_reflection`` -> trivial,
            don't burn API budget.
          * Already used the per-window quota -> rate-limit.

        Args:
            fitness_delta: Relative MOQD gain from the controller.

        Returns:
            ``True`` if the caller should now invoke
            ``reflect_sync`` / ``reflect_async``.

        Called by:
            ``ProcessParallelController`` at line 1428 of
            ``process_parallel.py``.
        Calls:
            None.
        """
        if not self.config.enabled:
            return False
        if fitness_delta < self.config.min_delta_for_reflection:
            return False
        if self._reflection_count_in_window >= self.config.max_reflections_per_window:
            return False
        return True

    async def reflect_async(
        self,
        parent_code: str,
        child_code: str,
        parent_metrics: Dict[str, Any],
        child_metrics: Dict[str, Any],
        metric_delta_summary: str,
    ) -> Optional[Reflection]:
        """Generate an LLM reflection on a successful mutation.

        Issues exactly one chat completion against ``self.llm`` with the
        system prompt fixed and a per-call user prompt assembled from
        the (parent, child, metrics, summary) tuple. Hard timeout via
        ``asyncio.wait_for``.

        Args:
            parent_code: Parent VecLang source.
            child_code: Child VecLang source.
            parent_metrics: Parent metrics dict.
            child_metrics: Child metrics dict.
            metric_delta_summary: Pre-rendered deterministic delta
                summary (from ``AdaptiveController._reflect_on_improvement``).

        Returns:
            Parsed ``Reflection`` on success, or ``None`` on timeout /
            empty response / any exception. Callers should fall back to
            metric-delta analysis when ``None`` is returned.

        Raises:
            Nothing — all exceptions are caught and logged.

        Called by:
            ``reflect_sync`` (this module).
        Calls:
            ``_build_reflection_user_prompt``,
            ``self.llm.generate_with_context``,
            ``_parse_reflection_response``.
        """
        user_prompt = _build_reflection_user_prompt(
            parent_code, child_code,
            parent_metrics, child_metrics,
            metric_delta_summary,
            max_code_chars=self.config.max_code_chars,
        )

        try:
            # Wrap the LLM call in asyncio.wait_for to enforce the
            # configured timeout. Without this guard, a hung API request
            # would block the evolution loop for arbitrary time.
            response = await asyncio.wait_for(
                self.llm.generate_with_context(
                    system_message=_REFLECTION_SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": user_prompt}],
                    temperature=0.2,  # Low temperature for analytical precision
                    max_tokens=300,   # Short, structured response
                ),
                timeout=self.config.timeout,
            )

            # Empty / whitespace-only response — treat as failure.
            if not response or not response.strip():
                logger.debug("Reflection returned empty response")
                return None

            reflection = _parse_reflection_response(response)
            # Count only successful reflections against the rate limit —
            # failures don't burn budget, otherwise a flaky API would
            # silently starve the limiter.
            self._reflection_count_in_window += 1

            logger.info(
                "LLM reflection generated | transformation=%s why=%s next=%s",
                reflection.transformation[:80],
                reflection.why_it_helped[:80],
                reflection.next_opportunity[:80],
            )
            return reflection

        except asyncio.TimeoutError:
            # Expected occasionally; log at warning so it's visible but
            # doesn't pollute logs.
            logger.warning("Reflection timed out after %.1fs", self.config.timeout)
            return None
        except Exception as exc:
            # Catch-all so a flaky API can never crash the controller.
            logger.warning("Reflection failed: %s", exc)
            return None

    def reflect_sync(
        self,
        parent_code: str,
        child_code: str,
        parent_metrics: Dict[str, Any],
        child_metrics: Dict[str, Any],
        metric_delta_summary: str,
    ) -> Optional[Reflection]:
        """Synchronous wrapper for ``reflect_async``.

        Safely runs the coroutine whether or not an event loop is
        already running:
          * If a loop is running (e.g. inside the controller's async
            result loop), spawn a worker thread and call
            ``asyncio.run`` there — re-entering the running loop with
            another ``asyncio.run`` would deadlock.
          * If no loop is running, ``asyncio.run`` directly.

        Args:
            parent_code: Parent VecLang source.
            child_code: Child VecLang source.
            parent_metrics: Parent metrics dict.
            child_metrics: Child metrics dict.
            metric_delta_summary: Pre-rendered deterministic delta
                summary.

        Returns:
            ``Reflection`` on success, or ``None`` on any failure
            (timeout in either layer, exception, etc.).

        Raises:
            Nothing — all exceptions caught and logged.

        Called by:
            ``ProcessParallelController`` at line 1435 of
            ``process_parallel.py``.
        Calls:
            ``self.reflect_async`` (via ``asyncio.run``),
            ``concurrent.futures.ThreadPoolExecutor`` (when nested).
        """
        coro = self.reflect_async(
            parent_code, child_code,
            parent_metrics, child_metrics,
            metric_delta_summary,
        )
        try:
            loop = asyncio.get_running_loop()
            # Already in an async context — schedule as task on a worker
            # thread. The thread pool's asyncio.run creates a *fresh*
            # loop in the worker thread; we add 5 extra seconds to the
            # caller-side timeout so the inner timeout (config.timeout)
            # always wins over the outer one when both fire.
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(asyncio.run, coro)
                return future.result(timeout=self.config.timeout + 5)
        except RuntimeError:
            # No running loop — safe to use asyncio.run directly.
            return asyncio.run(coro)
        except Exception as exc:
            # Defensive catch-all for any unexpected wrapper-level error
            # (e.g. ThreadPoolExecutor failing to spawn).
            logger.warning("Reflection sync wrapper failed: %s", exc)
            return None
