"""
LLM-based per-mutation reflection for FHE-Evolve.

When an expression mutation improves fitness, the ReflectionEngine asks an LLM
to analyze the (parent → child) pair and produce a structured reflection:
  1. What structural transformation was applied
  2. Why it improved the FHE cost model
  3. What the next optimization opportunity is

This goes beyond metric-delta analysis (which says "mul_depth 5→3") by producing
domain-level insight ("balanced a left-leaning multiplication chain into a binary
tree, halving the critical path").

The reflections accumulate and are injected into future mutation prompts via
get_meta_hints(), giving the LLM an evolving understanding of what works
in this specific optimization landscape.

Design principles:
  - Only called on improvements (not every iteration) — bounded API cost
  - Async with timeout — never blocks the evolution loop
  - Falls back to metric-delta analysis on failure
  - Uses evaluator_models (cheap model, low temperature) — separate from mutation models
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from fhe_evolve.scoring import FORMULA_DESCRIPTION

logger = logging.getLogger(__name__)

# Maximum code length to include in reflection prompt (truncate long expressions)
_MAX_CODE_CHARS_FOR_REFLECTION = 4000


@dataclass
class ReflectionConfig:
    """Configuration for LLM-based reflection."""

    enabled: bool = True
    timeout: float = 15.0  # Max seconds per reflection call
    max_code_chars: int = _MAX_CODE_CHARS_FOR_REFLECTION
    # Only reflect when fitness delta exceeds this threshold (skip trivial improvements)
    min_delta_for_reflection: float = 0.5
    # Rate-limit: max reflections per meta_pattern_window to control API cost
    max_reflections_per_window: int = 10


@dataclass
class Reflection:
    """Structured result of an LLM reflection on a mutation."""

    transformation: str  # What structural change was made
    why_it_helped: str   # Why it improved the FHE cost model
    next_opportunity: str  # What to try next
    raw_response: str     # Full LLM response for debugging

    def to_hint(self) -> str:
        """Format as a concise hint for injection into mutation prompts."""
        parts = []
        if self.transformation:
            parts.append(self.transformation)
        if self.why_it_helped:
            parts.append(self.why_it_helped)
        if self.next_opportunity:
            parts.append(f"Next: {self.next_opportunity}")
        return " ".join(parts)

    def to_dict(self) -> Dict[str, str]:
        return {
            "transformation": self.transformation,
            "why_it_helped": self.why_it_helped,
            "next_opportunity": self.next_opportunity,
        }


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
    "Scoring (shared with the evaluator and reflection engines):\n"
    + FORMULA_DESCRIPTION
    + "\n\nYou will see a parent expression, a child expression, and their "
    "metric changes. Respond with EXACTLY three lines:\n"
    "TRANSFORMATION: <what structural change was made, naming the pattern>\n"
    "WHY: <why this improved the FHE cost model specifically>\n"
    "NEXT: <what remaining bottleneck to target next, based on the child "
    "expression>\n\n"
    "Be specific and technical. Name the exact optimization pattern (tree "
    "balancing, distributive factoring, rotation fusion, scalar-to-vector "
    "lifting, identity elimination, etc.)."
)


# Per-operation weights that feed weighted_cost, keyed by the op strings
# used in ``veclang_tools.metrics.compute_metrics`` (so attribution from
# operation_counts directly reflects weighted_proxy_cost). We use the ct×ct
# multiplication tier as a pessimistic upper bound; operation_counts does
# not distinguish pt×ct from ct×ct at the counting level, so attribution
# for multiplications may slightly over-weight mul-by-constant sites. This
# is still strictly better than the previous total_ops proxy (which
# treated a multiplication and an addition as equal-cost).
_OP_COST_WEIGHTS: Dict[str, float] = {
    "+": 1.0,
    "-": 1.0,
    "*": 200.0,
    "<<": 150.0,
    "VecAdd": 1.0,
    "VecMinus": 1.0,
    "VecNeg": 1.0,
    "VecMul": 200.0,
    "VecAddRot": 151.0,
    "VecMinusRot": 151.0,
    "VecMulRot": 350.0,
}


def _format_cost_attribution(operation_counts: Optional[Dict[str, Any]]) -> str:
    """Return a short cost-attribution string, or ``""`` when unknown.

    Example: ``cost_mix=ct_ct_mul:400(40%), rotation:300(30%), add:5(<1%)``.
    Falls back to ``cost_mix=unknown_attribution`` if ``operation_counts`` is
    missing or has no recognised keys, so the LLM sees an honest signal
    rather than a fabricated estimate from total_ops.
    """
    if not operation_counts or not isinstance(operation_counts, dict):
        return "cost_mix=unknown_attribution"

    breakdown: List[tuple] = []  # (op, contribution)
    total = 0.0
    for op, count in operation_counts.items():
        try:
            c = float(count)
        except (TypeError, ValueError):
            continue
        if c <= 0:
            continue
        weight = _OP_COST_WEIGHTS.get(op)
        if weight is None:
            continue
        contrib = c * weight
        breakdown.append((op, contrib))
        total += contrib

    if not breakdown or total <= 0:
        return "cost_mix=unknown_attribution"

    breakdown.sort(key=lambda kv: -kv[1])
    top = breakdown[:3]
    parts = []
    for op, contrib in top:
        pct = 100.0 * contrib / total
        if pct < 1.0:
            parts.append(f"{op}:{contrib:.0f}(<1%)")
        else:
            parts.append(f"{op}:{contrib:.0f}({pct:.0f}%)")
    return "cost_mix=" + ", ".join(parts)


def _truncate_code(code: str, max_chars: int) -> str:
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
    """Build the user prompt for reflection."""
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
        keys = ["combined_score", "raw_mul_depth", "raw_weighted_cost",
                "raw_rotation_count", "raw_total_ops", "remaining_noise_budget"]
        parts = []
        for k in keys:
            v = m.get(k)
            if v is not None:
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
        f"## Parent expression (score={parent_metrics.get('combined_score', '?')})\n"
        f"```veclang\n{p_code}\n```\n"
        f"Metrics: {fmt_metrics(parent_metrics)}\n\n"
        f"## Child expression (score={child_metrics.get('combined_score', '?')})\n"
        f"```veclang\n{c_code}\n```\n"
        f"Metrics: {fmt_metrics(child_metrics)}\n\n"
        f"## Metric deltas\n{metric_delta_summary}\n\n"
        f"Respond with exactly three lines starting with TRANSFORMATION:, WHY:, NEXT:"
    )


def _parse_reflection_response(response: str) -> Reflection:
    """Parse the structured 3-line response into a Reflection."""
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
    if not transformation and not why and response.strip():
        transformation = response.strip()[:200]

    return Reflection(
        transformation=transformation,
        why_it_helped=why,
        next_opportunity=next_opp,
        raw_response=response,
    )


class ReflectionEngine:
    """
    Generates LLM-based reflections on successful mutations.

    Uses the evaluator_models ensemble (cheap model, low temperature) to analyze
    (parent → child) expression pairs and extract reusable optimization knowledge.

    Only called on improvements that exceed min_delta_for_reflection, with rate
    limiting to control API cost.
    """

    def __init__(self, llm_ensemble, config: ReflectionConfig):
        """
        Args:
            llm_ensemble: LLMEnsemble instance (typically evaluator_models).
            config: ReflectionConfig controlling behavior.
        """
        self.llm = llm_ensemble
        self.config = config
        self._reflection_count_in_window: int = 0
        self._window_start_iteration: int = 0

    def reset_window(self, iteration: int):
        """Reset the rate limiter for a new meta-guidance window."""
        self._reflection_count_in_window = 0
        self._window_start_iteration = iteration

    def should_reflect(self, fitness_delta: float) -> bool:
        """Check if this improvement warrants an LLM reflection."""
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
        """
        Generate an LLM reflection on a successful mutation.

        Returns None on failure (timeout, API error, etc.) — callers should
        fall back to metric-delta analysis.
        """
        user_prompt = _build_reflection_user_prompt(
            parent_code, child_code,
            parent_metrics, child_metrics,
            metric_delta_summary,
            max_code_chars=self.config.max_code_chars,
        )

        try:
            response = await asyncio.wait_for(
                self.llm.generate_with_context(
                    system_message=_REFLECTION_SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": user_prompt}],
                    temperature=0.2,  # Low temperature for analytical precision
                    max_tokens=300,   # Short, structured response
                ),
                timeout=self.config.timeout,
            )

            if not response or not response.strip():
                logger.debug("Reflection returned empty response")
                return None

            reflection = _parse_reflection_response(response)
            self._reflection_count_in_window += 1

            logger.info(
                "LLM reflection generated | transformation=%s why=%s next=%s",
                reflection.transformation[:80],
                reflection.why_it_helped[:80],
                reflection.next_opportunity[:80],
            )
            return reflection

        except asyncio.TimeoutError:
            logger.warning("Reflection timed out after %.1fs", self.config.timeout)
            return None
        except Exception as exc:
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
        """
        Synchronous wrapper for reflect_async.

        Tries to use an existing event loop; creates a new one if needed.
        """
        coro = self.reflect_async(
            parent_code, child_code,
            parent_metrics, child_metrics,
            metric_delta_summary,
        )
        try:
            loop = asyncio.get_running_loop()
            # Already in an async context — schedule as task
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(asyncio.run, coro)
                return future.result(timeout=self.config.timeout + 5)
        except RuntimeError:
            # No running loop — safe to use asyncio.run
            return asyncio.run(coro)
        except Exception as exc:
            logger.warning("Reflection sync wrapper failed: %s", exc)
            return None
