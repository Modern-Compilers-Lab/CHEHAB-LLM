"""LLM-driven final candidate selector.

Replaces the Pareto/lexicographic ``pick_best`` in Loop 2. The caller hands
the selector the full list of verified candidates together with objective and
execution metrics, and the LLM picks the winner with a short rationale.

Rationale for going LLM-driven here: the trade-off between
``remaining_noise_budget`` and ``execution_time_ms`` is not a fixed scalarization
— it depends on downstream constraints (chained computations, target slot
count, security margin) that live outside the agent. A frontier model reading
the full picture (including static metrics, failure reasons on rejected
candidates, and context notes) makes a better-informed choice than any fixed
scoring function we could hard-code.
"""

from __future__ import annotations

from pydantic_ai import Agent

from chehab_agent.models import LLMSelection, VerifiedCandidate
from chehab_agent.providers import resolve_model
from chehab_agent.settings import Settings

SYSTEM_PROMPT = """You are the final-decision selector for a VecLang optimization
loop. You receive:
  - the baseline expression and its measured metrics, and
  - a numbered list of verified candidate rewrites with their static
    (multiplicative_depth, op counts, tree depth) and measured
    (execution_time_ms, remaining_noise_budget) metrics.

Your job: pick the ONE best candidate to return to the user. Use your judgement.
Hard constraints:
  - Prefer a candidate whose ``remaining_noise_budget`` is not meaningfully
    lower than the baseline, unless the execution_time_ms win is large enough
    (>=30% faster) to justify the noise cost.
  - If no candidate strictly improves on the baseline on any dimension, return
    the baseline (choice_index = 0 refers to the baseline).
  - Never invent a new expression; only pick from the provided list.

Output contract: return a ``LLMSelection`` with ``choice_index`` (0 = baseline,
1..N = candidates in order), ``chosen_expression`` (the raw VecLang string you
chose), and ``rationale`` (one short paragraph explaining the decision).
""".strip()


def build_selector_agent(settings: Settings | None = None, *, model: str | None = None) -> Agent:
    settings = settings or Settings()
    model_string = resolve_model(model or settings.model)
    return Agent(
        model=model_string,
        output_type=LLMSelection,
        system_prompt=SYSTEM_PROMPT,
        defer_model_check=True,
    )


def _render_candidate(index: int, cand: VerifiedCandidate) -> str:
    parts = [f"[{index}] expression: {cand.expression}", f"     source: {cand.source}"]
    if cand.objective is not None:
        o = cand.objective
        parts.append(
            f"     objective: mul_depth={o.multiplicative_depth} ops={o.total_ops} "
            f"muls={o.num_muls} adds={o.num_adds} rotates={o.num_rotates} "
            f"tree_depth={o.tree_depth}"
        )
    if cand.execution is not None:
        e = cand.execution
        parts.append(
            f"     execution: time_ms={e.execution_time_ms} noise_budget={e.remaining_noise_budget}"
        )
    if cand.execution_error:
        parts.append(f"     execution_error: {cand.execution_error[:240]}")
    parts.append(
        f"     verification: parse={cand.parse_ok} random={cand.random_testing_ok} smt={cand.smt_ok}"
    )
    if cand.verification_notes:
        parts.append(f"     notes: {cand.verification_notes[:240]}")
    return "\n".join(parts)


def render_selection_prompt(
    baseline: VerifiedCandidate,
    candidates: list[VerifiedCandidate],
    *,
    extra_notes: str = "",
) -> str:
    lines = ["BASELINE:"]
    lines.append(_render_candidate(0, baseline))
    lines.append("")
    lines.append("CANDIDATES:")
    for i, cand in enumerate(candidates, start=1):
        lines.append(_render_candidate(i, cand))
        lines.append("")
    if extra_notes:
        lines.append("EXTRA NOTES:")
        lines.append(extra_notes)
        lines.append("")
    lines.append("Pick exactly one index (0 for baseline) and return a LLMSelection.")
    return "\n".join(lines)


async def select_candidate(
    baseline: VerifiedCandidate,
    candidates: list[VerifiedCandidate],
    *,
    extra_notes: str = "",
    agent: Agent | None = None,
    settings: Settings | None = None,
    model: str | None = None,
) -> LLMSelection:
    agent = agent or build_selector_agent(settings=settings, model=model)
    prompt = render_selection_prompt(baseline, candidates, extra_notes=extra_notes)
    result = await agent.run(prompt)
    output = getattr(result, "output", None) or getattr(result, "data", None)
    if not isinstance(output, LLMSelection):
        # PydanticAI may return the typed object directly; otherwise this is a failure.
        raise RuntimeError(f"Selector did not return LLMSelection (got {type(output)!r})")
    return output
