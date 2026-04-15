"""LLM-driven VecLang candidate proposer.

Given a baseline expression and its measured/objective metrics, asks a
PydanticAI ``Agent`` to produce a list of equivalent rewrites that are
plausibly faster and/or use less noise budget. The agent is strictly
constrained to:

  - emit only VecLang S-expressions (see ``VECLANG_HEADS`` for allowed heads),
  - preserve input symbols (no fresh names),
  - output exactly a ``list[str]`` per the PydanticAI output-type contract.

The system prompt is **grammar-first + few-shot**: it ships the head table
(cheap to include, eliminates almost all arity/head errors) plus 3 worked
examples drawn from idiomatic FHE rewrites.

Provider is controlled via ``Settings.model`` — defaults to
``anthropic:claude-opus-4-6``.
"""

from __future__ import annotations

from typing import Awaitable, Callable

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent

from chehab_agent.models import Candidate, EvalMetrics, ObjectiveMetrics
from chehab_agent.providers import resolve_model
from chehab_agent.settings import Settings
from chehab_agent.veclang.grammar import VECLANG_HEADS

_GRAMMAR_BLOCK = "\n".join(
    f"  {head}  arity {lo}..{'inf' if hi is None else hi}" for head, (lo, hi) in VECLANG_HEADS.items()
)

SYSTEM_PROMPT = f"""You are a VecLang rewriter. You take one VecLang S-expression
and produce *equivalent* rewrites that should be cheaper to execute under BFV
(Microsoft SEAL) — i.e. reduce multiplicative depth, fuse rotations, eliminate
multiplications by 0/1, apply distributivity where it shortens the tree.

STRICT OUTPUT CONTRACT:
- Produce a JSON list of strings. Each string is exactly one VecLang
  S-expression. No prose, no markdown, no code fences, no comments.
- Keep all input symbols identical to the baseline. Never invent new symbols.
- Every expression MUST use only these heads (and integer literals or symbols):
{_GRAMMAR_BLOCK}
- Every expression MUST be semantically equivalent to the baseline on all inputs.
  A downstream verifier (random testing + SMT over Z) will reject non-equivalent
  rewrites — do NOT return them.

WORKED EXAMPLES (copy the *style*, not the expressions):

Baseline: (+ x 0)
Rewrite:  x
Why:      additive identity — same value on every input, fewer ops.

Baseline: (* (+ a b) c)
Rewrite:  (+ (* a c) (* b c))
Why:      distributivity; same value but exposes muls that may CSE with
          other muls; picks only when it helps the surrounding context.
Counter:  The reverse direction (factoring) is usually preferred because
          it reduces the mul count from 2 to 1.

Baseline: (+ a (<< a 1))
Rewrite:  (VecAddRot a a)
Why:      (<< x 1) fused with `+` is exactly what VecAddRot encodes, so
          we save a step with identical semantics.

NON-EXAMPLES (never do these):
  - (+ a b) -> (+ a b c)        // wrong arity, introduces new operand
  - (+ a b) -> (+ a b + c)      // not a valid S-expression
  - (+ a b) -> (* a b)          // not equivalent

Optimization hints:
- `(+ x 0) -> x`, `(* x 1) -> x`, `(* x 0) -> 0`.
- `(+ (* a c) (* b c)) -> (* (+ a b) c)` reduces mul count from 2 to 1.
- `VecAddRot`/`VecMulRot`/`VecMinusRot` fuse a by-1 rotation with an
  add/mul/sub — useful when followed by `(<< x 1)`.
- Do not invent rotations not already present in the baseline.
- Commutativity rarely helps on its own — skip trivial `(+ a b) -> (+ b a)`
  unless it enables a downstream fusion.

Return AT MOST 5 candidates; fewer is fine. If you cannot propose any
equivalent rewrite, return an empty list rather than guessing.
""".strip()


class ProposeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    baseline_expression: str
    objective: ObjectiveMetrics | None = None
    execution: EvalMetrics | None = None
    notes: str = Field(default="")


def build_proposer_agent(settings: Settings | None = None, *, model: str | None = None) -> Agent:
    settings = settings or Settings()
    model_string = resolve_model(model or settings.model)
    return Agent(
        model=model_string,
        output_type=list[str],
        system_prompt=SYSTEM_PROMPT,
        defer_model_check=True,
    )


async def propose_candidates(
    baseline_expression: str,
    *,
    objective: ObjectiveMetrics | None = None,
    execution: EvalMetrics | None = None,
    notes: str = "",
    agent: Agent | None = None,
    settings: Settings | None = None,
    model: str | None = None,
) -> list[str]:
    """Return the LLM's candidate rewrites as raw strings (not yet verified)."""
    agent = agent or build_proposer_agent(settings=settings, model=model)
    prompt = _render_prompt(baseline_expression, objective, execution, notes)
    result = await agent.run(prompt)
    # PydanticAI 1.x: the typed output lives on ``output``.
    output = getattr(result, "output", None)
    if output is None:
        output = getattr(result, "data", None)  # backcompat
    if not isinstance(output, list):
        return []
    return [
        _strip_wrappers(str(s)) for s in output if isinstance(s, str) and s.strip()
    ]


def _strip_wrappers(text: str) -> str:
    """Defensive stripping of markdown / backticks from an LLM-emitted expression.

    The system prompt forbids these, but frontier models occasionally wrap
    S-expressions in code fences anyway. Strip a single leading/trailing
    fence and one pair of surrounding backticks.
    """
    s = text.strip()
    if s.startswith("```"):
        # Drop the opening fence and an optional language tag.
        first_nl = s.find("\n")
        if first_nl != -1:
            s = s[first_nl + 1 :]
        else:
            s = s[3:]
    if s.endswith("```"):
        s = s[:-3]
    s = s.strip()
    if s.startswith("`") and s.endswith("`") and len(s) >= 2:
        s = s[1:-1].strip()
    return s


def _render_prompt(
    expression: str,
    objective: ObjectiveMetrics | None,
    execution: EvalMetrics | None,
    notes: str,
) -> str:
    lines = ["BASELINE EXPRESSION:", expression, ""]
    if objective is not None:
        lines.append("OBJECTIVE METRICS (static):")
        lines.append(
            f"  multiplicative_depth={objective.multiplicative_depth} "
            f"total_ops={objective.total_ops} "
            f"muls={objective.num_muls} adds={objective.num_adds} "
            f"rotates={objective.num_rotates} "
            f"tree_depth={objective.tree_depth} symbols={objective.num_symbols}"
        )
        lines.append("")
    if execution is not None:
        lines.append("EXECUTION METRICS (measured):")
        lines.append(
            f"  execution_time_ms={execution.execution_time_ms} "
            f"remaining_noise_budget={execution.remaining_noise_budget}"
        )
        lines.append("")
    if notes:
        lines.append("NOTES:")
        lines.append(notes)
        lines.append("")
    lines.append("Produce up to 5 equivalent rewrites. Output ONLY the JSON list.")
    return "\n".join(lines)


# Adapter so the proposer fits the ``LLMProposer`` contract expected by the
# existing ``optimize_expression`` workflow.
def build_llm_proposer_callable(
    settings: Settings | None = None, *, model: str | None = None
) -> Callable[[str, Candidate], Awaitable[list[str]]]:
    agent = build_proposer_agent(settings=settings, model=model)

    async def _proposer(expression: str, baseline: Candidate) -> list[str]:
        return await propose_candidates(
            expression,
            execution=baseline.metrics,
            agent=agent,
        )

    return _proposer
