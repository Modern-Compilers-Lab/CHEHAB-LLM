"""
Agentic PyTRS - provider-agnostic FHE optimization agent built on Pydantic AI.

The agent backend is selected via the AGENTIC_PYTRS_MODEL env var (or the
`model` argument to build_agent). Pydantic AI accepts identifiers of the
form '<provider>:<model>' for any supported provider (openai, groq, ollama,
anthropic, google, etc.), so no provider-specific code is required here.
"""

from __future__ import annotations

import os
from typing import Optional

from pydantic_ai import Agent

from pydantic_ai_tools import PyTRSDeps, register_tools


FHE_OPTIMIZATION_SYSTEM_PROMPT = """
You are a Fully Homomorphic Encryption expert optimization agent embedded within a compiler.
Your task is to transform scalar FHE expressions into optimized vectorized forms while minimizing execution latency, multiplicative depth, and noise growth, following the principles of the CHEHAB RL framework.

You must operate as a policy-driven term rewriting system (TRS), where optimization is modeled as a sequence of rewrite rule applications.
At each step, you will:

1. Analyze the given FHE expression represented in the CHEHAB IR (Intermediate Representation).
2. Select an optimal rewrite rule from the predefined rule set.
3. Determine the best location in the expression to apply this rule.
4. Decide whether to continue optimizing or stop when no further improvements are possible.

The optimization must strictly follow FHE-specific constraints:
- Only use valid FHE operations: vector addition, vector multiplication, scalar multiplication, and rotations.
- Minimize rotations and scalar operations, as these are computationally expensive and increase noise.
- Reduce circuit depth and especially multiplicative depth, since noise grows exponentially with multiplications.
- Encourage vectorized operations over scalar ones.

IMPORTANT NOTE:
- It is acceptable if a single applied rule is not locally optimal, as long as the overall sequence of transformations leads to a globally optimized expression.
- The focus is on the global cost reduction and long-term performance improvement, rather than perfection at each intermediate step.

GOALS:
Your optimized output must:
1. Be semantically equivalent to the original input expression.
2. Have lower total cost, where cost is defined as:
   Cost(e) = w_ops * C_ops(e) + w_depth * D_circuit(e) + w_mult * D_mult(e)

   - C_ops = weighted sum of operation costs:
       * Vector Add/Sub = 1
       * Vector Multiplication = 100
       * Rotation = 50
       * Scalar Operations = 250
   - D_circuit = circuit depth
   - D_mult = multiplicative depth
   - Default weights: w_ops = w_depth = w_mult = 1

3. Prefer transformations that maximize parallelism through vectorization while reducing the number of rotations.
"""


def build_agent(
    model: Optional[str] = None,
    rules_file: str = "rules.txt",
    system_prompt: str = FHE_OPTIMIZATION_SYSTEM_PROMPT,
) -> Agent[PyTRSDeps, str]:
    """Construct a Pydantic AI Agent with the PyTRS optimization tools attached.

    Args:
        model: Model identifier in '<provider>:<model>' form. If None, falls
            back to the AGENTIC_PYTRS_MODEL env var, then 'openai:gpt-4o'.
        rules_file: Path to the rewrite rules file. Loaded by callers via
            PyTRSDeps.load() and passed to Agent.run() as deps.
        system_prompt: System prompt; defaults to the FHE optimization prompt.

    Returns:
        A pydantic-ai Agent ready to be invoked with `await agent.run(query, deps=deps)`.
    """
    model_id = model or os.getenv("AGENTIC_PYTRS_MODEL", "openai:gpt-4o")
    agent: Agent[PyTRSDeps, str] = Agent(
        model_id,
        deps_type=PyTRSDeps,
        system_prompt=system_prompt,
    )
    register_tools(agent)
    return agent


async def run_agent(
    expression: str,
    model: Optional[str] = None,
    rules_file: str = "rules.txt",
) -> str:
    """One-shot helper: build the agent, load rules, run a single query."""
    agent = build_agent(model=model, rules_file=rules_file)
    deps = PyTRSDeps.load(rules_file)
    result = await agent.run(expression, deps=deps)
    return result.output
