"""Typed domain models for the agent — independent of MCP wire schemas.

The agent internally works with these Pydantic models so callers get a stable
public API that does not change when the MCP server evolves. Conversion from
MCP tool results happens at the tool-boundary in ``chehab_agent.tools``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ConfigSpec(_Frozen):
    """One point in the expression-level optimizer's search space.

    These are the knobs that ``chehab.run_veclang_expression_repeated``
    actually honors for raw VecLang strings (Loop 2). For full
    compiler-parameter sweeps on named benchmarks, see ``CompilerConfig``
    (Loop 1).
    """

    optimization_method: Literal[0, 1] = 0
    vector_width: int = Field(default=4, ge=1, le=2048)
    initial_ruleset: int = Field(default=2, ge=0, le=256)
    vectorize_code: bool = True
    cse: bool = True
    const_folding: bool = True
    call_quantifier: bool = True
    window: int = Field(default=0, ge=0, le=4096)


class CompilerConfig(_Frozen):
    """Full benchmark-level compiler flag set.

    Matches the CLI Chehab exposes per the project README::

        ./<benchmark> <vectorize_code> <slot_count> <optimization_method>
                      <window> <call_quantifier> <cse> <const_folding>

    These are the seven knobs Loop 1 sweeps.
    """

    vectorize_code: bool = True
    slot_count: int = Field(default=4, ge=1, le=65536)
    optimization_method: Literal[0, 1] = 0  # 0 = e-graph, 1 = RL
    window: int = Field(default=0, ge=0, le=4096)
    call_quantifier: bool = True
    cse: bool = True
    const_folding: bool = True

    def as_compile_args(self) -> dict:
        """Serialize to ``chehab.compile_benchmark`` argument shape."""
        return {
            "vectorize_code": self.vectorize_code,
            "slot_count": self.slot_count,
            "optimization_method": self.optimization_method,
            "window": self.window,
            "call_quantifier": self.call_quantifier,
            "cse": self.cse,
            "const_folding": self.const_folding,
        }


class EvalMetrics(_Frozen):
    execution_time_ms: float | None = None
    remaining_noise_budget: float | None = None
    multiplicative_depth: int | None = None


class Candidate(_Frozen):
    expression: str
    config: ConfigSpec
    source: str  # "baseline" | "egraph" | "rl" | "llm" | <custom>
    metrics: EvalMetrics | None = None
    error: str | None = None


class BenchmarkCandidate(_Frozen):
    """Measured outcome of running a named benchmark under one ``CompilerConfig``."""

    benchmark: str
    config: CompilerConfig
    source: str  # "baseline" | "sweep" | <custom>
    metrics: EvalMetrics | None = None
    compile_time_ms: float | None = None
    error: str | None = None


class CompilerSweepResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    benchmark: str
    baseline: BenchmarkCandidate
    best: BenchmarkCandidate
    evaluated: list[BenchmarkCandidate] = Field(default_factory=list)


class ObjectiveMetrics(_Frozen):
    """Static-analysis metrics extracted from a VecLang expression."""

    multiplicative_depth: int
    total_ops: int
    num_muls: int
    num_adds: int
    num_rotates: int
    tree_depth: int
    num_symbols: int


class VerifiedCandidate(_Frozen):
    """A candidate expression that has passed at least one equivalence check."""

    expression: str
    source: str
    parse_ok: bool
    random_testing_ok: bool
    smt_ok: bool | None  # None = not attempted
    verification_notes: str | None = None
    objective: ObjectiveMetrics | None = None
    execution: EvalMetrics | None = None
    execution_error: str | None = None


class LLMSelection(_Frozen):
    """Output of the LLM selector agent."""

    choice_index: int
    chosen_expression: str
    rationale: str


class ParetoFront(BaseModel):
    model_config = ConfigDict(extra="forbid")
    candidates: list[Candidate] = Field(default_factory=list)


class OptimizationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    baseline: Candidate
    best: Candidate
    front: ParetoFront
    evaluated: list[Candidate] = Field(default_factory=list)
    iterations: int = 0


class LLMOptimizationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    baseline_expression: str
    baseline_objective: ObjectiveMetrics | None = None
    baseline_execution: EvalMetrics | None = None
    verified_candidates: list[VerifiedCandidate] = Field(default_factory=list)
    rejected_candidates: list[VerifiedCandidate] = Field(default_factory=list)
    selection: LLMSelection | None = None
    chosen_expression: str  # may equal baseline if no candidate survived
    iterations: int = 1
