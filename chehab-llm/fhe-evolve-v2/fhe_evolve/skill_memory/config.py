"""Configuration dataclass for the skill-memory subsystem.

The module is fully optional — when ``enabled`` is ``False`` (the
default) every entry point is a no-op and evolution runs as if the
subsystem did not exist.

All paths are resolved relative to the current working directory at
controller startup. The default ``skills_dir = "fhe_memory/skills"``
matches the spec's filesystem layout.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class SkillMemoryConfig:
    """Knobs for the SKILL.md-based memory system.

    Attributes:
        enabled: Master switch. When ``False`` every public entry
            (``build_context``, ``maybe_curate_async``,
            ``describe_benchmark_at_startup``) returns a no-op result.
            Default ``False`` so existing runs are unchanged.
        skills_dir: Root directory holding the four skill subdirs
            (``benchmarks/``, ``patterns/``, ``failure_modes/``,
            ``custom/``). Created at startup if missing.
        model: The OpenAI-style model identifier used by every skill-
            memory agent (curator, context gate, benchmark describer).
            Kept separate from the mutation ensemble because skill-
            memory work tolerates a cheaper/faster model.
        api_base: Base URL for the LLM provider; falls back to
            ``config.llm.api_base`` when unset.
        api_key: API key; falls back to ``config.llm.api_key`` when
            unset (which itself can be ``${OPENAI_API_KEY}``).
        timeout: Per-call timeout in seconds for every skill-memory
            agent. ``asyncio.wait_for`` enforces this; on timeout the
            caller falls back to a safe default (no skill written, or
            full context loaded).
        min_improvement_pct: Curator triggers only when the child's
            execution time is at least this percentage faster than the
            parent's. Default 5.0 means a 5% speed-up.
        max_curator_calls_per_window: Hard cap on curator LLM calls
            per ``meta_pattern_window`` iterations. Prevents runaway
            spend on noisy improvement signals.
        context_gate_enabled: When ``False``, ``build_context`` skips
            the gating agent and always loads the full context (still
            cheap, just chattier).
        max_pattern_skills_in_context: Top-N pattern skills (sorted by
            ``best_execution_time_ms`` ascending) injected into the
            mutation prompt. Default 3.
        reset_benchmark_skill: When ``True``, the benchmark describer
            overwrites an existing benchmark skill at startup.
            Otherwise the existing file is kept (skills persist
            across runs by design).
    """

    enabled: bool = False
    skills_dir: str = "fhe_memory/skills"
    model: str = "gpt-4o-mini"
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    timeout: float = 20.0

    min_improvement_pct: float = 5.0
    max_curator_calls_per_window: int = 5
    context_gate_enabled: bool = True
    max_pattern_skills_in_context: int = 3
    reset_benchmark_skill: bool = False

    # Comma-separated tags that mark a skill as eligible for the
    # mutation prompt regardless of benchmark — currently unused, kept
    # as a future hook.
    always_load_tags: List[str] = field(default_factory=list)
