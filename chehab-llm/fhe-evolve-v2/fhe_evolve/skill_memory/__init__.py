"""Filesystem-based, vectorless memory system for FHE-Evolve.

Public surface
==============
* :class:`SkillMemoryConfig` — configuration (lives on
  ``Config.skill_memory``).
* :class:`SkillLoader` — discovers and parses SKILL.md files.
* :class:`Curator` — fire-and-forget memory curator agent.
* :func:`build_context_sync` — assembles the markdown block injected
  into mutation prompts.
* :func:`describe_benchmark_at_startup` — startup describer that
  writes one SKILL.md per benchmark.

Everything in this module is OPTIONAL. When
``Config.skill_memory.enabled`` is ``False`` (the default) every
public entry returns a no-op result and the rest of the codebase runs
unchanged.

Design rules
============
* All LLM calls go through Pydantic AI agents; no direct OpenAI SDK
  calls live in this package.
* All LLM calls are async + bounded by ``cfg.timeout``.
* All file writes are atomic (write-then-rename).
* Custom skills under ``custom/`` are read-only to the curator.
"""

from fhe_evolve.skill_memory.benchmark_describer import (
    describe_benchmark_at_startup,
)
from fhe_evolve.skill_memory.config import SkillMemoryConfig
from fhe_evolve.skill_memory.context_provider import (
    build_context_async,
    build_context_sync,
)
from fhe_evolve.skill_memory.curator import Curator
from fhe_evolve.skill_memory.models import (
    ContextGateDecision,
    CuratorAction,
    CuratorDecision,
    SkillMetadata,
    SkillPriority,
    SkillType,
)
from fhe_evolve.skill_memory.skill_loader import SkillLoader
from fhe_evolve.skill_memory.skill_writer import (
    append_evidence_to_skill,
    benchmark_skill_path,
    create_skill,
)

__all__ = [
    "SkillMemoryConfig",
    "SkillLoader",
    "Curator",
    "build_context_async",
    "build_context_sync",
    "describe_benchmark_at_startup",
    "ContextGateDecision",
    "CuratorAction",
    "CuratorDecision",
    "SkillMetadata",
    "SkillPriority",
    "SkillType",
    "append_evidence_to_skill",
    "benchmark_skill_path",
    "create_skill",
]
