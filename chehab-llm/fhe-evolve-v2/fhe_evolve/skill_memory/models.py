"""Pydantic models shared across the skill-memory subsystem.

The skill-memory loop is structured around three structured-output
contracts:

1. :class:`SkillMetadata` — every SKILL.md file's YAML frontmatter,
   parsed once at discovery time. The body of the file is loaded
   lazily on demand (progressive disclosure).
2. :class:`CuratorDecision` — the memory curator's structured response
   when it inspects an improvement event. Three actions: create a
   pattern, append evidence to an existing pattern, or skip.
3. :class:`ContextGateDecision` — the gating agent's verdict on
   whether the next mutation prompt actually needs memory context.

All three models are Pydantic BaseModels so the Pydantic AI agents can
return them directly via ``output_type=...`` instead of forcing the
caller to parse free-form JSON.
"""

from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class SkillType(str, Enum):
    """Top-level taxonomy of skill files.

    The four enum values double as the on-disk subdirectory names
    under ``fhe_memory/skills/``. ``CUSTOM`` skills are read-only to
    the curator; the other three are auto-generated.
    """

    BENCHMARK = "benchmark"
    PATTERN = "pattern"
    FAILURE_MODE = "failure_mode"
    CUSTOM = "custom"


class SkillPriority(str, Enum):
    """Priority for ``custom/`` skills.

    Drives injection order in :func:`context_provider.build_context`:
    ``HIGH`` lands at the top of the memory block (before benchmark
    and patterns), ``NORMAL``/``LOW`` lands at the bottom.
    """

    HIGH = "high"
    NORMAL = "normal"
    LOW = "low"


class SkillMetadata(BaseModel):
    """Parsed YAML frontmatter from a single SKILL.md file.

    The ``body`` field is intentionally NOT included here — discovery
    only reads metadata so we can list dozens of skills cheaply.
    Bodies are loaded on demand by
    :meth:`fhe_evolve.skill_memory.skill_loader.SkillLoader.load_body`.

    Attributes:
        name: Stable skill identifier (also the directory name).
        type: Which subdir the skill lives in.
        description: One-line summary; shown in the metadata listing
            consumed by the context-gate agent.
        path: Absolute path to the skill's ``SKILL.md`` file. Set by
            the loader, not by the YAML.
        priority: Only meaningful for ``CUSTOM`` skills.
        benchmarks: Free-form list of benchmark names this skill
            applies to. Empty list means "all benchmarks".
        best_execution_time_ms: For ``PATTERN`` skills, the best
            ``execution_time_ms`` ever achieved when this pattern
            fired. Used to rank patterns when injecting top-N into
            prompts. ``None`` for non-pattern skills.
        evidence_count: Number of times the curator has added evidence
            to this skill (1 on creation, ≥1 after updates).
        author: Free-form documentation field (e.g. ``"engineer"``,
            ``"curator"``, the model name). Never used for behaviour.
        tags: Optional tags for future fan-in/fan-out logic; ignored
            today.
    """

    name: str
    type: SkillType
    description: str = ""
    path: str = ""
    priority: SkillPriority = SkillPriority.NORMAL
    benchmarks: List[str] = Field(default_factory=list)
    best_execution_time_ms: Optional[float] = None
    evidence_count: int = 1
    author: Optional[str] = None
    tags: List[str] = Field(default_factory=list)


class CuratorAction(str, Enum):
    """Three things the curator can do per improvement event."""

    CREATE_PATTERN = "create_pattern"
    UPDATE_PATTERN = "update_pattern"
    SKIP = "skip"


class CuratorDecision(BaseModel):
    """Structured response from the memory curator agent.

    The agent looks at one parent → child improvement and decides
    whether to write to disk. Decisions are deterministic from the
    model's perspective (single LLM call, structured output) so the
    rest of the curator code is pure file I/O.

    Attributes:
        action: One of ``create_pattern`` / ``update_pattern`` /
            ``skip``.
        pattern_name: Required for ``create_pattern`` and
            ``update_pattern`` — the directory/file stem under
            ``fhe_memory/skills/patterns/``. snake_case.
        description: One-line summary; only used on
            ``create_pattern``.
        body_markdown: Full SKILL.md body (without YAML frontmatter)
            on ``create_pattern``; the new evidence section to append
            on ``update_pattern``.
        execution_time_ms: The child's measured execution time. The
            writer caches the *best* observed time per pattern in the
            frontmatter (used as a ranking key when injecting into
            prompts).
        rationale: Short explanation of *why* this action was chosen,
            logged at INFO and stamped into the appended evidence
            block on updates.
    """

    action: CuratorAction
    pattern_name: Optional[str] = None
    description: Optional[str] = None
    body_markdown: Optional[str] = None
    execution_time_ms: Optional[float] = None
    rationale: str = ""


class ContextGateDecision(BaseModel):
    """Structured response from the context-gating agent.

    Drives whether :func:`context_provider.build_context` returns the
    full memory block or an empty string. ``requested_types`` lets the
    gate restrict the block to a subset of skill types (e.g.
    "benchmark only" early in the run, or "patterns only" once the
    benchmark description is well-internalised).

    Attributes:
        needs_context: ``True`` to assemble and return the full memory
            block; ``False`` to skip entirely.
        reason: Short explanation, logged at DEBUG level. Helps debug
            why a particular iteration did/didn't get context.
        requested_types: When ``needs_context`` is ``True``, restrict
            loading to this subset. Empty list = load every type.
    """

    needs_context: bool
    reason: str = ""
    requested_types: List[SkillType] = Field(default_factory=list)
