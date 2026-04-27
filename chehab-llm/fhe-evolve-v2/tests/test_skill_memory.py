"""Unit tests for the skill_memory subsystem.

Covers everything that does not require a live LLM call: config
defaults, loader/writer round-trip, custom-guard, progressive
disclosure, context-provider rendering, and the curator's improvement
gate (without dispatching the daemon thread).

Tests that DO require an LLM (curator end-to-end, context-gate
agent, benchmark describer) are intentionally NOT included here —
they belong in an integration suite gated on a real API key.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

from fhe_evolve.skill_memory import (
    Curator,
    SkillLoader,
    SkillMemoryConfig,
    SkillPriority,
    SkillType,
    append_evidence_to_skill,
    benchmark_skill_path,
    build_context_sync,
    create_skill,
)


# ---------------------------------------------------------------------------
# Config + import smoke
# ---------------------------------------------------------------------------

def test_config_defaults_disabled():
    cfg = SkillMemoryConfig()
    assert cfg.enabled is False
    assert cfg.skills_dir == "fhe_memory/skills"
    assert cfg.min_improvement_pct == 5.0
    assert cfg.max_pattern_skills_in_context == 3


def test_root_config_has_skill_memory_field():
    from fhe_evolve.config import Config

    c = Config()
    assert hasattr(c, "skill_memory")
    assert c.skill_memory.enabled is False


# ---------------------------------------------------------------------------
# Writer + loader round-trip
# ---------------------------------------------------------------------------

def test_writer_creates_pattern_skill(tmp_path: Path):
    create_skill(
        str(tmp_path),
        SkillType.PATTERN,
        "fold_add_chain",
        "Fold long + chains into VecAddRot reductions",
        "## Description\nLong + chains compress.\n",
        benchmarks=["box_blur_5"],
        best_execution_time_ms=12.4,
    )
    target = tmp_path / "patterns" / "fold_add_chain" / "SKILL.md"
    assert target.exists()
    text = target.read_text(encoding="utf-8")
    assert text.startswith("---")
    assert "name: fold_add_chain" in text
    assert "best_execution_time_ms: 12.4" in text
    assert "## Description" in text


def test_loader_discovers_and_load_body(tmp_path: Path):
    create_skill(
        str(tmp_path),
        SkillType.PATTERN,
        "demo",
        "demo description",
        "## Body\nhello world",
    )
    loader = SkillLoader(str(tmp_path))
    skills = loader.discover_skills()
    assert len(skills) == 1
    meta = loader.get("demo")
    assert meta is not None
    assert meta.type == SkillType.PATTERN
    assert "hello world" in loader.load_body("demo")


def test_metadata_listing_excludes_bodies(tmp_path: Path):
    create_skill(
        str(tmp_path),
        SkillType.PATTERN,
        "p1",
        "first pattern",
        "## Body\nlots of body text",
    )
    loader = SkillLoader(str(tmp_path))
    loader.discover_skills()
    listing = loader.metadata_listing()
    assert "first pattern" in listing
    assert "lots of body text" not in listing


def test_append_evidence_bumps_count_and_lowers_best(tmp_path: Path):
    create_skill(
        str(tmp_path),
        SkillType.PATTERN,
        "p1",
        "d",
        "body",
        best_execution_time_ms=10.0,
    )
    append_evidence_to_skill(
        str(tmp_path),
        "p1",
        "more evidence",
        new_execution_time_ms=7.5,
        benchmark="other_bench",
        rationale="recurred",
    )
    loader = SkillLoader(str(tmp_path))
    loader.discover_skills()
    m = loader.get("p1")
    assert m is not None
    assert m.evidence_count == 2
    assert m.best_execution_time_ms == 7.5
    assert "other_bench" in m.benchmarks


def test_writer_refuses_custom(tmp_path: Path):
    with pytest.raises(RuntimeError):
        create_skill(
            str(tmp_path),
            SkillType.CUSTOM,
            "engineer_note",
            "should not be written by curator",
            "body",
        )


def test_writer_overwrite_protection(tmp_path: Path):
    create_skill(str(tmp_path), SkillType.PATTERN, "p1", "d", "b")
    with pytest.raises(FileExistsError):
        create_skill(str(tmp_path), SkillType.PATTERN, "p1", "d", "b")
    # overwrite=True succeeds
    create_skill(str(tmp_path), SkillType.PATTERN, "p1", "d2", "b2", overwrite=True)


def test_atomic_write_no_partial_files(tmp_path: Path):
    create_skill(str(tmp_path), SkillType.PATTERN, "p1", "d", "b")
    # ``.tmp`` siblings must not survive a successful write
    for path in (tmp_path / "patterns" / "p1").iterdir():
        assert not path.name.endswith(".tmp"), path


# ---------------------------------------------------------------------------
# Loader is robust to malformed input
# ---------------------------------------------------------------------------

def test_loader_skips_files_without_frontmatter(tmp_path: Path):
    bad = tmp_path / "patterns" / "broken"
    bad.mkdir(parents=True)
    (bad / "SKILL.md").write_text("just a markdown body\n", encoding="utf-8")
    loader = SkillLoader(str(tmp_path))
    skills = loader.discover_skills()
    assert skills == []


def test_loader_skips_invalid_yaml(tmp_path: Path):
    bad = tmp_path / "patterns" / "broken"
    bad.mkdir(parents=True)
    (bad / "SKILL.md").write_text(
        "---\nname: [unclosed\n---\nbody\n", encoding="utf-8",
    )
    loader = SkillLoader(str(tmp_path))
    assert loader.discover_skills() == []


# ---------------------------------------------------------------------------
# Context-provider rendering (gate is bypassed because cfg is disabled)
# ---------------------------------------------------------------------------

def test_disabled_returns_empty(tmp_path: Path):
    cfg = SkillMemoryConfig(enabled=False, skills_dir=str(tmp_path))
    loader = SkillLoader(str(tmp_path))
    out = build_context_sync(
        cfg, loader,
        benchmark_name="x", parent_code="", iteration=0, stagnation_count=0,
    )
    assert out == ""


def test_render_block_directly(tmp_path: Path):
    """Bypass the gate (which would need an LLM) and call the renderer."""
    from fhe_evolve.skill_memory.context_provider import _render_block
    from fhe_evolve.skill_memory.models import ContextGateDecision

    # Seed all four skill types.
    create_skill(
        str(tmp_path),
        SkillType.BENCHMARK,
        "demo_bench",
        "Toy benchmark",
        "## What\nA toy.",
        benchmarks=["demo_bench"],
    )
    create_skill(
        str(tmp_path),
        SkillType.PATTERN,
        "fast_pattern",
        "Fast",
        "## Pattern\nbody",
        best_execution_time_ms=10.0,
        benchmarks=["demo_bench"],
    )
    create_skill(
        str(tmp_path),
        SkillType.PATTERN,
        "slow_pattern",
        "Slow",
        "## Pattern\nbody",
        best_execution_time_ms=99.0,
    )
    create_skill(
        str(tmp_path),
        SkillType.FAILURE_MODE,
        "dont_do_this",
        "Long add chains explode",
        "body",
        benchmarks=["demo_bench"],
    )
    # Custom skill — different priority levels
    custom_high = tmp_path / "custom" / "engineer_high"
    custom_high.mkdir(parents=True)
    (custom_high / "SKILL.md").write_text(
        "---\nname: engineer_high\ntype: custom\ndescription: high pri\npriority: high\n---\n\n## Guidance\nalways do this\n",
        encoding="utf-8",
    )
    custom_low = tmp_path / "custom" / "engineer_low"
    custom_low.mkdir(parents=True)
    (custom_low / "SKILL.md").write_text(
        "---\nname: engineer_low\ntype: custom\ndescription: low pri\npriority: low\n---\n\n## Note\nincidental\n",
        encoding="utf-8",
    )

    loader = SkillLoader(str(tmp_path))
    loader.discover_skills()
    cfg = SkillMemoryConfig(enabled=True, skills_dir=str(tmp_path))
    decision = ContextGateDecision(
        needs_context=True, reason="test", requested_types=[],
    )
    block = _render_block(loader, "demo_bench", cfg, decision)

    # High-priority custom is BEFORE benchmark; low/normal AFTER failures.
    assert block.index("Engineer Guidance") < block.index("### Benchmark:")
    assert block.index("### Benchmark:") < block.index("Known Optimization Patterns")
    assert block.index("Known Optimization Patterns") < block.index("Known Dead Ends")
    assert block.index("Known Dead Ends") < block.index("Additional Engineer Notes")
    # Top-N pattern ordering: lowest execution time first.
    assert block.index("fast_pattern") < block.index("slow_pattern")
    # Failure-mode rendered as one-liner with description
    assert "**dont_do_this**: Long add chains explode" in block


def test_render_block_respects_requested_types(tmp_path: Path):
    from fhe_evolve.skill_memory.context_provider import _render_block
    from fhe_evolve.skill_memory.models import ContextGateDecision

    create_skill(
        str(tmp_path),
        SkillType.BENCHMARK,
        "demo_bench",
        "Toy benchmark",
        "## What\nA toy.",
    )
    create_skill(
        str(tmp_path),
        SkillType.PATTERN,
        "p1", "p1 desc", "## P1\nbody",
        best_execution_time_ms=10.0,
    )

    loader = SkillLoader(str(tmp_path))
    loader.discover_skills()
    cfg = SkillMemoryConfig(enabled=True, skills_dir=str(tmp_path))
    decision = ContextGateDecision(
        needs_context=True, reason="patterns only",
        requested_types=[SkillType.PATTERN],
    )
    block = _render_block(loader, "demo_bench", cfg, decision)
    assert "Known Optimization Patterns" in block
    assert "### Benchmark:" not in block


# ---------------------------------------------------------------------------
# Curator improvement gate (no LLM call)
# ---------------------------------------------------------------------------

def test_curator_improvement_threshold(tmp_path: Path):
    cfg = SkillMemoryConfig(
        enabled=True, skills_dir=str(tmp_path), min_improvement_pct=5.0,
    )
    curator = Curator(cfg, SkillLoader(str(tmp_path)))
    # 4% speedup — does not pass the 5% threshold.
    assert not curator.is_improvement(100.0, 96.0)
    # 6% speedup — passes.
    assert curator.is_improvement(100.0, 94.0)
    # Missing data — never an improvement.
    assert not curator.is_improvement(None, 50.0)
    assert not curator.is_improvement(50.0, None)
    assert not curator.is_improvement(0.0, 50.0)


def test_curator_rate_limit_resets(tmp_path: Path):
    cfg = SkillMemoryConfig(
        enabled=True, skills_dir=str(tmp_path),
        max_curator_calls_per_window=2,
    )
    curator = Curator(cfg, SkillLoader(str(tmp_path)))
    assert curator.should_curate(0)
    curator._calls_in_window = 2
    assert not curator.should_curate(0)
    curator.reset_window(100)
    assert curator.should_curate(100)


def test_curator_disabled_does_not_dispatch(tmp_path: Path, monkeypatch):
    """``maybe_curate_async`` is a no-op when subsystem is disabled."""
    cfg = SkillMemoryConfig(enabled=False, skills_dir=str(tmp_path))
    curator = Curator(cfg, SkillLoader(str(tmp_path)))
    spawned = {"count": 0}
    real_thread = __import__("threading").Thread

    def _spy(*a, **kw):
        spawned["count"] += 1
        return real_thread(*a, **kw)

    monkeypatch.setattr("threading.Thread", _spy)
    curator.maybe_curate_async(
        benchmark_name="x", parent_code="", child_code="",
        parent_execution_time_ms=100.0, child_execution_time_ms=10.0,
        iteration=0, reflection_text=None,
    )
    assert spawned["count"] == 0


# ---------------------------------------------------------------------------
# Benchmark skill path helper
# ---------------------------------------------------------------------------

def test_benchmark_skill_path_format(tmp_path: Path):
    p = benchmark_skill_path(str(tmp_path), "demo_bench")
    assert p.name == "SKILL.md"
    assert p.parent.name == "demo_bench"
    assert p.parent.parent.name == "benchmarks"
