"""Atomic SKILL.md writer with a hard guard against ``custom/`` writes.

Three operations:

* :func:`create_skill` — write a brand-new SKILL.md (errors if the
  target directory already exists).
* :func:`append_evidence_to_skill` — open an existing SKILL.md, append
  a fresh evidence block to the body, optionally lower the cached
  ``best_execution_time_ms`` in the frontmatter, and rewrite atomically.
* :func:`update_benchmark_skill` — overwrite an existing benchmark
  skill (used by the describer when ``--reset-benchmark-skill`` fires).

Atomicity
=========
Every write goes through a sibling ``.tmp`` file then ``os.replace`` —
so partial writes are never visible to readers. ``os.replace`` is
atomic on both POSIX and Windows when source and target are on the
same filesystem.

Custom guard
============
``CUSTOM`` is read-only to the system. Every public function checks
the ``skill_type`` argument up front and raises ``RuntimeError`` if
asked to mutate anything under ``custom/``. Engineer-authored files
are never touched by the curator.
"""

from __future__ import annotations

import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from fhe_evolve.skill_memory.models import SkillMetadata, SkillPriority, SkillType
from fhe_evolve.skill_memory.skill_loader import skill_dir_for_type

logger = logging.getLogger(__name__)


# Per-skill-name lock registry. Two concurrent curator threads (e.g.
# from improvements on different islands at the same iteration) can
# converge on the same pattern name. Without serialisation, both might
# read-modify-write the same SKILL.md and produce interleaved evidence
# blocks — atomic ``os.replace`` prevents a half-written file but
# cannot prevent a lost update where thread A's append is overwritten
# by thread B's slightly later write.
#
# We keep the registry simple: one ``Lock`` per (skill_type, name)
# tuple, created on demand, never reaped. Curator writes are
# infrequent (rate-limited per window) so the registry stays small.
_LOCK_REGISTRY: Dict[tuple, threading.Lock] = {}
_LOCK_REGISTRY_GUARD = threading.Lock()


def _name_lock(skill_type: SkillType, name: str) -> threading.Lock:
    """Return the threading.Lock for ``(skill_type, name)``.

    Created on first access. The guard lock around the registry only
    protects lookup/insert; the per-name lock itself is held during
    file I/O.
    """
    key = (skill_type, name)
    with _LOCK_REGISTRY_GUARD:
        lock = _LOCK_REGISTRY.get(key)
        if lock is None:
            lock = threading.Lock()
            _LOCK_REGISTRY[key] = lock
        return lock


def _guard_not_custom(skill_type: SkillType) -> None:
    """Raise if ``skill_type`` is ``CUSTOM``.

    The skill-memory subsystem treats ``custom/`` as engineer-owned
    and read-only. Any caller trying to write there is a bug —
    raising rather than silently ignoring keeps the bug visible.
    """
    if skill_type == SkillType.CUSTOM:
        raise RuntimeError(
            "skill_writer: refusing to write a CUSTOM skill — the "
            "custom/ directory is engineer-owned and never modified "
            "by the curator or any automated component."
        )


def _serialise_frontmatter(metadata: SkillMetadata) -> str:
    """Render frontmatter as YAML, in a stable key order.

    Stable order matters because diffs are easier to review when the
    same field always lives on the same line.
    """
    payload: Dict[str, Any] = {
        "name": metadata.name,
        "type": metadata.type.value,
        "description": metadata.description,
    }
    if metadata.priority != SkillPriority.NORMAL:
        payload["priority"] = metadata.priority.value
    if metadata.benchmarks:
        payload["benchmarks"] = list(metadata.benchmarks)
    if metadata.best_execution_time_ms is not None:
        payload["best_execution_time_ms"] = float(
            metadata.best_execution_time_ms
        )
    if metadata.evidence_count:
        payload["evidence_count"] = int(metadata.evidence_count)
    if metadata.author:
        payload["author"] = metadata.author
    if metadata.tags:
        payload["tags"] = list(metadata.tags)

    yaml_text = yaml.safe_dump(
        payload, sort_keys=False, allow_unicode=True, default_flow_style=False,
    )
    return f"---\n{yaml_text}---\n"


def _atomic_write(path: Path, content: str) -> None:
    """Write ``content`` to ``path`` via ``path.tmp`` + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def _skill_path(skills_root: str, skill_type: SkillType, name: str) -> Path:
    """Return the canonical SKILL.md path for ``(type, name)``."""
    return skill_dir_for_type(Path(skills_root), skill_type) / name / "SKILL.md"


def create_skill(
    skills_root: str,
    skill_type: SkillType,
    name: str,
    description: str,
    body_markdown: str,
    *,
    benchmarks: Optional[List[str]] = None,
    best_execution_time_ms: Optional[float] = None,
    author: Optional[str] = None,
    tags: Optional[List[str]] = None,
    overwrite: bool = False,
) -> Path:
    """Create a new SKILL.md at ``{skills_root}/{type}/{name}/SKILL.md``.

    Args:
        skills_root: Skills root directory.
        skill_type: One of ``BENCHMARK`` / ``PATTERN`` / ``FAILURE_MODE``.
            ``CUSTOM`` is rejected.
        name: Directory + skill identifier (snake_case recommended).
        description: One-line summary used by the gate prompt.
        body_markdown: SKILL.md body, no frontmatter delimiters. The
            writer adds the ``---`` framing.
        benchmarks: Optional list of benchmark names this skill applies
            to. Empty / ``None`` means "all".
        best_execution_time_ms: Optional cached best time (only for
            ``PATTERN``).
        author: Free-form attribution.
        tags: Free-form tags.
        overwrite: If ``False`` (default) and the file already exists,
            raise ``FileExistsError``. The curator always passes
            ``False``; the benchmark describer passes ``True`` when
            the user runs with ``--reset-benchmark-skill``.

    Returns:
        Absolute path to the written SKILL.md.

    Raises:
        RuntimeError: When ``skill_type == SkillType.CUSTOM``.
        FileExistsError: When the target exists and ``overwrite`` is
            ``False``.
    """
    _guard_not_custom(skill_type)

    target = _skill_path(skills_root, skill_type, name)
    # Serialise create + check-existence inside the per-name lock so
    # two threads racing on the same pattern_name converge to one
    # winner: the second observes the first's write and raises
    # ``FileExistsError`` (curator catches and re-routes to append).
    with _name_lock(skill_type, name):
        if target.exists() and not overwrite:
            raise FileExistsError(
                f"skill_writer: {target} already exists; pass overwrite=True"
            )

        metadata = SkillMetadata(
            name=name,
            type=skill_type,
            description=description.strip(),
            path=str(target.resolve()),
            benchmarks=list(benchmarks or []),
            best_execution_time_ms=best_execution_time_ms,
            evidence_count=1,
            author=author,
            tags=list(tags or []),
        )
        content = _serialise_frontmatter(metadata) + "\n" + body_markdown.rstrip() + "\n"
        _atomic_write(target, content)
    logger.info(
        "skill_writer: wrote %s skill %r to %s",
        skill_type.value, name, target,
    )
    return target


def append_evidence_to_skill(
    skills_root: str,
    name: str,
    evidence_markdown: str,
    *,
    new_execution_time_ms: Optional[float] = None,
    benchmark: Optional[str] = None,
    rationale: str = "",
) -> Optional[Path]:
    """Append an evidence block to an existing pattern skill.

    The frontmatter is updated in-place: ``evidence_count`` is bumped,
    ``best_execution_time_ms`` is lowered if the new time beats the
    cached best, and ``benchmark`` is added to ``benchmarks`` if not
    already present.

    Args:
        skills_root: Skills root directory.
        name: Existing skill name. The function locates the file by
            walking the type subdirs (skipping ``custom/``).
        evidence_markdown: Body text to append; will be wrapped in a
            ``## Evidence — <UTC timestamp>`` heading and a rationale
            blockquote.
        new_execution_time_ms: New observed execution time on the
            benchmark this evidence came from.
        benchmark: Benchmark name to merge into ``benchmarks``.
        rationale: One-line ``why this update`` text from the curator.

    Returns:
        Path to the updated file, or ``None`` if no matching skill was
        found.

    Raises:
        RuntimeError: If the target lives under ``custom/``.
    """
    root = Path(skills_root)
    candidate: Optional[Path] = None
    found_type: Optional[SkillType] = None
    for skill_type in (
        SkillType.PATTERN, SkillType.BENCHMARK, SkillType.FAILURE_MODE,
    ):
        path = _skill_path(skills_root, skill_type, name)
        if path.exists():
            candidate = path
            found_type = skill_type
            break
    if candidate is None or found_type is None:
        # Defensive: under no circumstances should we resolve a name
        # to a custom skill, but the explicit check below makes the
        # invariant visible.
        custom_path = _skill_path(skills_root, SkillType.CUSTOM, name)
        if custom_path.exists():
            _guard_not_custom(SkillType.CUSTOM)
        return None

    _guard_not_custom(found_type)

    # Hold the per-name lock for the entire read-modify-write cycle.
    # Without this, two concurrent curator threads could both read the
    # current SKILL.md, both append their evidence block to the same
    # base text, and the second ``os.replace`` would overwrite the
    # first — producing a lost update even though each individual
    # write is atomic.
    from fhe_evolve.skill_memory.skill_loader import _parse_file

    with _name_lock(found_type, name):
        text = candidate.read_text(encoding="utf-8")
        raw = _parse_file(candidate, found_type)
        if raw is None:
            logger.warning(
                "skill_writer: cannot append evidence to malformed %s", candidate,
            )
            return None
        metadata = raw.metadata
        body = raw.body

        # Bump counters and merge metadata fields.
        metadata.evidence_count = max(1, metadata.evidence_count) + 1
        if new_execution_time_ms is not None:
            if (
                metadata.best_execution_time_ms is None
                or new_execution_time_ms < metadata.best_execution_time_ms
            ):
                metadata.best_execution_time_ms = float(new_execution_time_ms)
        if benchmark and benchmark not in metadata.benchmarks:
            metadata.benchmarks.append(benchmark)

        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        evidence_block = (
            f"\n## Evidence — {timestamp}\n"
            f"Benchmark: `{benchmark or 'unknown'}`"
            + (
                f"  ·  execution_time_ms = {new_execution_time_ms:.2f}\n"
                if new_execution_time_ms is not None
                else "\n"
            )
            + (f"\n> {rationale}\n" if rationale else "\n")
            + evidence_markdown.rstrip()
            + "\n"
        )

        new_text = (
            _serialise_frontmatter(metadata)
            + "\n"
            + body.rstrip()
            + evidence_block
        )
        _atomic_write(candidate, new_text)
    logger.info(
        "skill_writer: appended evidence to %s (count=%d, best=%s)",
        candidate, metadata.evidence_count,
        metadata.best_execution_time_ms,
    )
    return candidate


def benchmark_skill_path(skills_root: str, benchmark_name: str) -> Path:
    """Path to the benchmark skill — used by the describer to check existence."""
    return _skill_path(skills_root, SkillType.BENCHMARK, benchmark_name)
