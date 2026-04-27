"""Discovers and parses SKILL.md files from the ``fhe_memory/skills/`` tree.

Progressive disclosure
======================
The reference repo (``coleam00/custom-agent-with-skills``) and this
implementation share one core idea: at discovery time we read only the
YAML frontmatter, never the body. Bodies are loaded on demand by
:meth:`SkillLoader.load_body` once a caller has decided which skill is
relevant. This keeps the metadata listing cheap (suitable for stuffing
into the context-gate prompt) and the per-skill body cost amortised
across iterations.

File format
===========
Every SKILL.md begins with a YAML frontmatter block delimited by ``---``
on its own line. Anything after the closing ``---`` is the body
(plain markdown). A file without frontmatter is rejected with a
warning — we never silently treat an arbitrary markdown file as a
skill, because malformed entries would pollute the gate prompt.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

from fhe_evolve.skill_memory.models import SkillMetadata, SkillPriority, SkillType

logger = logging.getLogger(__name__)


# Subdirectory ↔ SkillType mapping. Centralised so the writer and
# loader cannot drift.
_DIR_TO_TYPE: Dict[str, SkillType] = {
    "benchmarks": SkillType.BENCHMARK,
    "patterns": SkillType.PATTERN,
    "failure_modes": SkillType.FAILURE_MODE,
    "custom": SkillType.CUSTOM,
}
_TYPE_TO_DIR: Dict[SkillType, str] = {v: k for k, v in _DIR_TO_TYPE.items()}


def skill_dir_for_type(skills_root: Path, skill_type: SkillType) -> Path:
    """Resolve the absolute directory holding skills of a given type.

    Args:
        skills_root: Root path (typically ``config.skill_memory.skills_dir``).
        skill_type: Type to resolve.

    Returns:
        Path to the type-specific subdir. Does NOT create it — the
        writer is responsible for ``mkdir(parents=True, exist_ok=True)``
        on first write.
    """
    return Path(skills_root) / _TYPE_TO_DIR[skill_type]


@dataclass
class _RawSkill:
    """Internal carrier returned by :func:`_parse_file`."""

    metadata: SkillMetadata
    body: str


def _split_frontmatter(text: str) -> Optional[Tuple[str, str]]:
    """Return ``(yaml_text, body_text)`` or ``None`` on malformed input.

    Recognises the canonical ``---\\n…---\\n`` delimiter. Tolerates
    leading whitespace before the first delimiter (Windows line
    endings, BOM, etc.) but the delimiters themselves must be on their
    own line.
    """
    stripped = text.lstrip("﻿")  # strip BOM if present
    # Drop any leading blank lines before the first ``---``.
    lines = stripped.splitlines(keepends=True)
    while lines and lines[0].strip() == "":
        lines.pop(0)
    if not lines or lines[0].strip() != "---":
        return None
    # Find the closing ``---``.
    end_idx: Optional[int] = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        return None
    yaml_text = "".join(lines[1:end_idx])
    body_text = "".join(lines[end_idx + 1 :]).lstrip("\n")
    return yaml_text, body_text


def _parse_file(path: Path, skill_type: SkillType) -> Optional[_RawSkill]:
    """Parse one SKILL.md file into ``(metadata, body)`` or return ``None``.

    Errors (missing frontmatter, invalid YAML, missing ``name``) are
    logged at WARNING and the file is dropped from the index — the
    rest of the loader continues. We never raise on a single bad file
    because the curator may write a file mid-run that another reader
    catches at half-state.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        logger.warning("skill_loader: could not read %s | err=%s", path, exc)
        return None

    parts = _split_frontmatter(text)
    if parts is None:
        logger.warning("skill_loader: missing YAML frontmatter in %s", path)
        return None
    yaml_text, body = parts

    try:
        data = yaml.safe_load(yaml_text) or {}
    except yaml.YAMLError as exc:
        logger.warning("skill_loader: bad YAML in %s | err=%s", path, exc)
        return None

    if not isinstance(data, dict):
        logger.warning("skill_loader: frontmatter is not a mapping in %s", path)
        return None

    # ``type`` may be missing for older custom skills — infer from
    # the directory in that case. For auto-generated skills we always
    # write the field so this is a defensive fallback.
    raw_type = data.get("type")
    inferred_type: SkillType
    if raw_type:
        try:
            inferred_type = SkillType(raw_type)
        except ValueError:
            logger.warning(
                "skill_loader: unknown type=%r in %s; inferring from dir",
                raw_type, path,
            )
            inferred_type = skill_type
    else:
        inferred_type = skill_type

    name = data.get("name") or path.parent.name
    if not isinstance(name, str) or not name.strip():
        logger.warning("skill_loader: missing/empty 'name' in %s", path)
        return None

    raw_priority = data.get("priority", "normal")
    try:
        priority = SkillPriority(raw_priority)
    except ValueError:
        priority = SkillPriority.NORMAL

    metadata = SkillMetadata(
        name=name.strip(),
        type=inferred_type,
        description=str(data.get("description") or "").strip(),
        path=str(path.resolve()),
        priority=priority,
        benchmarks=list(data.get("benchmarks") or []),
        best_execution_time_ms=(
            float(data["best_execution_time_ms"])
            if data.get("best_execution_time_ms") is not None
            else None
        ),
        evidence_count=int(data.get("evidence_count") or 1),
        author=data.get("author"),
        tags=list(data.get("tags") or []),
    )
    return _RawSkill(metadata=metadata, body=body)


class SkillLoader:
    """Two-stage SKILL.md reader.

    Stage 1 (``discover_skills``):
        Walk ``fhe_memory/skills/{benchmarks,patterns,failure_modes,
        custom}/*/SKILL.md`` and parse only the frontmatter. Result is
        a flat list of :class:`SkillMetadata` plus a ``by_name``
        lookup.

    Stage 2 (``load_body``):
        Re-read a single file and return its body string. Cheap, but
        only called for skills the gate has selected.

    The loader caches discovered metadata in-process. Callers should
    invoke :meth:`discover_skills` after every curator write so the
    next iteration sees the new file (the curator does this directly).
    """

    def __init__(self, skills_root: str):
        """Hold the root path; do not walk the filesystem yet."""
        self._root = Path(skills_root)
        self._by_name: Dict[str, SkillMetadata] = {}
        self._by_type: Dict[SkillType, List[SkillMetadata]] = {
            t: [] for t in SkillType
        }
        # ``discover_skills`` rebuilds ``_by_name`` and ``_by_type``
        # in place; concurrent curator daemon threads call it after
        # every successful write while the main thread reads them via
        # ``list_by_type`` / ``get`` / ``metadata_listing`` /
        # ``load_body`` from the context provider. Wrap every reader
        # and the rebuild itself in this lock so a half-rebuilt index
        # is never visible to a reader. The lock is reentrant so a
        # method that internally calls another locked method (e.g.
        # ``metadata_listing`` invoking ``list_by_type``) does not
        # deadlock.
        self._index_lock = threading.RLock()

    @property
    def root(self) -> Path:
        """Return the configured root path (read-only)."""
        return self._root

    def discover_skills(self) -> List[SkillMetadata]:
        """Walk every type subdir and refresh the in-memory index.

        Thread-safe: holds ``self._index_lock`` for the entire rebuild
        so concurrent curator threads cannot observe a half-rebuilt
        index. Returns ``[]`` (not raises) when the skills root is
        absent.

        Returns:
            Flat list of every successfully-parsed skill. Order is
            stable per-type but otherwise unspecified.

        Side effect:
            Replaces ``self._by_name`` and ``self._by_type`` with the
            new contents. Skills that were previously indexed but no
            longer exist on disk are dropped.
        """
        with self._index_lock:
            self._by_name.clear()
            for t in SkillType:
                self._by_type[t] = []

            if not self._root.exists():
                # Empty root is a valid state — caller should have
                # called ``mkdir`` if they actually want to use the
                # system. We quietly return an empty index rather
                # than raise.
                return []

            for skill_type in SkillType:
                type_dir = skill_dir_for_type(self._root, skill_type)
                if not type_dir.exists():
                    continue
                # Each skill lives in its own directory containing a
                # SKILL.md. We accept either
                # ``skills/.../<name>/SKILL.md`` or a flat
                # ``skills/.../<name>.md`` for back-compat with
                # quickly-authored custom skills.
                for entry in sorted(type_dir.iterdir()):
                    if entry.is_dir():
                        skill_path = entry / "SKILL.md"
                        if not skill_path.exists():
                            continue
                    elif entry.is_file() and entry.suffix.lower() == ".md":
                        skill_path = entry
                    else:
                        continue
                    raw = _parse_file(skill_path, skill_type)
                    if raw is None:
                        continue
                    self._by_name[raw.metadata.name] = raw.metadata
                    self._by_type[skill_type].append(raw.metadata)

            return list(self._by_name.values())

    def list_by_type(self, skill_type: SkillType) -> List[SkillMetadata]:
        """Return cached metadata for every skill of a given type.

        Returns a copy of the per-type list so callers can iterate
        safely without holding the lock.
        """
        with self._index_lock:
            return list(self._by_type.get(skill_type, []))

    def get(self, name: str) -> Optional[SkillMetadata]:
        """Look up a skill's metadata by ``name``."""
        with self._index_lock:
            return self._by_name.get(name)

    def load_body(self, name: str) -> str:
        """Re-read a skill's SKILL.md file and return only its body.

        Returns ``""`` when the skill is unknown or its file vanished
        between discovery and load (race window after manual edits).
        Holds the index lock only long enough to look up the path;
        the disk read happens outside the critical section so a slow
        filesystem cannot block ``discover_skills``.
        """
        with self._index_lock:
            meta = self._by_name.get(name)
        if meta is None or not meta.path:
            return ""
        try:
            text = Path(meta.path).read_text(encoding="utf-8")
        except OSError:
            return ""
        parts = _split_frontmatter(text)
        if parts is None:
            return ""
        return parts[1].rstrip() + "\n"

    def metadata_listing(
        self, types: Optional[List[SkillType]] = None,
    ) -> str:
        """Render a structured per-type listing of the current index.

        Used as the input to the context-gate agent. The output is
        grouped under one Markdown subsection per type so the LLM can
        cheaply distinguish "lots of patterns but no failure modes"
        from "no skills at all" — a flat list buried that distinction.
        Each section ends with a count when it would otherwise be
        empty, so the gate sees the absence of evidence rather than
        having to infer it.

        Args:
            types: Optional restriction. ``None`` means all types.

        Returns:
            Markdown block with ``### {Type} skills (N)`` headers and
            ``- {name}: {description}`` bullets per skill. Empty
            sections render as ``### {Type} skills (0)`` with a
            ``(none registered)`` placeholder so the gate prompt
            never silently omits a type.
        """
        targets = types or list(SkillType)
        sections: List[str] = []
        # Snapshot the per-type lists under the lock so concurrent
        # rebuilds never produce a torn read.
        with self._index_lock:
            snapshot = {t: list(self._by_type.get(t, [])) for t in targets}
        for t in targets:
            entries = snapshot[t]
            header = f"### {t.value} skills ({len(entries)})"
            if not entries:
                sections.append(f"{header}\n(none registered)")
                continue
            lines: List[str] = [header]
            for m in entries:
                desc = (m.description or "").replace("\n", " ").strip()
                desc_part = f": {desc}" if desc else ""
                # Surface the rank-key for patterns so the gate can
                # cheaply prefer fast patterns when restricting the
                # context to a subset of types.
                if (
                    t == SkillType.PATTERN
                    and m.best_execution_time_ms is not None
                ):
                    desc_part += f" [best={m.best_execution_time_ms:.2f}ms]"
                lines.append(f"- {m.name}{desc_part}")
            sections.append("\n".join(lines))
        return "\n\n".join(sections)
