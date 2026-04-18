"""Packaged LLM prompts for the Chehab agent.

Prompts live as ``.md`` / ``.txt`` files next to this module so they can be
edited (and diffed) without touching Python source.

Access them via :func:`load_prompt`. Two composition features are supported:

1. ``{{include: <path>}}`` directives are resolved recursively *before*
   placeholder substitution. This lets every prompt pull canonical reference
   blocks from ``prompts/shared/`` (grammar, cost model, objectives, etc.) so
   there is exactly one source of truth per concept.
2. ``str.format_map`` substitution via ``**kwargs``. Includes are resolved
   first, so an included fragment can itself carry placeholders.

Subdirectory paths use forward slashes (``shared/veclang_grammar``). Either a
bare name (``agent_system``) or a name with extension (``agent_system.md``)
are accepted at the top level.
"""

from __future__ import annotations

import re
from functools import lru_cache
from importlib import resources

__all__ = ["load_prompt", "prompt_path"]

_DEFAULT_EXTENSIONS = (".md", ".txt")
_INCLUDE_RE = re.compile(r"\{\{\s*include:\s*([A-Za-z0-9_./-]+)\s*\}\}")
_MAX_INCLUDE_DEPTH = 8


def _resolve(name: str) -> resources.abc.Traversable:
    root = resources.files(__name__)
    candidate = root.joinpath(name)
    if candidate.is_file():
        return candidate
    if "." not in name.rsplit("/", 1)[-1]:
        for ext in _DEFAULT_EXTENSIONS:
            candidate = root.joinpath(f"{name}{ext}")
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"Prompt file not found: {name!r}")


@lru_cache(maxsize=None)
def _read_raw(name: str) -> str:
    return _resolve(name).read_text(encoding="utf-8").strip()


def _expand_includes(text: str, *, depth: int = 0, seen: frozenset[str] = frozenset()) -> str:
    if depth > _MAX_INCLUDE_DEPTH:
        raise RuntimeError(
            f"Prompt include depth exceeded {_MAX_INCLUDE_DEPTH} (cycle?). Chain: {sorted(seen)}"
        )

    def _sub(match: re.Match[str]) -> str:
        target = match.group(1)
        if target in seen:
            raise RuntimeError(f"Prompt include cycle at {target!r}. Chain: {sorted(seen)}")
        raw = _read_raw(target)
        return _expand_includes(raw, depth=depth + 1, seen=seen | {target})

    return _INCLUDE_RE.sub(_sub, text)


@lru_cache(maxsize=None)
def _read_expanded(name: str) -> str:
    return _expand_includes(_read_raw(name))


def load_prompt(name: str, /, **substitutions: object) -> str:
    """Return a prompt with includes expanded and optional ``{placeholder}`` substitution.

    Resolution order:
      1. Locate ``name`` under this package (subpaths with ``/`` are accepted).
      2. Read the file and recursively expand ``{{include: path}}`` directives.
      3. If ``substitutions`` were provided, apply ``str.format_map`` so
         ``{placeholder}`` slots are filled; missing keys raise ``KeyError``.

    When ``substitutions`` is empty the expanded text is returned verbatim
    (no ``format`` pass), so literal braces in prompts are safe.
    """
    text = _read_expanded(name)
    if not substitutions:
        return text
    return text.format_map(substitutions)


def prompt_path(name: str) -> str:
    """Return the on-disk path for a prompt (useful for logging / debugging)."""
    return str(_resolve(name))
