"""Packaged LLM prompts for the Chehab agent.

Prompts live as ``.md`` / ``.txt`` files next to this module so they can be
edited (and diffed) without touching Python source. Access them via
``load_prompt(name)``; pass ``**kwargs`` to fill ``{placeholder}`` slots with
``str.format`` semantics (raw text when no kwargs are given, so literal braces
are safe for prompts that don't template).
"""

from __future__ import annotations

from functools import lru_cache
from importlib import resources

__all__ = ["load_prompt", "prompt_path"]

_DEFAULT_EXTENSIONS = (".md", ".txt")


def _resolve(name: str) -> resources.abc.Traversable:
    root = resources.files(__name__)
    if "." in name:
        candidate = root.joinpath(name)
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"Prompt file not found: {name!r}")
    for ext in _DEFAULT_EXTENSIONS:
        candidate = root.joinpath(f"{name}{ext}")
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Prompt {name!r} not found (looked for {', '.join(name + e for e in _DEFAULT_EXTENSIONS)})"
    )


@lru_cache(maxsize=None)
def _read(name: str) -> str:
    return _resolve(name).read_text(encoding="utf-8").strip()


def load_prompt(name: str, /, **substitutions: object) -> str:
    """Return the prompt text, optionally filling ``{placeholder}`` slots.

    The ``name`` may include an extension (``agent_system.md``) or omit it
    (``agent_system``), in which case ``.md`` then ``.txt`` are tried.

    When ``substitutions`` is empty the raw file contents are returned (no
    ``str.format`` pass), so prompts without placeholders are safe even if
    they contain literal braces. When provided, ``str.format_map`` is used so
    missing keys raise ``KeyError`` with a useful message.
    """
    text = _read(name)
    if not substitutions:
        return text
    return text.format_map(substitutions)


def prompt_path(name: str) -> str:
    """Return the on-disk path for a prompt (useful for logging / debugging)."""
    return str(_resolve(name))
