"""Best-effort loading of a project ``.env`` into ``os.environ``.

Resolution order (first file that exists wins; existing env vars are never
overridden so explicit shell config keeps precedence):

  1. ``$CHEHAB_AGENT_ENV_FILE`` (explicit override).
  2. ``chehab-llm/agent/.env`` — next to the installed package.
  3. The workspace root's ``.env`` (directory containing ``mcp/`` + ``benchmarks/``).

``python-dotenv`` is a hard dependency. If it is missing we degrade silently so
that downstream imports still work when env vars were pre-sourced.
"""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv as _load_dotenv
except ImportError:  # pragma: no cover - dotenv is declared as a dep
    _load_dotenv = None  # type: ignore[assignment]

_LOADED = False


def _candidate_paths() -> list[Path]:
    here = Path(__file__).resolve()
    agent_root = here.parent.parent  # chehab-llm/agent/
    paths: list[Path] = [agent_root / ".env"]
    for parent in here.parents:
        if (parent / "mcp").is_dir() and (parent / "benchmarks").is_dir():
            paths.append(parent / ".env")
            break
    return paths


def load_project_env() -> Path | None:
    """Load the first ``.env`` found, without clobbering existing env vars.

    Returns the path that was loaded (or ``None`` if nothing was found).
    Safe to call multiple times; subsequent calls are no-ops.
    """
    global _LOADED
    if _LOADED or _load_dotenv is None:
        return None
    _LOADED = True

    override = os.environ.get("CHEHAB_AGENT_ENV_FILE")
    if override:
        path = Path(override).expanduser()
        if path.is_file():
            _load_dotenv(path, override=False)
            return path
        return None

    for path in _candidate_paths():
        if path.is_file():
            _load_dotenv(path, override=False)
            return path
    return None
