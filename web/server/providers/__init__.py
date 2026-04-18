"""Provider adapter registry for streaming CLI-based agents.

Each provider (Claude Code, Codex, OpenCode, fhe-evolve) ships its own CLI
that emits a different stream format. This package wraps each behind a
uniform :class:`ProviderAdapter` protocol: given a benchmark + prompt, the
adapter returns a subprocess command to spawn and a line-parser that maps
the subprocess's native output format to our SSE event tuples.

Used by the streaming ``/api/agent/stream/run-agentic`` endpoint.

Adapters currently implemented:

- ``claude``     - Claude Code CLI (``claude -p``) with ``--output-format
                    stream-json`` (NDJSON messages per event).
- ``codex``      - OpenAI Codex CLI (``codex exec``). Emits plain text +
                    a final JSON message file via ``-o``.
- ``opencode``   - OpenCode CLI (similar to Codex).
- ``fhe-evolve`` - Python evolutionary runner; streams via a Python entry
                    point rather than a CLI subprocess.

The selection is by name; callers pass ``provider`` in the request body and
:func:`get_adapter` resolves it, returning :class:`UnknownProviderError`
if not registered.
"""

from __future__ import annotations

from .base import (
    AdapterUnavailable,
    ProviderAdapter,
    ProviderContext,
    SpawnedProcess,
    UnknownProviderError,
)
from .registry import get_adapter, list_adapters, register_adapter

# Import built-in adapters so registration happens on import.
from . import claude_adapter  # noqa: F401
from . import codex_adapter  # noqa: F401
from . import opencode_adapter  # noqa: F401
from . import fhe_evolve_adapter  # noqa: F401

__all__ = [
    "AdapterUnavailable",
    "ProviderAdapter",
    "ProviderContext",
    "SpawnedProcess",
    "UnknownProviderError",
    "get_adapter",
    "list_adapters",
    "register_adapter",
]
