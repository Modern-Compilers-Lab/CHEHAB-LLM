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
- ``opencode``   - OpenCode CLI (similar to Codex, prompt as positional arg).
- ``copilot``    - GitHub Copilot CLI (``copilot -p``). Plain-text stdout,
                    auto-discovers ``.copilot-plugin`` dirs under workdir.

Adding a new agent is one file: drop a ``*_adapter.py`` in this folder
that sets ``name`` / ``label`` / ``models`` / ``prompt_template_name`` and
implements ``build_command`` + ``parse_stdout_line``, then add its import
below. The rest of the pipeline (registry, list_adapters, the streaming
endpoint, the frontend picker) auto-adapts.

Adding a new model to an existing agent is one line: append a
:class:`~.base.ModelInfo` to the adapter's ``models`` tuple. Users can
also pass any model id via the "custom..." UI option at runtime.

Note: ``fhe-evolve`` is NOT registered here. Its streaming integration
lives at ``POST /api/evolve/stream`` (see ``routes/evolve_stream.py``) and
runs the evolutionary optimizer in-process rather than shelling out to a
CLI that does not exist.

The selection is by name; callers pass ``provider`` in the request body and
:func:`get_adapter` resolves it, returning :class:`UnknownProviderError`
if not registered.
"""

from __future__ import annotations

from .base import (
    AdapterUnavailable,
    ModelInfo,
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
from . import copilot_adapter  # noqa: F401

__all__ = [
    "AdapterUnavailable",
    "ModelInfo",
    "ProviderAdapter",
    "ProviderContext",
    "SpawnedProcess",
    "UnknownProviderError",
    "get_adapter",
    "list_adapters",
    "register_adapter",
]
