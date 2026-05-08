"""Provider adapter protocol and shared dataclasses.

A provider adapter is a small object that knows how to:

1. Build a subprocess command line for a given benchmark + prompt
   (``build_command``).
2. Parse one line of the subprocess's native output stream into a
   canonical :class:`AgentStreamEventTuple` ready for SSE (``parse_line``).
3. Report which stderr markers warrant a transient-error retry
   (``retry_markers``) and which should cancel the entire run
   (``fatal_markers``).

Output from all providers is normalised into the same SSE event vocabulary
as the in-process agent stream (see ``server/stream.py``). This lets the
UI render any provider with one component.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol, runtime_checkable

AgentStreamEventTuple = tuple[str, dict[str, Any]]
"""``(event_name, payload)`` as consumed by ``stream.stream_iter``."""


@dataclass(frozen=True)
class ModelInfo:
    """One entry in a provider's curated model menu.

    ``id`` is the string passed to the CLI via ``--model`` / ``-m``.
    ``label`` is what the UI renders. ``notes`` is an optional hint shown
    next to the label (e.g. "fastest", "MoE 1T parameters"). Adding a new
    model for an agent is a one-line append in the adapter class.
    """

    id: str
    label: str
    notes: str | None = None


class UnknownProviderError(ValueError):
    """Raised when ``get_adapter`` receives an unregistered provider name."""


class AdapterUnavailable(RuntimeError):
    """Raised when an adapter can't run in the current environment.

    E.g. the Claude CLI is not on PATH, or the provider's Python module is
    missing. The streaming endpoint converts this into a first-frame
    ``error`` SSE event with a ``kind = "adapter_unavailable"`` marker so
    the UI can surface a useful message instead of a 500.
    """


@dataclass(frozen=True)
class ProviderContext:
    """Everything an adapter needs to construct a run.

    ``benchmark_name`` and ``expression`` identify the kernel; ``workdir``
    is the cwd the subprocess should run in (e.g. the skills directory for
    claude). ``model`` overrides the adapter default when non-None.
    ``full_auto`` controls whether permissions prompts are suppressed -
    website flows always want this on.
    """

    benchmark_name: str
    expression: str
    workdir: Path
    prompt_template: str
    prompt_path: Path
    message_path: Path
    trace_dir: Path | None = None
    model: str | None = None
    extra_args: tuple[str, ...] = field(default_factory=tuple)
    full_auto: bool = True
    timeout_seconds: int = 1800
    # When non-None, the adapter should construct a "resume" invocation that
    # continues a previously interrupted provider session (e.g. codex exec
    # resume <thread_id>). ``prompt_template`` becomes the *continuation*
    # message the user is sending after the resume rather than a fresh task.
    resume_thread_id: str | None = None


@dataclass
class SpawnedProcess:
    """Return of :meth:`ProviderAdapter.build_command`."""

    cmd: list[str]
    cwd: str
    env: dict[str, str]
    # Provide input on stdin (claude) vs nothing (codex uses file via -o).
    stdin_input: str | None = None


LineParser = Callable[[str, dict[str, Any]], Iterable[AgentStreamEventTuple]]
"""A parser receives one line of stdout and a per-adapter scratch dict
(the adapter owns it; we pass by reference so cross-line state persists)
and yields 0..N event tuples.

Adapters that operate on stderr use a separate ``parse_stderr_line`` hook.
"""


@runtime_checkable
class ProviderAdapter(Protocol):
    """Protocol every adapter satisfies."""

    name: str
    label: str
    default_model: str | None
    supports_mcp: bool  # whether the adapter exercises the Chehab MCP server

    # Curated model menu surfaced to the UI. Users may still submit a
    # custom model id that is not in this list (the request model accepts
    # any string); this just powers the dropdown.
    models: tuple[ModelInfo, ...]

    # Prompt template filename under scripts/ that the endpoint should
    # load when the caller doesn't pass ``prompt_template``. None means
    # fall back to the endpoint's default (claude's). Keeping this per-
    # adapter is what lets us add a new agent without touching the route.
    prompt_template_name: str | None

    def check_available(self) -> None:
        """Raise :class:`AdapterUnavailable` if the adapter can't run now."""
        ...

    def build_command(self, ctx: ProviderContext) -> SpawnedProcess:
        """Compose the subprocess invocation."""
        ...

    def parse_stdout_line(
        self, line: str, scratch: dict[str, Any]
    ) -> Iterable[AgentStreamEventTuple]:
        """Convert one stdout line into zero or more SSE events."""
        ...

    def parse_stderr_line(
        self, line: str, scratch: dict[str, Any]
    ) -> Iterable[AgentStreamEventTuple]:
        """Convert one stderr line into zero or more SSE events. Optional:
        most adapters just classify stderr at end-of-run; a streaming one
        may emit progress notices. Default implementation yields nothing.
        """
        ...

    retry_markers: tuple[str, ...]
    fatal_markers: tuple[str, ...]


def scan_retry(stderr: str, markers: tuple[str, ...]) -> bool:
    """Case-insensitive substring match; cheap transient-error classifier."""
    text = stderr.lower()
    return any(m.lower() in text for m in markers)
