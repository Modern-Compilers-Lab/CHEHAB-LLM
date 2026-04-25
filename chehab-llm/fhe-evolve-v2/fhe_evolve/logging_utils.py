"""Shared logging configuration helpers for FHE-Evolve.

Centralises Python ``logging`` setup so the CLI, the parallel-worker
processes, and the replay/proof tools all emit log lines in the same
format and to the same set of handlers. The module exposes two entry
points:

* :func:`configure_root_logging` — full setup (used by long-running
  entry points such as the parallel worker harness).
* :func:`ensure_console_logging` — minimal "make sure stderr works"
  setup used by the CLI and by replay tooling that just wants a console
  before it does anything else.

Where it fits in the algorithm:
    Cross-cutting infrastructure. The evolutionary loop itself does not
    care, but every component logs through ``logging`` and depends on
    these helpers being called once per process. Worker processes call
    :func:`configure_root_logging` early in their entry point so their
    output is interleaved cleanly with the parent.

Talks to:
    - Python's stdlib ``logging`` module.
    - ``fhe_evolve.cli`` (calls :func:`ensure_console_logging`).
    - ``fhe_evolve.process_parallel`` (calls
      :func:`configure_root_logging` per worker).
    - ``fhe_evolve.controller`` (configures file/console logging at the
      start of a run).
    - ``fhe_evolve.veclang_tools.replay_proof`` (uses
      :func:`ensure_console_logging`).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union

# Default log format. Includes microsecond timestamp, level, process /
# thread identity, logger name + line number, and the message body. The
# verbose process info is critical when the parallel runner spawns many
# worker processes whose log lines interleave on stderr.
DEFAULT_LOG_FORMAT = (
    "%(asctime)s.%(msecs)03d | %(levelname)s | %(processName)s[pid=%(process)d]"
    " | %(threadName)s | %(name)s:%(lineno)d | %(message)s"
)
# ISO-style date format companion to ``DEFAULT_LOG_FORMAT``.
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
# Marker attribute set on any handler this module installs. Used so we
# can safely tear down only OUR handlers on reconfiguration without
# stomping on third-party / pytest-installed handlers.
_MANAGED_HANDLER_FLAG = "_fhe_evolve_managed_handler"


def _resolve_log_level(level: Union[str, int, None]) -> int:
    """Coerce a user-provided level spec into a numeric logging level.

    Args:
        level: A log level expressed as an ``int`` (passed through), a
            ``str`` such as ``"INFO"`` / ``"debug"`` (case-insensitive
            attribute lookup on :mod:`logging`), or ``None`` to mean
            "use the package default of INFO".

    Returns:
        Numeric logging level constant. Falls back to :data:`logging.INFO`
        when the string does not match a known level.

    Called by:
        - :func:`configure_root_logging`
        - :func:`ensure_console_logging`
    """
    # Already-numeric levels are accepted as-is — supports advanced
    # callers that use custom int levels.
    if isinstance(level, int):
        return level
    # String levels: do a case-insensitive ``getattr`` on the ``logging``
    # module. Unknown strings default to INFO instead of raising.
    if isinstance(level, str):
        return getattr(logging, level.upper(), logging.INFO)
    # ``None`` (or any other type) → INFO.
    return logging.INFO


def _build_formatter() -> logging.Formatter:
    """Construct the canonical FHE-Evolve log formatter.

    Returns:
        A fresh :class:`logging.Formatter` configured with
        :data:`DEFAULT_LOG_FORMAT` / :data:`DEFAULT_DATE_FORMAT`.

    Called by:
        - :func:`configure_root_logging`
        - :func:`ensure_console_logging`
    """
    return logging.Formatter(DEFAULT_LOG_FORMAT, datefmt=DEFAULT_DATE_FORMAT)


def _mark_managed(handler: logging.Handler) -> logging.Handler:
    """Tag a handler as managed-by-this-module so it can be safely removed.

    Args:
        handler: Any logging handler we installed.

    Returns:
        The same handler, mutated to carry the
        :data:`_MANAGED_HANDLER_FLAG` attribute. Returning the handler
        lets call sites compose this in a single expression.

    Called by:
        - :func:`configure_root_logging`
        - :func:`ensure_console_logging`
    """
    # Tag attribute so ``_remove_managed_handlers`` can identify ours.
    setattr(handler, _MANAGED_HANDLER_FLAG, True)
    return handler


def _remove_managed_handlers(root_logger: logging.Logger) -> None:
    """Remove any handlers previously installed by this module.

    Walks the root logger's handler list and detaches every handler
    flagged via :func:`_mark_managed`. Used when the caller explicitly
    asks to reset logging (e.g. when respawning workers or rebinding the
    CLI's log destination). Handlers not flagged — for example, those
    added by pytest's ``caplog`` or by user code — are left alone.

    Args:
        root_logger: The root :class:`logging.Logger` instance.

    Called by:
        - :func:`configure_root_logging` when ``reset_managed_handlers``
          is true.
    """
    # Iterate over a copy because we mutate ``root_logger.handlers``.
    for handler in list(root_logger.handlers):
        if getattr(handler, _MANAGED_HANDLER_FLAG, False):
            root_logger.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                # Best effort cleanup; closing failures should not break logging setup.
                pass


def configure_root_logging(
    level: Union[str, int, None] = logging.INFO,
    *,
    log_file: Optional[Union[str, Path]] = None,
    add_console: bool = True,
    reset_managed_handlers: bool = True,
) -> logging.Logger:
    """Configure root logging handlers used by FHE-Evolve.

    Sets the root logger level, optionally tears down previously-installed
    managed handlers, and attaches a file handler and/or console handler
    using the canonical FHE-Evolve formatter.

    Args:
        level: Log level — ``int``, name (e.g. ``"DEBUG"``), or ``None``
            (defaults to INFO).
        log_file: Optional path to a log file. Parent directories are
            created if missing. ``None`` skips file logging.
        add_console: When ``True`` (default), also attach a
            ``StreamHandler`` to stderr.
        reset_managed_handlers: When ``True`` (default), remove any
            handlers this module previously installed before adding
            new ones. Set to ``False`` to *append* (rare; useful for
            multi-stage setup).

    Returns:
        The configured root logger. Returned for caller convenience.

    Called by:
        - ``fhe_evolve.process_parallel`` worker bootstrap.
        - ``fhe_evolve.controller`` start-of-run setup.

    Calls:
        - :func:`_resolve_log_level`, :func:`_remove_managed_handlers`,
          :func:`_build_formatter`, :func:`_mark_managed`.
    """
    # Acquire the root logger and align its threshold with the requested
    # level. Sub-loggers inherit this unless explicitly overridden.
    root_logger = logging.getLogger()
    root_logger.setLevel(_resolve_log_level(level))

    # Optional teardown of previously-installed managed handlers, so
    # repeated configuration calls do not accumulate duplicates.
    if reset_managed_handlers:
        _remove_managed_handlers(root_logger)

    formatter = _build_formatter()

    # File handler: used for persistent run logs under ``output/logs/``.
    # Parent directories are created defensively because the run output
    # tree may not exist on a fresh machine.
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(_mark_managed(file_handler))

    # Console handler — defaults on for interactive use and CI.
    if add_console:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        root_logger.addHandler(_mark_managed(console_handler))

    return root_logger


def ensure_console_logging(level: Union[str, int, None] = logging.INFO) -> logging.Logger:
    """Ensure a console handler exists if logging has not been configured yet.

    Idempotent helper used by short-lived entry points (CLI, replay
    tooling) that need *some* visible log output but do not want to take
    over the full logging configuration. If the root logger already has
    handlers, this function only updates the level and returns.

    Args:
        level: Log level (same accepted shapes as
            :func:`configure_root_logging`). Defaults to INFO.

    Returns:
        The root logger (configured if it was previously bare, untouched
        otherwise except for the level).

    Called by:
        - ``fhe_evolve.cli.main_async``: ensures the CLI prints logs.
        - ``fhe_evolve.veclang_tools.replay_proof``: same purpose for
          replay tooling.

    Calls:
        - :func:`_resolve_log_level`, :func:`_build_formatter`,
          :func:`_mark_managed`.
    """
    root_logger = logging.getLogger()
    root_logger.setLevel(_resolve_log_level(level))

    # If somebody else has already attached handlers (pytest, the
    # parallel worker, an embedding application) we leave them alone —
    # we only fall through when nobody has touched logging yet.
    if root_logger.handlers:
        return root_logger

    # First-time setup: install a stderr handler with the canonical
    # formatter and tag it as managed so subsequent
    # ``configure_root_logging`` calls can replace it cleanly.
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(_build_formatter())
    root_logger.addHandler(_mark_managed(console_handler))
    return root_logger
