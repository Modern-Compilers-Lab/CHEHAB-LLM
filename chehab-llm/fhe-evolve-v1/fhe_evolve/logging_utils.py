"""
Shared logging configuration helpers for FHE-Evolve.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union

DEFAULT_LOG_FORMAT = (
    "%(asctime)s.%(msecs)03d | %(levelname)s | %(processName)s[pid=%(process)d]"
    " | %(threadName)s | %(name)s:%(lineno)d | %(message)s"
)
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_MANAGED_HANDLER_FLAG = "_fhe_evolve_managed_handler"


def _resolve_log_level(level: Union[str, int, None]) -> int:
    if isinstance(level, int):
        return level
    if isinstance(level, str):
        return getattr(logging, level.upper(), logging.INFO)
    return logging.INFO


def _build_formatter() -> logging.Formatter:
    return logging.Formatter(DEFAULT_LOG_FORMAT, datefmt=DEFAULT_DATE_FORMAT)


def _mark_managed(handler: logging.Handler) -> logging.Handler:
    setattr(handler, _MANAGED_HANDLER_FLAG, True)
    return handler


def _remove_managed_handlers(root_logger: logging.Logger) -> None:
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
    """Configure root logging handlers used by FHE-Evolve."""
    root_logger = logging.getLogger()
    root_logger.setLevel(_resolve_log_level(level))

    if reset_managed_handlers:
        _remove_managed_handlers(root_logger)

    formatter = _build_formatter()

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(_mark_managed(file_handler))

    if add_console:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        root_logger.addHandler(_mark_managed(console_handler))

    return root_logger


def ensure_console_logging(level: Union[str, int, None] = logging.INFO) -> logging.Logger:
    """Ensure a console handler exists if logging has not been configured yet."""
    root_logger = logging.getLogger()
    root_logger.setLevel(_resolve_log_level(level))

    if root_logger.handlers:
        return root_logger

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(_build_formatter())
    root_logger.addHandler(_mark_managed(console_handler))
    return root_logger
