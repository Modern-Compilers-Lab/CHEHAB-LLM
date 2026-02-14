"""Shared types for CHEHAB runner internals."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from adapter.process import CommandResult


@dataclass
class BenchmarkState:
    last_generate_io: CommandResult | None = None
    last_compile: CommandResult | None = None
    last_compile_metrics: dict[str, Any] | None = None
    last_he_build: list[CommandResult] = field(default_factory=list)
    last_he_run: CommandResult | None = None
    last_he_run_metrics: dict[str, Any] | None = None


__all__ = ["BenchmarkState"]
